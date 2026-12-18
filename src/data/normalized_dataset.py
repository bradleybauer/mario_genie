from __future__ import annotations

from collections import OrderedDict
import concurrent.futures
import io
import json
import math
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
from numpy.lib import format as np_format
import torch
from rich.console import Console
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)
from torch.utils.data import Dataset

from src.config import AUDIO_SAMPLE_RATE
from src.data.dataset_index import load_index
from src.data.oam_sprite_mask import (
    NES_SCREEN_HEIGHT,
    NES_SCREEN_WIDTH,
    align_nes_mask_to_normalized_frame,
    resize_mask_nearest,
)
from src.data.video_frames import resize_palette_frames, validate_frame_size
from src.system_info import get_available_memory, get_effective_cpu_count


_DATASET_CONSOLE = Console()


def _log(message: str) -> None:
    _DATASET_CONSOLE.print(message)


def _load_cached_index(
    data_dir: Path,
    data_files: list[Path],
) -> dict | None:
    """Return the cached JSON index if it exists and covers exactly the current .npz files."""
    cached = load_index(data_dir)
    if cached is None:
        return None
    index_names = {entry["filename"] for entry in cached.get("files", [])}
    data_names = {p.name for p in data_files}
    if index_names != data_names:
        _log("[dataset] Cached index is stale (file list changed), falling back to file scan...")
        return None
    return cached


def has_current_normalized_index(data_dir: str | Path) -> bool:
    data_dir = Path(data_dir)
    data_files = sorted(data_dir.glob("*.npz"))
    return _load_cached_index(data_dir, data_files) is not None


def load_palette_info(data_dir: str | Path) -> dict[str, Any]:
    palette_path = Path(data_dir) / "palette.json"
    if not palette_path.is_file():
        raise FileNotFoundError(f"Missing palette.json in {palette_path.parent}")
    with palette_path.open() as handle:
        return json.load(handle)


def load_palette_tensor(data_dir: str | Path) -> torch.Tensor:
    palette_info = load_palette_info(data_dir)
    return torch.tensor(palette_info["colors_rgb"], dtype=torch.float32) / 255.0


def _read_exact(stream: io.BufferedIOBase, nbytes: int) -> bytearray:
    buf = bytearray(nbytes)
    view = memoryview(buf)
    offset = 0
    while offset < nbytes:
        chunk = stream.read(nbytes - offset)
        if not chunk:
            raise EOFError(f"Unexpected EOF while reading {nbytes} bytes (got {offset})")
        end = offset + len(chunk)
        view[offset:end] = chunk
        offset = end
    return buf


def _skip_stream_bytes(stream: Any, nbytes: int, *, seekable: bool) -> None:
    if nbytes <= 0:
        return
    if seekable:
        stream.seek(nbytes, io.SEEK_CUR)
        return
    chunk_size = 1 << 20  # 1 MiB streaming skip buffer (never allocates full array)
    remaining = nbytes
    while remaining > 0:
        skipped = stream.read(min(remaining, chunk_size))
        if not skipped:
            raise EOFError(f"Unexpected EOF while skipping {nbytes} bytes ({remaining} remaining)")
        remaining -= len(skipped)


def _read_npy_header(stream: Any) -> tuple[tuple[int, ...], bool, np.dtype]:
    version = np_format.read_magic(stream)
    if version == (1, 0):
        return np_format.read_array_header_1_0(stream)
    if version in ((2, 0), (3, 0)):
        return np_format.read_array_header_2_0(stream)
    raise ValueError(f"Unsupported .npy format version: {version}")


def _read_npz_array_slice(
    zf: zipfile.ZipFile,
    array_name: str,
    start_idx: int,
    end_idx: int,
) -> np.ndarray:
    """Read ``arr[start_idx:end_idx]`` from a .npz member without decompressing the full array."""
    member_name = f"{array_name}.npy"
    info = zf.getinfo(member_name)
    is_stored = info.compress_type == zipfile.ZIP_STORED
    with zf.open(info, "r") as stream:
        shape, fortran_order, dtype = _read_npy_header(stream)
        if fortran_order or dtype.hasobject or len(shape) == 0:
            with zf.open(info, "r") as full_stream:
                arr = np_format.read_array(full_stream, allow_pickle=False)
            return np.asarray(arr[start_idx:end_idx])
        total_rows = int(shape[0])
        s = max(0, min(int(start_idx), total_rows))
        e = max(s, min(int(end_idx), total_rows))
        row_elems = int(math.prod(shape[1:]))
        row_bytes = row_elems * int(dtype.itemsize)
        _skip_stream_bytes(stream, s * row_bytes, seekable=is_stored)
        raw = _read_exact(stream, (e - s) * row_bytes)
    return np.frombuffer(raw, dtype=dtype).reshape((e - s, *shape[1:])).copy()


def save_packed_sprite_mask(path: Path, mask: np.ndarray) -> None:
    """Save a boolean ``(T, H, W)`` sprite mask as a bit-packed compressed ``.bmz`` archive."""
    mask_bool = np.asarray(mask, dtype=np.bool_)
    if mask_bool.ndim != 3:
        raise ValueError(f"Expected 3D sprite mask (T, H, W), got shape {mask_bool.shape}")
    packed = np.packbits(mask_bool, axis=-1)
    width = np.int32(mask_bool.shape[2])
    with path.open("wb") as handle:
        np.savez_compressed(handle, packed=packed, width=width)


def _unpack_sprite_mask_slice(packed_slice: np.ndarray, width: int) -> np.ndarray:
    unpacked = np.unpackbits(packed_slice, axis=-1)
    if unpacked.shape[-1] != width:
        unpacked = unpacked[..., :width]
    return unpacked.astype(np.bool_, copy=False)


def _resolve_sequence_length(
    current_length: int | None,
    candidate_length: int,
    *,
    path: Path,
    array_name: str,
) -> int:
    if current_length is not None and candidate_length != current_length:
        raise ValueError(
            f"{path.name} has inconsistent sequence lengths: "
            f"expected {current_length}, got {candidate_length} in '{array_name}'"
        )
    return candidate_length


def _index_normalized_file(
    file_idx: int,
    path: Path,
    *,
    clip_frames: int,
    stride: int,
    include_frames: bool,
    include_audio: bool,
    include_actions: bool,
    include_ram: bool,
    load_arrays: bool,
) -> tuple[
    int,
    int,
    list[tuple[int, int]],
    int | None,
    int | None,
    float | None,
    str | None,
    str | None,
    tuple[int, ...] | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
]:
    try:
        mmap_mode = None if load_arrays else "r"
        with np.load(path, mmap_mode=mmap_mode) as npz:
            audio_width: int | None = None
            audio_sample_rate: int | None = None
            video_fps: float | None = None
            sequence_length: int | None = None
            require_frames_for_index = include_frames or not (include_audio or include_actions or include_ram)
            frame_shape: tuple[int, ...] | None = None
            loaded_frames: np.ndarray | None = None
            loaded_actions: np.ndarray | None = None
            loaded_audio: np.ndarray | None = None
            loaded_audio_lengths: np.ndarray | None = None
            loaded_ram: np.ndarray | None = None

            if require_frames_for_index:
                if "frames" not in npz.files:
                    return file_idx, 0, [], None, None, None, None, f"{path.name} is missing the 'frames' array", None, None, None, None, None, None
                frames_arr = np.asarray(npz["frames"], dtype=np.uint8) if load_arrays else npz["frames"]
                sequence_length = _resolve_sequence_length(
                    sequence_length,
                    int(frames_arr.shape[0]),
                    path=path,
                    array_name="frames",
                )
                frame_shape = tuple(int(dim) for dim in frames_arr.shape[1:])
                if load_arrays:
                    loaded_frames = np.asarray(frames_arr, dtype=np.uint8)

            if include_actions:
                if "actions" not in npz.files:
                    return file_idx, 0, [], None, None, None, None, f"{path.name} is missing the 'actions' array", frame_shape, loaded_frames, None, None, None, None
                actions = np.asarray(npz["actions"]) if load_arrays else npz["actions"]
                sequence_length = _resolve_sequence_length(
                    sequence_length,
                    int(actions.shape[0]),
                    path=path,
                    array_name="actions",
                )
                if load_arrays:
                    loaded_actions = np.asarray(actions)

            if include_ram:
                if "ram" not in npz.files:
                    return file_idx, 0, [], None, None, None, None, f"{path.name} is missing the 'ram' array", frame_shape, loaded_frames, loaded_actions, None, None, None
                ram = np.asarray(npz["ram"]) if load_arrays else npz["ram"]
                sequence_length = _resolve_sequence_length(
                    sequence_length,
                    int(ram.shape[0]),
                    path=path,
                    array_name="ram",
                )
                if load_arrays:
                    loaded_ram = np.asarray(ram)

            if include_audio:
                if "audio" not in npz.files:
                    return file_idx, 0, [], None, None, None, path.name, None, frame_shape, loaded_frames, loaded_actions, None, None, loaded_ram
                audio = np.asarray(npz["audio"]) if load_arrays else npz["audio"]
                sequence_length = _resolve_sequence_length(
                    sequence_length,
                    int(audio.shape[0]),
                    path=path,
                    array_name="audio",
                )
                audio_width = int(audio.shape[1])
                if "audio_sample_rate" in npz.files:
                    audio_sample_rate = int(np.asarray(npz["audio_sample_rate"]).item())
                if "video_fps" in npz.files:
                    video_fps = float(np.asarray(npz["video_fps"]).item())
                if load_arrays:
                    loaded_audio = np.asarray(audio)
                    if "audio_lengths" in npz.files:
                        loaded_audio_lengths = np.asarray(npz["audio_lengths"], dtype=np.int32)
                    else:
                        loaded_audio_lengths = np.full((sequence_length,), audio.shape[1], dtype=np.int32)

            if sequence_length is None:
                return (
                    file_idx,
                    0,
                    [],
                    audio_width,
                    audio_sample_rate,
                    video_fps,
                    None,
                    f"{path.name} has no arrays available to determine sequence length",
                    frame_shape,
                    loaded_frames,
                    loaded_actions,
                    loaded_audio,
                    loaded_audio_lengths,
                    loaded_ram,
                )

            if sequence_length < clip_frames:
                return (
                    file_idx,
                    0,
                    [],
                    audio_width,
                    audio_sample_rate,
                    video_fps,
                    None,
                    None,
                    frame_shape,
                    loaded_frames,
                    loaded_actions,
                    loaded_audio,
                    loaded_audio_lengths,
                    loaded_ram,
                )

            samples = [(file_idx, start_idx) for start_idx in range(0, sequence_length - clip_frames + 1, stride)]
            return (
                file_idx,
                sequence_length,
                samples,
                audio_width,
                audio_sample_rate,
                video_fps,
                None,
                None,
                frame_shape,
                loaded_frames,
                loaded_actions,
                loaded_audio,
                loaded_audio_lengths,
                loaded_ram,
            )
    except Exception as exc:
        return file_idx, 0, [], None, None, None, None, f"{path.name}: {exc}", None, None, None, None, None, None


def _balanced_shard_file_indices(
    frame_counts: list[int],
    *,
    shard_rank: int,
    num_shards: int,
) -> list[int]:
    """Assign files to ``num_shards`` ranks via greedy longest-first bin packing.

    Preserves ascending file order within each rank while keeping total frame
    counts nearly identical across ranks.
    """
    if num_shards <= 1:
        return list(range(len(frame_counts)))
    if not (0 <= shard_rank < num_shards):
        raise ValueError(f"shard_rank={shard_rank} must be in [0, {num_shards})")
    order = sorted(range(len(frame_counts)), key=lambda i: (-frame_counts[i], i))
    bin_totals = [0] * num_shards
    bins: list[list[int]] = [[] for _ in range(num_shards)]
    for file_idx in order:
        target_rank = min(range(num_shards), key=lambda r: (bin_totals[r], len(bins[r]), r))
        bins[target_rank].append(file_idx)
        bin_totals[target_rank] += frame_counts[file_idx]
    return sorted(bins[shard_rank])


class NormalizedSequenceDataset(Dataset):
    def __init__(
        self,
        data_dir: str | Path,
        clip_frames: int,
        *,
        frame_size: int | None = None,
        include_frames: bool = True,
        include_audio: bool = False,
        include_actions: bool = False,
        include_ram: bool = False,
        include_sprite_masks: bool = False,
        stride: int = 1,
        subset_n: int = 0,
        seed: int = 42,
        num_workers: int | None = None,
        system_info: dict[str, Any] | None = None,
        shard_rank: int = 0,
        num_shards: int = 1,
    ) -> None:
        super().__init__()
        if clip_frames <= 0:
            raise ValueError("clip_frames must be positive")
        if stride <= 0:
            raise ValueError("stride must be positive")
        if num_shards < 1:
            raise ValueError("num_shards must be >= 1")
        if not (0 <= shard_rank < num_shards):
            raise ValueError(f"shard_rank={shard_rank} must be in [0, {num_shards})")
        self.shard_rank = int(shard_rank)
        self.num_shards = int(num_shards)

        if num_workers is None:
            num_workers = get_effective_cpu_count(system_info)
        index_workers = max(int(num_workers), 1)

        self.data_dir = Path(data_dir)
        self.clip_frames = clip_frames
        self.frame_size = validate_frame_size(frame_size)
        self.include_frames = include_frames
        self.include_audio = include_audio
        self.include_actions = include_actions
        self.include_ram = include_ram
        self.include_sprite_masks = include_sprite_masks
        self.stride = stride
        self._ram_frame_step = stride if (clip_frames == 1 and stride > 1) else 1
        self.data_files = sorted(self.data_dir.glob("*.npz"))
        self._sample_offsets: np.ndarray = np.zeros(1, dtype=np.int64)
        self._subset_samples: np.ndarray | None = None
        self._num_samples: int = 0
        self._zip_cache: OrderedDict[int, zipfile.ZipFile] = OrderedDict()
        self._zip_cache_max: int = 32
        self._bmz_cache: OrderedDict[int, tuple[zipfile.ZipFile, int]] = OrderedDict()
        self._bmz_cache_max: int = 32
        self._frames_sidecar_cache: dict[int, np.ndarray | None] = {}
        self._sprite_mask_cache: dict[int, np.ndarray | None] = {}
        self._packed_sprite_masks_by_file: list[tuple[np.ndarray, int] | None] | None = None
        self.frames_by_file: list[np.ndarray] | None = None
        self.actions_by_file: list[np.ndarray] | None = None
        self.audio_by_file: list[np.ndarray] | None = None
        self.audio_lengths_by_file: list[np.ndarray] | None = None
        self.ram_by_file: list[np.ndarray] | None = None
        self.ram_n_bytes: int | None = None
        self.audio_frame_size: int | None = None
        self.audio_sample_rate = AUDIO_SAMPLE_RATE
        self.audio_sample_rate_by_file: list[int | None] = []
        self.video_fps_by_file: list[float | None] = []
        self.source_frame_height: int | None = None
        self.source_frame_width: int | None = None
        self.frame_height: int | None = None
        self.frame_width: int | None = None
        self.num_files = len(self.data_files)
        self.total_frames = 0
        self.dataset_bytes = sum(path.stat().st_size for path in self.data_files)

        if not self.data_files:
            raise FileNotFoundError(f"No .npz files found in {self.data_dir}")

        missing_audio: list[str] = []
        index_errors: list[str] = []
        frame_counts = [0] * self.num_files
        audio_widths: list[int | None] = [None] * self.num_files
        audio_sample_rates: list[int | None] = [None] * self.num_files
        video_fps_values: list[float | None] = [None] * self.num_files
        frame_shapes: list[tuple[int, ...] | None] = [None] * self.num_files

        available = get_available_memory(system_info)
        headroom = max(2 * 2**30, 4 * 2**30 * self.num_shards if self.num_shards > 1 else 2 * 2**30)
        per_rank_ram_budget = max(available - headroom, 0) // self.num_shards if available > 0 else 0
        load_during_index = False
        use_live_progress = Progress is not None and sys.stdout.isatty()

        # ── Fast path: use pre-built JSON index ──────────────────────────
        cached_index = _load_cached_index(self.data_dir, self.data_files)

        if cached_index is not None:
            _log(f"[dataset] Using cached index for {self.num_files:,} files (stride={self.stride})...")
            filename_to_idx = {path.name: i for i, path in enumerate(self.data_files)}
            require_frames = include_frames or not (include_audio or include_actions or include_ram)
            for entry in cached_index["files"]:
                file_idx = filename_to_idx.get(entry["filename"])
                if file_idx is None:
                    continue
                arrays = entry.get("arrays", [])
                fc = entry.get("frame_count", 0)

                if require_frames and "frames" not in arrays:
                    index_errors.append(f"{entry['filename']} is missing the 'frames' array")
                    continue
                if include_actions and "actions" not in arrays:
                    index_errors.append(f"{entry['filename']} is missing the 'actions' array")
                    continue
                if include_ram and "ram" not in arrays:
                    index_errors.append(f"{entry['filename']} is missing the 'ram' array")
                    continue
                if include_audio and "audio" not in arrays:
                    missing_audio.append(entry["filename"])
                    continue

                frame_counts[file_idx] = fc
                if "frame_shape" in entry:
                    frame_shapes[file_idx] = tuple(entry["frame_shape"])
                if "audio_width" in entry:
                    audio_widths[file_idx] = entry["audio_width"]
                audio_sample_rates[file_idx] = entry.get("audio_sample_rate")
                video_fps_values[file_idx] = entry.get("video_fps")
        else:
            # ── Slow path: open every .npz to discover metadata ──────────
            # Conservative gate: avoid a second pass only when disk size is comfortably below RAM budget.
            load_during_index = (
                self.num_shards == 1
                and self._ram_frame_step == 1
                and available > 0
                and self.dataset_bytes < max(available - headroom, 0) * 0.5
            )
            if load_during_index:
                if self.include_frames:
                    self.frames_by_file = [None] * self.num_files
                if self.include_actions:
                    self.actions_by_file = [None] * self.num_files
                if self.include_audio:
                    self.audio_by_file = [None] * self.num_files
                    self.audio_lengths_by_file = [None] * self.num_files
                if self.include_ram:
                    self.ram_by_file = [None] * self.num_files

            _log(f"[dataset] Indexing {self.num_files:,} data files (stride={self.stride})...")
            index_start = time.time()
            last_index_report = index_start
            completed_index = 0
            with concurrent.futures.ThreadPoolExecutor(max_workers=index_workers) as pool:
                futures = {
                    pool.submit(
                        _index_normalized_file,
                        file_idx,
                        path,
                        clip_frames=self.clip_frames,
                        stride=self.stride,
                        include_frames=self.include_frames,
                        include_audio=self.include_audio,
                        include_actions=self.include_actions,
                        include_ram=self.include_ram,
                        load_arrays=load_during_index,
                    ): file_idx
                    for file_idx, path in enumerate(self.data_files)
                }
                if use_live_progress:
                    assert _DATASET_CONSOLE is not None
                    with Progress(
                        SpinnerColumn(style="cyan"),
                        TextColumn("[progress.description]{task.description}"),
                        BarColumn(bar_width=None),
                        TextColumn("[progress.percentage]{task.completed}/{task.total}"),
                        TextColumn("[cyan]{task.fields[rate]:>6.1f} files/s"),
                        TimeElapsedColumn(),
                        refresh_per_second=8,
                        console=_DATASET_CONSOLE,
                    ) as progress:
                        index_task = progress.add_task("Indexing files", total=self.num_files, rate=0.0)
                        for future in concurrent.futures.as_completed(futures):
                            (
                                file_idx,
                                frame_count,
                                samples,
                                audio_width,
                                audio_sample_rate,
                                video_fps,
                                missing_audio_name,
                                error,
                                frame_shape,
                                loaded_frames,
                                loaded_actions,
                                loaded_audio,
                                loaded_audio_lengths,
                                loaded_ram,
                            ) = future.result()
                            if missing_audio_name is not None:
                                missing_audio.append(missing_audio_name)
                            elif error is not None:
                                index_errors.append(error)
                            else:
                                frame_counts[file_idx] = frame_count
                                audio_widths[file_idx] = audio_width
                                audio_sample_rates[file_idx] = audio_sample_rate
                                video_fps_values[file_idx] = video_fps
                                frame_shapes[file_idx] = frame_shape
                                if load_during_index:
                                    if self.include_frames and self.frames_by_file is not None:
                                        self.frames_by_file[file_idx] = loaded_frames
                                    if self.include_actions and self.actions_by_file is not None:
                                        self.actions_by_file[file_idx] = loaded_actions
                                    if self.include_audio and self.audio_by_file is not None and self.audio_lengths_by_file is not None:
                                        self.audio_by_file[file_idx] = loaded_audio
                                        self.audio_lengths_by_file[file_idx] = loaded_audio_lengths
                                    if self.include_ram and self.ram_by_file is not None:
                                        self.ram_by_file[file_idx] = loaded_ram

                            completed_index += 1
                            elapsed = max(time.time() - index_start, 1e-9)
                            progress.update(index_task, advance=1, rate=completed_index / elapsed)
                else:
                    for future in concurrent.futures.as_completed(futures):
                        (
                            file_idx,
                            frame_count,
                            samples,
                            audio_width,
                            audio_sample_rate,
                            video_fps,
                            missing_audio_name,
                            error,
                            frame_shape,
                            loaded_frames,
                            loaded_actions,
                            loaded_audio,
                            loaded_audio_lengths,
                            loaded_ram,
                        ) = future.result()
                        if missing_audio_name is not None:
                            missing_audio.append(missing_audio_name)
                        elif error is not None:
                            index_errors.append(error)
                        else:
                            frame_counts[file_idx] = frame_count
                            audio_widths[file_idx] = audio_width
                            audio_sample_rates[file_idx] = audio_sample_rate
                            video_fps_values[file_idx] = video_fps
                            frame_shapes[file_idx] = frame_shape
                            if load_during_index:
                                if self.include_frames and self.frames_by_file is not None:
                                    self.frames_by_file[file_idx] = loaded_frames
                                if self.include_actions and self.actions_by_file is not None:
                                    self.actions_by_file[file_idx] = loaded_actions
                                if self.include_audio and self.audio_by_file is not None and self.audio_lengths_by_file is not None:
                                    self.audio_by_file[file_idx] = loaded_audio
                                    self.audio_lengths_by_file[file_idx] = loaded_audio_lengths
                                if self.include_ram and self.ram_by_file is not None:
                                    self.ram_by_file[file_idx] = loaded_ram

                        completed_index += 1
                        now = time.time()
                        if completed_index == self.num_files or now - last_index_report >= 2.0:
                            elapsed = max(now - index_start, 1e-9)
                            rate = completed_index / elapsed
                            _log(
                                f"  Indexed {completed_index}/{self.num_files} files "
                                f"({rate:.1f} files/s)"
                            )
                            last_index_report = now

        if index_errors:
            preview = "; ".join(index_errors[:3])
            raise ValueError(f"Failed to index normalized dataset: {preview}")

        if missing_audio:
            preview = ", ".join(missing_audio[:3])
            raise ValueError(
                "Normalized dataset is missing audio arrays. Re-run scripts/normalize.py before training the audio VAE. "
                f"Examples: {preview}"
            )

        valid_files = [i for i, frame_count in enumerate(frame_counts) if frame_count > 0]
        if len(valid_files) < self.num_files:
            skipped = self.num_files - len(valid_files)
            _log(f"Dropped {skipped} file(s) with no usable frames")
            self.data_files = [self.data_files[i] for i in valid_files]
            frame_counts = [frame_counts[i] for i in valid_files]
            audio_widths = [audio_widths[i] for i in valid_files]
            audio_sample_rates = [audio_sample_rates[i] for i in valid_files]
            video_fps_values = [video_fps_values[i] for i in valid_files]
            frame_shapes = [frame_shapes[i] for i in valid_files]
            if self.frames_by_file is not None:
                self.frames_by_file = [self.frames_by_file[i] for i in valid_files]
            if self.actions_by_file is not None:
                self.actions_by_file = [self.actions_by_file[i] for i in valid_files]
            if self.audio_by_file is not None:
                self.audio_by_file = [self.audio_by_file[i] for i in valid_files]
            if self.audio_lengths_by_file is not None:
                self.audio_lengths_by_file = [self.audio_lengths_by_file[i] for i in valid_files]
            if self.ram_by_file is not None:
                self.ram_by_file = [self.ram_by_file[i] for i in valid_files]
            self.num_files = len(self.data_files)

        # In multi-GPU DDP, shard episodes across ranks when full replication
        # would exceed available host RAM, keeping 1x total RAM across all ranks.
        if self.num_shards > 1 and self.num_files >= self.num_shards:
            shape_probe = next((shape for shape in frame_shapes if shape is not None), None)
            stored_frames_est = sum(
                (fc + self._ram_frame_step - 1) // self._ram_frame_step for fc in frame_counts
            )
            est_frame_bytes = (
                stored_frames_est * int(math.prod(shape_probe))
                if (self.include_frames and shape_probe is not None)
                else 0
            )
            est_mask_bytes = (
                stored_frames_est * ((self.frame_height or 224) * (((self.frame_width or 224) + 7) // 8))
                if self.include_sprite_masks
                else 0
            )
            if per_rank_ram_budget > 0 and (est_frame_bytes + est_mask_bytes) >= int(per_rank_ram_budget * 0.75):
                keep = _balanced_shard_file_indices(
                    frame_counts,
                    shard_rank=self.shard_rank,
                    num_shards=self.num_shards,
                )
                self.data_files = [self.data_files[i] for i in keep]
                frame_counts = [frame_counts[i] for i in keep]
                audio_widths = [audio_widths[i] for i in keep]
                audio_sample_rates = [audio_sample_rates[i] for i in keep]
                video_fps_values = [video_fps_values[i] for i in keep]
                frame_shapes = [frame_shapes[i] for i in keep]
                self.num_files = len(self.data_files)
                _log(
                    f"[dataset:shard {self.shard_rank}/{self.num_shards}] "
                    f"Assigned {self.num_files:,} balanced files ({sum(frame_counts):,} frames) "
                    f"to fit all ranks in RAM ({per_rank_ram_budget / 2**30:.1f} GB budget/rank)."
                )

        # Compact O(num_files) prefix-sum sample index (~6 KB vs ~380 MB for 3.3M Python tuples)
        windows_per_file = np.array(
            [
                ((fc - self.clip_frames) // self.stride + 1) if fc >= self.clip_frames else 0
                for fc in frame_counts
            ],
            dtype=np.int64,
        )
        self._sample_offsets = np.empty(self.num_files + 1, dtype=np.int64)
        self._sample_offsets[0] = 0
        np.cumsum(windows_per_file, out=self._sample_offsets[1:])
        self._num_samples = int(self._sample_offsets[-1])
        _log(f"Indexing complete. Collected {self._num_samples:,} windows across {self.num_files:,} files.")

        if self.include_audio:
            widths = [width for width in audio_widths if width is not None]
            if widths:
                expected_width = widths[0]
                if any(width != expected_width for width in widths):
                    raise ValueError("Inconsistent audio frame width across normalized files")
                self.audio_frame_size = expected_width

            sample_rates = [sample_rate for sample_rate in audio_sample_rates if sample_rate is not None]
            if sample_rates:
                first_sample_rate = sample_rates[0]
                if any(sample_rate != first_sample_rate for sample_rate in sample_rates):
                    raise ValueError("Inconsistent audio sample rate across normalized files")
                self.audio_sample_rate = first_sample_rate

            self.audio_sample_rate_by_file = [
                sample_rate if sample_rate is not None else self.audio_sample_rate
                for sample_rate in audio_sample_rates
            ]
            self.video_fps_by_file = video_fps_values

        if subset_n > 0 and subset_n < self._num_samples:
            rng = np.random.default_rng(seed)
            indices = np.sort(rng.choice(self._num_samples, size=subset_n, replace=False))
            file_idxs = np.searchsorted(self._sample_offsets, indices, side="right") - 1
            start_idxs = (indices - self._sample_offsets[file_idxs]) * self.stride
            self._subset_samples = np.stack((file_idxs, start_idxs), axis=1).astype(np.int32)
            self._num_samples = int(self._subset_samples.shape[0])

        shape_sample = next((shape for shape in frame_shapes if shape is not None), None)
        if shape_sample is not None:
            self.source_frame_height = int(shape_sample[-2])
            self.source_frame_width = int(shape_sample[-1])
            self.frame_height = self.frame_size
            self.frame_width = self.frame_size

        self.total_frames = sum(frame_counts)
        ram_stored_frames = sum(
            (fc + self._ram_frame_step - 1) // self._ram_frame_step for fc in frame_counts
        )
        self.dataset_bytes = sum(path.stat().st_size for path in self.data_files)

        if self.total_frames > 0:
            total_bytes = 0
            if self.include_frames:
                shape_sample = next((shape for shape in frame_shapes if shape is not None), None)
                if shape_sample is None:
                    raise RuntimeError("Could not determine frame shape during indexing")
                # Normalized frames are palette indices stored as uint8.
                total_bytes += ram_stored_frames * int(math.prod(shape_sample))

            if self.include_actions:
                if self.actions_by_file is not None:
                    first_actions = next((arr for arr in self.actions_by_file if arr is not None), None)
                    if first_actions is not None:
                        total_bytes += ram_stored_frames * int(np.asarray(first_actions[0]).nbytes)
                else:
                    with np.load(self.data_files[0], mmap_mode="r") as probe_npz:
                        probe_actions = probe_npz["actions"]
                        total_bytes += ram_stored_frames * int(np.asarray(probe_actions[0]).nbytes)

            if self.include_audio:
                if self.audio_by_file is not None:
                    first_audio = next((arr for arr in self.audio_by_file if arr is not None), None)
                    if first_audio is not None:
                        total_bytes += ram_stored_frames * int(np.asarray(first_audio[0]).nbytes)
                else:
                    with np.load(self.data_files[0], mmap_mode="r") as probe_npz:
                        probe_audio = probe_npz["audio"]
                        bytes_per_audio_frame = int(math.prod(probe_audio.shape[1:]) * probe_audio.dtype.itemsize)
                        total_bytes += ram_stored_frames * bytes_per_audio_frame

                if self.audio_lengths_by_file is not None:
                    first_lengths = next((arr for arr in self.audio_lengths_by_file if arr is not None), None)
                    if first_lengths is not None:
                        total_bytes += ram_stored_frames * int(np.asarray(first_lengths[0]).nbytes)
                else:
                    with np.load(self.data_files[0], mmap_mode="r") as probe_npz:
                        if "audio_lengths" in probe_npz.files:
                            probe_lengths = probe_npz["audio_lengths"]
                            total_bytes += ram_stored_frames * int(np.asarray(probe_lengths[0]).nbytes)

            if self.include_ram:
                if self.ram_by_file is not None:
                    first_ram = next((arr for arr in self.ram_by_file if arr is not None), None)
                    if first_ram is not None:
                        self.ram_n_bytes = first_ram.shape[1]
                        total_bytes += ram_stored_frames * int(np.asarray(first_ram[0]).nbytes)
                else:
                    with np.load(self.data_files[0], mmap_mode="r") as probe_npz:
                        if "ram" in probe_npz.files:
                            probe_ram = probe_npz["ram"]
                            self.ram_n_bytes = probe_ram.shape[1]
                            total_bytes += ram_stored_frames * int(math.prod(probe_ram.shape[1:]) * probe_ram.dtype.itemsize)

            if per_rank_ram_budget > 0 and total_bytes < per_rank_ram_budget:
                if load_during_index and (
                    (not self.include_frames or self.frames_by_file is not None)
                    and (not self.include_actions or self.actions_by_file is not None)
                    and (not self.include_audio or (self.audio_by_file is not None and self.audio_lengths_by_file is not None))
                    and (not self.include_ram or self.ram_by_file is not None)
                ):
                    loaded_bytes = 0
                    if self.frames_by_file is not None:
                        loaded_bytes += int(sum(frames.nbytes for frames in self.frames_by_file if frames is not None))
                    if self.include_actions and self.actions_by_file is not None:
                        loaded_bytes += int(sum(actions.nbytes for actions in self.actions_by_file if actions is not None))
                    if self.include_audio and self.audio_by_file is not None and self.audio_lengths_by_file is not None:
                        loaded_bytes += int(sum(audio.nbytes for audio in self.audio_by_file if audio is not None))
                        loaded_bytes += int(sum(lengths.nbytes for lengths in self.audio_lengths_by_file if lengths is not None))
                    if self.include_ram and self.ram_by_file is not None:
                        loaded_bytes += int(sum(ram.nbytes for ram in self.ram_by_file if ram is not None))
                    _log(f"Loaded {loaded_bytes / 2**30:.1f} GB into RAM during indexing (single pass)")
                    return

                _log(
                    f"Loading dataset into RAM ({total_bytes / 2**30:.1f} GB, "
                    f"{per_rank_ram_budget / 2**30:.1f} GB per-rank budget)..."
                )

                if self.include_frames:
                    self.frames_by_file = [None] * self.num_files
                if self.include_actions:
                    self.actions_by_file = [None] * self.num_files
                if self.include_audio:
                    self.audio_by_file = [None] * self.num_files
                    self.audio_lengths_by_file = [None] * self.num_files
                if self.include_ram:
                    self.ram_by_file = [None] * self.num_files

                ram_step = self._ram_frame_step

                def _load_file(file_idx: int):
                    with np.load(self.data_files[file_idx]) as npz:
                        if self.include_frames:
                            raw_frames = np.asarray(npz["frames"], dtype=np.uint8)
                            frames = np.ascontiguousarray(raw_frames[::ram_step]) if ram_step > 1 else raw_frames
                            del raw_frames
                        else:
                            frames = None
                        if self.include_actions:
                            raw_act = np.asarray(npz["actions"])
                            actions = np.ascontiguousarray(raw_act[::ram_step]) if ram_step > 1 else raw_act
                            del raw_act
                        else:
                            actions = None
                        if self.include_audio:
                            raw_aud = np.asarray(npz["audio"])
                            audio = np.ascontiguousarray(raw_aud[::ram_step]) if ram_step > 1 else raw_aud
                            del raw_aud
                        else:
                            audio = None
                        if self.include_ram and "ram" in npz.files:
                            raw_ram = np.asarray(npz["ram"])
                            ram = np.ascontiguousarray(raw_ram[::ram_step]) if ram_step > 1 else raw_ram
                            del raw_ram
                        else:
                            ram = None
                        lengths = None
                        sample_rate = None
                        video_fps = None
                        if self.include_audio:
                            if "audio_lengths" in npz.files:
                                raw_len = np.asarray(npz["audio_lengths"], dtype=np.int32)
                                lengths = np.ascontiguousarray(raw_len[::ram_step]) if ram_step > 1 else raw_len
                                del raw_len
                            else:
                                num_frames = audio.shape[0]
                                lengths = np.full((num_frames,), audio.shape[1], dtype=np.int32)
                            if "audio_sample_rate" in npz.files:
                                sample_rate = int(np.asarray(npz["audio_sample_rate"]).item())
                            if "video_fps" in npz.files:
                                video_fps = float(np.asarray(npz["video_fps"]).item())
                    return file_idx, frames, actions, audio, lengths, sample_rate, video_fps, ram

                load_start = time.time()
                last_load_report = load_start
                completed_load = 0
                with concurrent.futures.ThreadPoolExecutor(max_workers=index_workers) as pool:
                    futures = [pool.submit(_load_file, file_idx) for file_idx in range(self.num_files)]
                    if use_live_progress:
                        assert _DATASET_CONSOLE is not None
                        with Progress(
                            SpinnerColumn(style="green"),
                            TextColumn("[progress.description]{task.description}"),
                            BarColumn(bar_width=None),
                            TextColumn("[progress.percentage]{task.completed}/{task.total}"),
                            TextColumn("[green]{task.fields[rate]:>6.1f} files/s"),
                            TimeElapsedColumn(),
                            refresh_per_second=8,
                            console=_DATASET_CONSOLE,
                        ) as progress:
                            load_task = progress.add_task("Loading files into RAM", total=self.num_files, rate=0.0)
                            for future in concurrent.futures.as_completed(futures):
                                file_idx, frames, actions, audio, lengths, sample_rate, video_fps, ram = future.result()
                                if self.include_frames and self.frames_by_file is not None:
                                    self.frames_by_file[file_idx] = frames
                                if self.include_actions and self.actions_by_file is not None:
                                    self.actions_by_file[file_idx] = actions
                                if self.include_audio and self.audio_by_file is not None and self.audio_lengths_by_file is not None:
                                    self.audio_by_file[file_idx] = audio
                                    self.audio_lengths_by_file[file_idx] = lengths
                                    if sample_rate is not None:
                                        self.audio_sample_rate_by_file[file_idx] = sample_rate
                                    if video_fps is not None:
                                        self.video_fps_by_file[file_idx] = video_fps
                                if self.include_ram and self.ram_by_file is not None:
                                    self.ram_by_file[file_idx] = ram

                                completed_load += 1
                                elapsed = max(time.time() - load_start, 1e-9)
                                progress.update(load_task, advance=1, rate=completed_load / elapsed)
                    else:
                        for future in concurrent.futures.as_completed(futures):
                            file_idx, frames, actions, audio, lengths, sample_rate, video_fps, ram = future.result()
                            if self.include_frames and self.frames_by_file is not None:
                                self.frames_by_file[file_idx] = frames
                            if self.include_actions and self.actions_by_file is not None:
                                self.actions_by_file[file_idx] = actions
                            if self.include_audio and self.audio_by_file is not None and self.audio_lengths_by_file is not None:
                                self.audio_by_file[file_idx] = audio
                                self.audio_lengths_by_file[file_idx] = lengths
                                if sample_rate is not None:
                                    self.audio_sample_rate_by_file[file_idx] = sample_rate
                                if video_fps is not None:
                                    self.video_fps_by_file[file_idx] = video_fps
                            if self.include_ram and self.ram_by_file is not None:
                                self.ram_by_file[file_idx] = ram

                            completed_load += 1
                            now = time.time()
                            if completed_load == self.num_files or now - last_load_report >= 2.0:
                                elapsed = max(now - load_start, 1e-9)
                                rate = completed_load / elapsed
                                _log(
                                    f"  Loaded {completed_load}/{self.num_files} files into RAM "
                                    f"({rate:.1f} files/s)"
                                )
                                last_load_report = now

                loaded_bytes = 0
                if self.frames_by_file is not None:
                    loaded_bytes += int(sum(frames.nbytes for frames in self.frames_by_file if frames is not None))
                if self.include_actions and self.actions_by_file is not None:
                    loaded_bytes += int(sum(actions.nbytes for actions in self.actions_by_file if actions is not None))
                if self.include_audio and self.audio_by_file is not None and self.audio_lengths_by_file is not None:
                    loaded_bytes += int(sum(audio.nbytes for audio in self.audio_by_file if audio is not None))
                    loaded_bytes += int(sum(lengths.nbytes for lengths in self.audio_lengths_by_file if lengths is not None))
                if self.include_ram and self.ram_by_file is not None:
                    loaded_bytes += int(sum(ram.nbytes for ram in self.ram_by_file if ram is not None))
                _log(f"Loaded {loaded_bytes / 2**30:.1f} GB into RAM")

                # If bit-packed .sprite_mask.bmz sidecars exist and comfortably fit in remaining RAM,
                # preload them in packed uint8 form (~1/8 size) for zero-IO training.
                if self.include_sprite_masks:
                    bmz_paths = [self._sprite_mask_bmz_path(i) for i in range(self.num_files)]
                    if any(p.is_file() for p in bmz_paths):
                        est_packed_bytes = ram_stored_frames * ((self.frame_height or 224) * (((self.frame_width or 224) + 7) // 8))
                        rem_ram = max(per_rank_ram_budget - loaded_bytes, 0)
                        if est_packed_bytes < rem_ram:
                            def _load_bmz(fi: int) -> tuple[int, tuple[np.ndarray, int] | None]:
                                bp = bmz_paths[fi]
                                if not bp.is_file():
                                    return fi, None
                                with zipfile.ZipFile(bp, "r") as bzf:
                                    with bzf.open("packed.npy", "r") as s:
                                        packed_arr = np.asarray(np_format.read_array(s, allow_pickle=False), dtype=np.uint8)
                                        if ram_step > 1:
                                            packed_arr = np.ascontiguousarray(packed_arr[::ram_step])
                                    with bzf.open("width.npy", "r") as s:
                                        w = int(np.asarray(np_format.read_array(s, allow_pickle=False)).item())
                                return fi, (packed_arr, w)

                            self._packed_sprite_masks_by_file = [None] * self.num_files
                            with concurrent.futures.ThreadPoolExecutor(max_workers=index_workers) as pool:
                                for fi, item in pool.map(_load_bmz, range(self.num_files)):
                                    self._packed_sprite_masks_by_file[fi] = item
                            bmz_bytes = sum(
                                item[0].nbytes for item in self._packed_sprite_masks_by_file if item is not None
                            )
                            _log(f"Loaded bit-packed sprite masks into RAM ({bmz_bytes / 2**30:.1f} GB)")
            else:
                if load_during_index:
                    self.frames_by_file = None
                    self.actions_by_file = None
                    self.audio_by_file = None
                    self.audio_lengths_by_file = None
                    self.ram_by_file = None
                _log(
                    f"Dataset too large for RAM ({total_bytes / 2**30:.1f} GB, "
                    f"{available / 2**30:.1f} GB available). Using low-RAM streaming / sidecar mmap."
                )

    def __len__(self) -> int:
        return self._num_samples

    def _resolve_sample(self, idx: int) -> tuple[int, int]:
        if idx < 0:
            idx += self._num_samples
        if idx < 0 or idx >= self._num_samples:
            raise IndexError(f"Sample index {idx} out of range for dataset of length {self._num_samples}")
        if self._subset_samples is not None:
            row = self._subset_samples[idx]
            return int(row[0]), int(row[1])
        file_idx = int(np.searchsorted(self._sample_offsets, idx, side="right")) - 1
        start_idx = int(idx - self._sample_offsets[file_idx]) * self.stride
        return file_idx, start_idx

    def __del__(self) -> None:
        for zf in getattr(self, "_zip_cache", {}).values():
            try:
                zf.close()
            except Exception:
                pass
        for bzf, _ in getattr(self, "_bmz_cache", {}).values():
            try:
                bzf.close()
            except Exception:
                pass

    def _get_zip(self, file_idx: int) -> zipfile.ZipFile:
        zf = self._zip_cache.get(file_idx)
        if zf is not None:
            self._zip_cache.move_to_end(file_idx)
            return zf
        zf = zipfile.ZipFile(self.data_files[file_idx], "r")
        self._zip_cache[file_idx] = zf
        while len(self._zip_cache) > self._zip_cache_max:
            _, evicted = self._zip_cache.popitem(last=False)
            try:
                evicted.close()
            except Exception:
                pass
        return zf

    def _frames_sidecar_path(self, file_idx: int) -> Path:
        path = self.data_files[file_idx]
        return path.parent / f"{path.stem}.frames.npy"

    def _get_frames_sidecar(self, file_idx: int) -> np.ndarray | None:
        if file_idx in self._frames_sidecar_cache:
            return self._frames_sidecar_cache[file_idx]
        sidecar_path = self._frames_sidecar_path(file_idx)
        arr = np.load(sidecar_path, mmap_mode="r") if sidecar_path.is_file() else None
        self._frames_sidecar_cache[file_idx] = arr
        return arr

    def _sprite_mask_bmz_path(self, file_idx: int) -> Path:
        path = self.data_files[file_idx]
        return path.parent / f"{path.stem}.sprite_mask.bmz"

    def _get_sprite_mask_bmz(self, file_idx: int) -> tuple[zipfile.ZipFile, int] | None:
        cached = self._bmz_cache.get(file_idx)
        if cached is not None:
            self._bmz_cache.move_to_end(file_idx)
            return cached
        bmz_path = self._sprite_mask_bmz_path(file_idx)
        if not bmz_path.is_file():
            return None
        bzf = zipfile.ZipFile(bmz_path, "r")
        with bzf.open("width.npy", "r") as s:
            width = int(np.asarray(np_format.read_array(s, allow_pickle=False)).item())
        self._bmz_cache[file_idx] = (bzf, width)
        while len(self._bmz_cache) > self._bmz_cache_max:
            _, (evicted, _) = self._bmz_cache.popitem(last=False)
            try:
                evicted.close()
            except Exception:
                pass
        return bzf, width

    def _sprite_mask_sidecar_path(self, file_idx: int) -> Path:
        path = self.data_files[file_idx]
        return path.parent / f"{path.stem}.sprite_mask.npy"

    def _ram_slice_bounds(self, start_idx: int, end_idx: int) -> tuple[int, int]:
        if self._ram_frame_step > 1:
            rs = start_idx // self._ram_frame_step
            return rs, rs + 1
        return start_idx, end_idx

    def _read_sprite_mask_slice(self, file_idx: int, start_idx: int, end_idx: int) -> np.ndarray | None:
        if self._packed_sprite_masks_by_file is not None:
            item = self._packed_sprite_masks_by_file[file_idx]
            if item is not None:
                packed_arr, width = item
                rs, re = self._ram_slice_bounds(start_idx, end_idx)
                if re > int(packed_arr.shape[0]):
                    raise ValueError(
                        f"{self._sprite_mask_bmz_path(file_idx).name} has {packed_arr.shape[0]} frames, "
                        f"but sample needs frames [{rs}, {re})"
                    )
                return _unpack_sprite_mask_slice(packed_arr[rs:re], width)

        bmz_entry = self._get_sprite_mask_bmz(file_idx)
        if bmz_entry is not None:
            bzf, width = bmz_entry
            packed_slice = _read_npz_array_slice(bzf, "packed", start_idx, end_idx)
            if packed_slice.shape[0] != (end_idx - start_idx):
                raise ValueError(
                    f"{self._sprite_mask_bmz_path(file_idx).name} did not have enough frames "
                    f"for [{start_idx}, {end_idx})"
                )
            return _unpack_sprite_mask_slice(packed_slice, width)

        mask_array = self._get_sprite_mask_array(file_idx)
        if mask_array is None:
            return None
        if mask_array.ndim != 3:
            raise ValueError(f"Expected sprite mask shape (T, H, W), got {mask_array.shape}")
        if end_idx > int(mask_array.shape[0]):
            raise ValueError(
                f"{self._sprite_mask_sidecar_path(file_idx).name} has {mask_array.shape[0]} frames, "
                f"but sample needs frames [{start_idx}, {end_idx})"
            )
        return mask_array[start_idx:end_idx]

    def _get_sprite_mask_array(self, file_idx: int) -> np.ndarray | None:
        if file_idx in self._sprite_mask_cache:
            return self._sprite_mask_cache[file_idx]

        sidecar_path = self._sprite_mask_sidecar_path(file_idx)
        if sidecar_path.is_file():
            mask = np.load(sidecar_path, mmap_mode="r")
        else:
            zf = self._get_zip(file_idx)
            if "sprite_mask.npy" in zf.namelist():
                with zf.open("sprite_mask.npy", "r") as stream:
                    mask = np_format.read_array(stream, allow_pickle=False)
            else:
                mask = None
        self._sprite_mask_cache[file_idx] = mask
        return mask

    def _align_sprite_masks(self, masks: np.ndarray, target_shape: tuple[int, int]) -> np.ndarray:
        mask_values = np.asarray(masks, dtype=bool)
        if mask_values.ndim != 3:
            raise ValueError(f"Expected sprite mask shape (T, H, W), got {mask_values.shape}")
        if mask_values.shape[-2:] == target_shape:
            return np.ascontiguousarray(mask_values)
        if mask_values.shape[-2:] == (NES_SCREEN_HEIGHT, NES_SCREEN_WIDTH):
            aligned = [
                align_nes_mask_to_normalized_frame(frame_mask, target_shape)
                for frame_mask in mask_values
            ]
            return np.ascontiguousarray(np.stack(aligned, axis=0))
        resized = [resize_mask_nearest(frame_mask, target_shape) for frame_mask in mask_values]
        return np.ascontiguousarray(np.stack(resized, axis=0))

    def __getitem__(self, idx: int) -> dict[str, Any]:
        file_idx, start_idx = self._resolve_sample(int(idx))
        end_idx = start_idx + self.clip_frames
        ram_start, ram_end = self._ram_slice_bounds(start_idx, end_idx)

        zf: zipfile.ZipFile | None = None
        sample: dict[str, Any] = {
            "file_idx": file_idx,
            "start_idx": start_idx,
        }

        if self.include_frames:
            if self.frames_by_file is not None:
                frames = self.frames_by_file[file_idx][ram_start:ram_end]
            else:
                sidecar = self._get_frames_sidecar(file_idx)
                if sidecar is not None:
                    frames = sidecar[start_idx:end_idx]
                else:
                    zf = self._get_zip(file_idx)
                    frames = _read_npz_array_slice(zf, "frames", start_idx, end_idx)
            frames = np.asarray(frames, dtype=np.uint8)
            if self.frame_height is not None and self.frame_width is not None:
                frames = resize_palette_frames(
                    frames,
                    target_height=self.frame_height,
                    target_width=self.frame_width,
                )
            # Keep palette frames compact over CPU->GPU transfer; cast to long only on device.
            sample["frames"] = torch.from_numpy(np.asarray(frames, dtype=np.uint8).copy())

        if self.include_actions:
            if self.actions_by_file is not None:
                actions = self.actions_by_file[file_idx][ram_start:ram_end]
            else:
                if zf is None:
                    zf = self._get_zip(file_idx)
                actions = _read_npz_array_slice(zf, "actions", start_idx, end_idx)
            sample["actions"] = torch.from_numpy(np.asarray(actions).copy())

        if self.include_audio:
            if self.audio_by_file is not None and self.audio_lengths_by_file is not None:
                audio = self.audio_by_file[file_idx][ram_start:ram_end]
                lengths = self.audio_lengths_by_file[file_idx][ram_start:ram_end]
                sample_rate = self.audio_sample_rate_by_file[file_idx]
                video_fps = self.video_fps_by_file[file_idx]
            else:
                if zf is None:
                    zf = self._get_zip(file_idx)
                names = set(zf.namelist())
                audio = _read_npz_array_slice(zf, "audio", start_idx, end_idx)
                if "audio_lengths.npy" in names:
                    lengths = _read_npz_array_slice(zf, "audio_lengths", start_idx, end_idx).astype(np.int32, copy=False)
                else:
                    lengths = np.full((self.clip_frames,), audio.shape[1], dtype=np.int32)
                if "audio_sample_rate.npy" in names:
                    with zf.open("audio_sample_rate.npy", "r") as stream:
                        sample_rate = int(np.asarray(np_format.read_array(stream, allow_pickle=False)).item())
                else:
                    sample_rate = self.audio_sample_rate
                if "video_fps.npy" in names:
                    with zf.open("video_fps.npy", "r") as stream:
                        video_fps = float(np.asarray(np_format.read_array(stream, allow_pickle=False)).item())
                else:
                    video_fps = None

            sample["audio"] = torch.from_numpy(np.asarray(audio).copy())
            sample["audio_lengths"] = torch.from_numpy(np.asarray(lengths, dtype=np.int32).copy())
            sample["audio_sample_rate"] = int(sample_rate)
            if video_fps is not None:
                sample["video_fps"] = float(video_fps)

        if self.include_ram:
            if self.ram_by_file is not None:
                ram = self.ram_by_file[file_idx][ram_start:ram_end]
            else:
                if zf is None:
                    zf = self._get_zip(file_idx)
                ram = _read_npz_array_slice(zf, "ram", start_idx, end_idx)
            sample["ram"] = torch.from_numpy(np.asarray(ram).copy())

        if self.include_sprite_masks:
            if self.frame_height is not None and self.frame_width is not None:
                target_shape = (self.frame_height, self.frame_width)
            elif "frames" in sample:
                target_shape = tuple(int(dim) for dim in sample["frames"].shape[-2:])
            else:
                raise RuntimeError("include_sprite_masks requires frame shape metadata")

            raw_mask_slice = self._read_sprite_mask_slice(file_idx, start_idx, end_idx)
            if raw_mask_slice is None:
                sprite_mask = np.zeros((self.clip_frames, *target_shape), dtype=bool)
            else:
                sprite_mask = self._align_sprite_masks(raw_mask_slice, target_shape)
            sample["sprite_mask"] = torch.from_numpy(np.asarray(sprite_mask, dtype=np.bool_).copy())

        return sample