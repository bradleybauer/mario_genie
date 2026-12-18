#!/usr/bin/env python3
"""Convert raw Mesen2 recordings into compact training data.

Reads data/raw/ and produces a normalized dataset directory:
  - Per-recording .npz files with palette-indexed frames, reduced actions,
        reduced RAM columns, frame-aligned audio, and audio metadata.
  - Shared JSON mapping files (palette.json, palette_distribution.json,
      actions.json, ram_addresses.json).

Usage:
    python scripts/collect/normalize_raw_dataset.py [--include-oam]
    python scripts/collect/normalize_raw_dataset.py --output-dir data/normalized_alt
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any
from numba import njit, prange

import numpy as np
from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.smb1_memory_map import SMB1_RAM_LABELS  # noqa: E402
from src.data.raw_alignment import shift_array_to_next_frame  # noqa: E402

RAW_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_OUT_DIR = PROJECT_ROOT / "data" / "normalized"
PALETTE_FILE = RAW_DIR / "smb1_palette.pal"

# Suffixes associated with each recording base path
RAW_SUFFIXES = [
    ".frames.npy",
    ".input.npy",
    ".ram.npy",
    ".avi",
    ".mss",
    ".wram.npy",
    ".sprite_mask.npy",
]

CROP_H = 224
CROP_W = 224
NES_W = 256
NES_H = 240
CROP_Y0 = (NES_H - CROP_H) // 2
CROP_X0 = (NES_W - CROP_W) // 2

# Audio normalization parameters (derived from dataset-wide spectrum analysis)
AUDIO_SAMPLE_RATE = 24000  # Retains 98.5% of dataset spectral energy
AUDIO_DTYPE = np.int16
RGB_LUT_SIZE = 1 << 24
RGB_LUT_SENTINEL = 255
PALETTE_COUNT_BLOCK_PIXELS = 1_000_000
BYTE_VALUE_COUNT = 256

CONSOLE = Console()

_PASS1_PALETTE: np.ndarray | None = None
_PASS1_LUT: np.ndarray | None = None
_PASS1_TMPDIR: Path | None = None

_PASS2_PAL_REMAP: np.ndarray | None = None
_PASS2_ACT_REMAP: np.ndarray | None = None
_PASS2_KEPT_COLS: np.ndarray | None = None
_PASS2_OUT_DIR: Path | None = None


class SkipRecordingError(ValueError):
    """Raised when one raw recording should be skipped but the run can continue."""


@njit(cache=True, nogil=True, parallel=True)
def map_rgb_to_palette_indices_numba(
    flat_rgb: np.ndarray,
    lut: np.ndarray,
    out: np.ndarray,
) -> int:
    unmatched_count = 0
    for i in prange(flat_rgb.shape[0]):
        key = (
            (int(flat_rgb[i, 0]) << 16)
            | (int(flat_rgb[i, 1]) << 8)
            | int(flat_rgb[i, 2])
        )
        value = lut[key]
        out[i] = value
        if value == RGB_LUT_SENTINEL:
            unmatched_count += 1
    return unmatched_count


@njit(cache=True, nogil=True)
def compute_uint8_ram_stats_numba(
    ram_values: np.ndarray,
    seen_values: np.ndarray,
    ram_min: np.ndarray,
    ram_max: np.ndarray,
) -> None:
    n_rows, n_cols = ram_values.shape
    for col in range(n_cols):
        ram_min[col] = 255
        ram_max[col] = 0

    for row in range(n_rows):
        for col in range(n_cols):
            value = ram_values[row, col]
            seen_values[col, value] = True
            if value < ram_min[col]:
                ram_min[col] = value
            if value > ram_max[col]:
                ram_max[col] = value


@njit(cache=True, nogil=True, parallel=True)
def count_uint8_values_by_block_numba(
    values: np.ndarray,
    block_counts: np.ndarray,
    block_size: int,
) -> None:
    n_values = block_counts.shape[1]
    for block in prange(block_counts.shape[0]):
        start = block * block_size
        end = min(start + block_size, values.size)
        for i in range(start, end):
            value = values[i]
            if value < n_values:
                block_counts[block, value] += 1


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for dataset normalization."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--raw-dir",
        dest="raw_dirs",
        type=Path,
        action="append",
        default=None,
        help="Raw Mesen recording directory (repeat to combine multiple splits; default: data/raw).",
    )
    parser.add_argument(
        "--palette-file",
        type=Path,
        default=None,
        help="Optional .pal file path (defaults to smb1_palette.pal inside --raw-dir or data/raw).",
    )
    parser.add_argument(
        "--include-oam",
        action="store_true",
        help="Keep CPU RAM OAM shadow addresses $0200-$02FF in normalized RAM output.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Directory where normalized .npz files and mapping JSONs are written.",
    )
    parser.add_argument(
        "--extend-from",
        type=Path,
        default=None,
        help=(
            "Optional existing normalized dataset dir (e.g. data/normalized). "
            "Hardlinks existing .npz/.sprite_mask.npy files and streams only --raw-dir "
            "recordings in a single low-memory pass using the existing palette/action/RAM mappings."
        ),
    )
    return parser.parse_args()


def build_progress() -> Progress:
    """Build a Rich progress bar matching existing repo scripts."""
    return Progress(
        SpinnerColumn(style="cyan"),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(bar_width=None),
        MofNCompleteColumn(),
        TextColumn("[cyan]{task.fields[rate]:>6.1f} rec/s"),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=CONSOLE,
        refresh_per_second=8,
    )


def load_palette(path: Path) -> np.ndarray:
    """Load .pal file as (N, 3) uint8 RGB array."""
    return np.fromfile(str(path), dtype=np.uint8).reshape(-1, 3)


def rgb_key(r: int, g: int, b: int) -> int:
    """Pack one RGB triplet into a 24-bit integer key."""
    return (int(r) << 16) | (int(g) << 8) | int(b)


def build_rgb_lut(palette: np.ndarray) -> np.ndarray:
    """Build a packed 24-bit RGB → palette_index lookup table.

    For duplicate RGB entries, the first palette index wins.
    Unmapped RGB values get 255 (sentinel).
    """
    lut = np.full(RGB_LUT_SIZE, RGB_LUT_SENTINEL, dtype=np.uint8)
    for i, (r, g, b) in enumerate(palette):
        key = rgb_key(r, g, b)
        if lut[key] == RGB_LUT_SENTINEL:
            lut[key] = i
    return lut


def decode_avi_and_audio(
    avi_path: Path,
    expected_frames: int,
    sample_rate: int = AUDIO_SAMPLE_RATE,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Decode cropped video, audio, and fps from AVI.

    Returns (cropped_rgb_frames, audio_samples, fps).
    """
    # Quick metadata read for fps
    fps = probe_fps(avi_path)

    video_cmd = [
        "ffmpeg", "-threads", "32", "-i", str(avi_path),
        "-vf", f"crop={CROP_W}:{CROP_H}:{CROP_X0}:{CROP_Y0}",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-v", "error", "-",
    ]
    audio_cmd = [
        "ffmpeg", "-threads", "4", "-i", str(avi_path),
        "-vn", "-ac", "1",
        "-ar", str(sample_rate),
        "-f", "s16le", "-acodec", "pcm_s16le",
        "-v", "error", "-",
    ]
    video_result = subprocess.run(video_cmd, capture_output=True)
    if video_result.returncode != 0:
        raise RuntimeError(
            f"ffmpeg video error on {avi_path.name}: {video_result.stderr.decode()}"
        )

    audio_result = subprocess.run(audio_cmd, capture_output=True)
    if audio_result.returncode != 0:
        raise RuntimeError(
            f"ffmpeg audio error on {avi_path.name}: {audio_result.stderr.decode()}"
        )

    # Parse video
    raw = np.frombuffer(video_result.stdout, dtype=np.uint8)
    frame_bytes = CROP_H * CROP_W * 3
    actual_frames = len(raw) // frame_bytes
    if actual_frames <= 0:
        raise SkipRecordingError(
            f"AVI has no decodable frames but expected {expected_frames} in {avi_path.name}"
        )
    if actual_frames < expected_frames:
        raise SkipRecordingError(
            f"AVI has {actual_frames} frame(s), sidecars have {expected_frames} in {avi_path.name}"
        )
    if actual_frames > expected_frames:
        CONSOLE.print(f"    Note: AVI has {actual_frames} frames, trimming video to {expected_frames}")
    raw = raw[: expected_frames * frame_bytes]
    rgb = raw.reshape(expected_frames, CROP_H, CROP_W, 3)

    # Parse audio
    audio = np.frombuffer(audio_result.stdout, dtype=AUDIO_DTYPE)

    return rgb, audio, fps


def rgb_to_palette_indices(
    frames_rgb: np.ndarray,
    lut: np.ndarray,
    palette: np.ndarray,
) -> np.ndarray:
    """Map (N, H, W, 3) RGB → (N, H, W) palette indices.

    Uses the precomputed exact-match LUT. Any pixel that doesn't match
    exactly (shouldn't happen with lossless video) falls back to
    nearest-neighbor and updates the LUT for future lookups.
    """
    if frames_rgb.ndim != 4 or frames_rgb.shape[-1] != 3:
        raise ValueError(f"Expected RGB frames with shape (N, H, W, 3), got {frames_rgb.shape}")

    flat_rgb = np.ascontiguousarray(frames_rgb).reshape(-1, 3)
    flat_indices = np.empty(flat_rgb.shape[0], dtype=np.uint8)

    unmatched_count = int(map_rgb_to_palette_indices_numba(flat_rgb, lut, flat_indices))

    if unmatched_count:
        unmatched_positions = np.flatnonzero(flat_indices == RGB_LUT_SENTINEL)
        um_pixels = flat_rgb[unmatched_positions]
        unique_um = np.unique(um_pixels, axis=0)
        print(f"    Warning: {len(unique_um)} unmatched color(s), using nearest neighbor")
        pal16 = palette.astype(np.int16)
        for color in unique_um:
            dists = np.sum((pal16 - color.astype(np.int16)) ** 2, axis=1)
            lut[rgb_key(color[0], color[1], color[2])] = np.argmin(dists)
        replacement_indices = np.empty(unmatched_positions.shape[0], dtype=np.uint8)
        fill_palette_indices_numpy(um_pixels, lut, replacement_indices)
        flat_indices[unmatched_positions] = replacement_indices

    return flat_indices.reshape(frames_rgb.shape[:-1])


def fill_palette_indices_numpy(
    flat_rgb: np.ndarray,
    lut: np.ndarray,
    out: np.ndarray,
) -> None:
    """Fill palette indices for one flat RGB chunk using packed RGB keys."""
    keys = (
        (flat_rgb[:, 0].astype(np.uint32) << 16)
        | (flat_rgb[:, 1].astype(np.uint32) << 8)
        | flat_rgb[:, 2].astype(np.uint32)
    )
    out[:] = lut[keys]


def compute_palette_counts(palette_indices: np.ndarray, num_colors: int) -> np.ndarray:
    """Count uint8 palette indices using race-free per-block counters."""
    if palette_indices.dtype != np.uint8:
        return np.bincount(palette_indices.ravel(), minlength=num_colors)[:num_colors]

    flat_indices = np.ravel(palette_indices)
    n_blocks = max(1, (flat_indices.size + PALETTE_COUNT_BLOCK_PIXELS - 1) // PALETTE_COUNT_BLOCK_PIXELS)
    block_counts = np.zeros((n_blocks, num_colors), dtype=np.int64)
    count_uint8_values_by_block_numba(flat_indices, block_counts, PALETTE_COUNT_BLOCK_PIXELS)
    return block_counts.sum(axis=0)


def unique_byte_values(values: np.ndarray) -> np.ndarray:
    """Return sorted unique byte values from an integer array."""
    if values.size == 0:
        return np.array([], dtype=np.uint8)
    if np.issubdtype(values.dtype, np.integer):
        min_value = int(values.min())
        max_value = int(values.max())
        if 0 <= min_value and max_value < BYTE_VALUE_COUNT:
            counts = np.bincount(values.ravel(), minlength=BYTE_VALUE_COUNT)
            return np.flatnonzero(counts).astype(np.uint8, copy=False)
    return np.unique(values)


def compute_ram_column_stats(ram_values: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[list[int]]]:
    """Compute per-column min, max, and sorted unique RAM byte values."""
    if ram_values.ndim != 2:
        raise ValueError(f"Expected RAM array with shape (N, C), got {ram_values.shape}")

    if ram_values.dtype == np.uint8:
        n_cols = ram_values.shape[1]
        seen_values = np.zeros((n_cols, BYTE_VALUE_COUNT), dtype=np.bool_)
        ram_min = np.empty(n_cols, dtype=np.uint8)
        ram_max = np.empty(n_cols, dtype=np.uint8)
        compute_uint8_ram_stats_numba(ram_values, seen_values, ram_min, ram_max)
        unique_per_col = [np.flatnonzero(seen_values[col]).tolist() for col in range(n_cols)]
        return ram_min, ram_max, unique_per_col

    ram_min = ram_values.min(axis=0)
    ram_max = ram_values.max(axis=0)
    if (
        np.issubdtype(ram_values.dtype, np.integer)
        and int(ram_min.min()) >= 0
        and int(ram_max.max()) < BYTE_VALUE_COUNT
    ):
        ram_byte_values = np.ascontiguousarray(ram_values, dtype=np.uint8)
        n_cols = ram_byte_values.shape[1]
        seen_values = np.zeros((n_cols, BYTE_VALUE_COUNT), dtype=np.bool_)
        byte_ram_min = np.empty(n_cols, dtype=np.uint8)
        byte_ram_max = np.empty(n_cols, dtype=np.uint8)
        compute_uint8_ram_stats_numba(ram_byte_values, seen_values, byte_ram_min, byte_ram_max)
        unique_per_col = [np.flatnonzero(seen_values[col]).tolist() for col in range(ram_values.shape[1])]
    else:
        unique_per_col = [np.unique(ram_values[:, col]).tolist() for col in range(ram_values.shape[1])]
    return ram_min, ram_max, unique_per_col


def frame_aligned_audio(
    audio: np.ndarray,
    n_frames: int,
    fps: float,
    sample_rate: int = AUDIO_SAMPLE_RATE,
) -> tuple[np.ndarray, np.ndarray]:
    """Slice mono audio into (N, samples_per_frame) aligned to video frames.

    Uses cumulative rounding so drift never exceeds one sample over the
    full recording, even though fps is not an exact divisor of sample_rate.
    Each frame's chunk is truncated or zero-padded to a fixed window width
    (the ceiling of samples_per_frame) so the output array is rectangular.
    Returns both the padded audio chunks and the valid sample count for each
    frame before zero padding.
    """
    samples_per_frame = sample_rate / fps
    window_size = int(np.ceil(samples_per_frame))
    boundaries = np.round(np.arange(n_frames + 1) * samples_per_frame).astype(np.int64)

    out = np.zeros((n_frames, window_size), dtype=audio.dtype)
    lengths = np.zeros((n_frames,), dtype=np.uint16)
    for i in range(n_frames):
        start = int(boundaries[i])
        end = min(int(boundaries[i + 1]), len(audio))
        length = min(end - start, window_size)
        if length > 0:
            out[i, :length] = audio[start : start + length]
            lengths[i] = length
    return out, lengths


def probe_fps(avi_path: Path) -> float:
    """Read the video frame rate from an AVI file via ffprobe."""
    result = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=r_frame_rate",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(avi_path),
        ],
        capture_output=True, text=True,
    )
    if result.returncode != 0 or not result.stdout.strip():
        raise RuntimeError(f"ffprobe failed on {avi_path.name}")
    num, den = result.stdout.strip().split("/")
    return int(num) / int(den)


def scan_raw_recordings(raw_dirs: list[Path] | None = None) -> list[Path]:
    """Find recording base paths across ``raw_dirs`` (keyed by .ram.npy presence)."""
    dirs = raw_dirs if raw_dirs else [RAW_DIR]
    bases: list[Path] = []
    for d in dirs:
        for f in sorted(d.glob("*.ram.npy")):
            bases.append(Path(str(f).removesuffix(".ram.npy")))
    return bases


def validate_recording_lengths(base: Path, frame_numbers: np.ndarray, actions: np.ndarray, ram: np.ndarray) -> None:
    """Ensure all per-frame arrays agree on the number of frames."""
    expected = len(frame_numbers)
    actual = {
        "frames": expected,
        "actions": len(actions),
        "ram": len(ram),
    }
    if len(set(actual.values())) != 1:
        details = ", ".join(f"{name}={count}" for name, count in actual.items())
        raise ValueError(f"Mismatched frame counts for {base.name}: {details}")


def corrected_per_frame_array(base: Path, values: np.ndarray) -> np.ndarray:
    """Return per-frame raw data aligned to the presented video frame."""
    return shift_array_to_next_frame(values, first_row="duplicate")


def corrected_stat_source(base: Path, values: np.ndarray) -> np.ndarray:
    """Return values contributing to stats after normalization-time alignment.

    Corrected Mesen recordings become [old[0], old[:-1]], which has the same
    set of values as old[:-1] for non-empty arrays. Using this view avoids
    copying large RAM arrays during pass 1.
    """
    if len(values) <= 1:
        return values
    return values[:-1]


def corrected_selected_ram(base: Path, ram: np.ndarray, kept_cols: np.ndarray) -> np.ndarray:
    """Select RAM columns and align them to the presented video frame."""
    selected = ram[:, kept_cols]
    return shift_array_to_next_frame(selected, first_row="duplicate")


def update_corrected_column_hash(hasher: Any, values: np.ndarray) -> None:
    """Update a hasher with one corrected per-frame column."""
    if len(values) > 0:
        hasher.update(np.ascontiguousarray(values[:1]).tobytes())
    if len(values) > 1:
        hasher.update(np.ascontiguousarray(values[:-1]).tobytes())


class RecordingStageTimer:
    """Track and print per-recording stage timings."""

    def __init__(self, base: Path) -> None:
        self.base = base
        self.current_stage: str | None = None
        self.stage_started_at: float | None = None
        self.recording_started_at = time.perf_counter()

    def start(self, stage: str) -> None:
        self.current_stage = stage
        self.stage_started_at = time.perf_counter()
        CONSOLE.print(f"[{self.base.name}] {stage}")

    def advance(self, stage: str) -> None:
        self._print_stage_duration()
        self.current_stage = stage
        self.stage_started_at = time.perf_counter()
        CONSOLE.print(f"[{self.base.name}] {stage}")

    def finish(self, final_stage: str) -> None:
        self._print_stage_duration()
        total_elapsed = time.perf_counter() - self.recording_started_at
        CONSOLE.print(f"[{self.base.name}] {final_stage} (total {total_elapsed:.2f}s)")

    def skip(self, reason: str) -> None:
        self._print_stage_duration()
        total_elapsed = time.perf_counter() - self.recording_started_at
        CONSOLE.print(f"[{self.base.name}] pass 1: skipped after {total_elapsed:.2f}s: {reason}")

    def _print_stage_duration(self) -> None:
        if self.current_stage is None or self.stage_started_at is None:
            return
        elapsed = time.perf_counter() - self.stage_started_at
        CONSOLE.print(f"[{self.base.name}] {self.current_stage} done in {elapsed:.2f}s")


def init_pass1_worker(palette: np.ndarray, tmpdir_str: str) -> None:
    """Initialize per-process state for the decode/statistics pass."""
    global _PASS1_PALETTE, _PASS1_LUT, _PASS1_TMPDIR
    _PASS1_PALETTE = palette
    _PASS1_LUT = build_rgb_lut(palette)
    _PASS1_TMPDIR = Path(tmpdir_str)


def skipped_recording_result(index: int, base: Path, reason: str) -> dict[str, Any]:
    """Build a pass-1 result for a recording that should be excluded."""
    return {
        "index": index,
        "name": base.name,
        "base_str": str(base),
        "skipped": True,
        "skip_reason": reason,
    }


def process_recording_pass1(task: tuple[int, str]) -> dict[str, Any]:
    """Decode one recording, cache intermediate arrays, and return summary stats."""
    if _PASS1_PALETTE is None or _PASS1_LUT is None or _PASS1_TMPDIR is None:
        raise RuntimeError("Pass 1 worker state was not initialized")

    index, base_str = task
    base = Path(base_str)
    stage_timer = RecordingStageTimer(base)
    stage_timer.start("pass 1: loading frame/action/RAM sidecars")
    frame_numbers = np.load(str(base) + ".frames.npy")
    actions = np.load(str(base) + ".input.npy")
    ram = np.load(str(base) + ".ram.npy")
    try:
        validate_recording_lengths(base, frame_numbers, actions, ram)
    except ValueError as exc:
        reason = str(exc)
        stage_timer.skip(reason)
        return skipped_recording_result(index, base, reason)

    frame_count = len(frame_numbers)
    avi = Path(str(base) + ".avi")
    stage_timer.advance(f"pass 1: decoding cropped AVI/audio ({frame_count:,} frames)")
    try:
        rgb, raw_audio, fps = decode_avi_and_audio(avi, frame_count)
    except SkipRecordingError as exc:
        reason = str(exc)
        stage_timer.skip(reason)
        return skipped_recording_result(index, base, reason)
    stat_actions = corrected_stat_source(base, actions)
    stat_ram = corrected_stat_source(base, ram)
    stage_timer.advance("pass 1: mapping RGB frames to palette indices")
    pal_idx = rgb_to_palette_indices(rgb, _PASS1_LUT, _PASS1_PALETTE)
    del rgb

    stage_timer.advance("pass 1: computing palette statistics")
    palette_counts = compute_palette_counts(pal_idx, len(_PASS1_PALETTE))
    stage_timer.advance("pass 1: computing action statistics")
    used_actions = unique_byte_values(stat_actions)
    stage_timer.advance("pass 1: computing RAM statistics")
    ram_min, ram_max, ram_unique_per_col = compute_ram_column_stats(stat_ram)
    stage_timer.advance("pass 1: aligning audio to video frames")
    audio_out, audio_lengths = frame_aligned_audio(raw_audio, frame_count, fps)
    del raw_audio

    stage_timer.advance("pass 1: writing temporary palette/audio caches")
    pal_path = _PASS1_TMPDIR / f"{index}_pal.npy"
    audio_path = _PASS1_TMPDIR / f"{index}_audio.npy"
    audio_len_path = _PASS1_TMPDIR / f"{index}_audio_len.npy"
    np.save(str(pal_path), pal_idx)
    np.save(str(audio_path), audio_out)
    np.save(str(audio_len_path), audio_lengths)

    stage_timer.advance("pass 1: finalizing result metadata")
    used_palette = np.flatnonzero(palette_counts)
    result = {
        "index": index,
        "name": base.name,
        "base_str": base_str,
        "skipped": False,
        "frame_count": frame_count,
        "fps": float(fps),
        "palette_counts": palette_counts,
        "used_palette": used_palette,
        "used_actions": used_actions,
        "ram_min": ram_min,
        "ram_max": ram_max,
        "ram_unique_per_col": ram_unique_per_col,
        "pal_idx_path": str(pal_path),
        "audio_path": str(audio_path),
        "audio_lengths_path": str(audio_len_path),
    }
    stage_timer.finish("pass 1: done")
    return result


def init_pass2_worker(
    pal_remap: np.ndarray,
    act_remap: np.ndarray,
    kept_cols: np.ndarray,
    out_dir_str: str,
) -> None:
    """Initialize per-process state for the remap/save pass."""
    global _PASS2_PAL_REMAP, _PASS2_ACT_REMAP, _PASS2_KEPT_COLS, _PASS2_OUT_DIR
    _PASS2_PAL_REMAP = pal_remap
    _PASS2_ACT_REMAP = act_remap
    _PASS2_KEPT_COLS = kept_cols
    _PASS2_OUT_DIR = Path(out_dir_str)


def normalized_index_from_pass2_results(pass2_results: list[dict[str, Any]]) -> dict[str, Any]:
    """Build dataset_index.json content from pass-2 output metadata."""
    from src.data.dataset_index import INDEX_VERSION

    files: list[dict[str, Any]] = []
    for result in sorted(pass2_results, key=lambda item: item["filename"]):
        frames_shape = result["frames_shape"]
        audio_shape = result["audio_shape"]
        ram_shape = result["ram_shape"]
        files.append(
            {
                "filename": result["filename"],
                "arrays": [
                    "frames",
                    "actions",
                    "ram",
                    "audio",
                    "audio_lengths",
                    "audio_sample_rate",
                    "video_fps",
                ],
                "frame_count": int(frames_shape[0]),
                "frame_shape": [int(dim) for dim in frames_shape[1:]],
                "audio_width": int(audio_shape[1]),
                "audio_sample_rate": int(AUDIO_SAMPLE_RATE),
                "video_fps": float(result["video_fps"]),
                "ram_columns": int(ram_shape[1]),
            }
        )
    return {"version": INDEX_VERSION, "files": files}


def process_recording_pass2(task: tuple[int, str, dict[str, Any]]) -> dict[str, Any]:
    """Load cached arrays, remap them, and write a normalized .npz file."""
    if _PASS2_PAL_REMAP is None or _PASS2_ACT_REMAP is None or _PASS2_KEPT_COLS is None or _PASS2_OUT_DIR is None:
        raise RuntimeError("Pass 2 worker state was not initialized")

    index, base_str, cache_entry = task
    base = Path(base_str)
    stage_timer = RecordingStageTimer(base)
    stage_timer.start("pass 2: loading raw sidecars and cached arrays")
    actions = np.load(str(base) + ".input.npy")
    ram = np.load(str(base) + ".ram.npy")

    pal_path = Path(cache_entry["pal_idx_path"])
    audio_path = Path(cache_entry["audio_path"])
    audio_lengths_path = Path(cache_entry["audio_lengths_path"])

    pal_idx = np.load(str(pal_path))
    audio_out = np.load(str(audio_path))
    audio_lengths = np.load(str(audio_lengths_path))

    stage_timer.advance("pass 2: remapping frames/actions/RAM")
    frames_out = _PASS2_PAL_REMAP[pal_idx].astype(np.uint8, copy=False)
    actions_out = _PASS2_ACT_REMAP[corrected_per_frame_array(base, actions)]
    ram_out = corrected_selected_ram(base, ram, _PASS2_KEPT_COLS)

    out_path = _PASS2_OUT_DIR / (base.name + ".npz")
    stage_timer.advance("pass 2: writing compressed normalized file")
    np.savez_compressed(
        str(out_path),
        frames=frames_out,
        actions=actions_out,
        ram=ram_out,
        audio=audio_out,
        audio_lengths=audio_lengths,
        audio_sample_rate=np.int32(AUDIO_SAMPLE_RATE),
        video_fps=np.float32(cache_entry["fps"]),
    )

    pal_path.unlink(missing_ok=True)
    audio_path.unlink(missing_ok=True)
    audio_lengths_path.unlink(missing_ok=True)
    stage_timer.advance("pass 2: finalizing result metadata")
    result = {
        "index": index,
        "name": base.name,
        "filename": out_path.name,
        "frames_shape": tuple(int(v) for v in frames_out.shape),
        "actions_shape": tuple(int(v) for v in actions_out.shape),
        "ram_shape": tuple(int(v) for v in ram_out.shape),
        "audio_shape": tuple(int(v) for v in audio_out.shape),
        "video_fps": float(cache_entry["fps"]),
    }
    stage_timer.finish("pass 2: done")
    return result


def run_tasks(
    tasks: list[Any],
    *,
    description: str,
    fn,
    initializer=None,
    initargs: tuple[Any, ...] = (),
) -> list[dict[str, Any]]:
    """Run tasks sequentially with a Rich progress bar."""
    if not tasks:
        return []

    results: list[dict[str, Any]] = []
    start_time = time.time()
    completed = 0

    with build_progress() as progress:
        task_id = progress.add_task(description, total=len(tasks), rate=0.0)

        if initializer is not None:
            initializer(*initargs)
        for task in tasks:
            task_started_at = time.perf_counter()
            result = fn(task)
            task_returned_at = time.perf_counter()
            results.append(result)
            completed += 1
            elapsed = max(time.time() - start_time, 1e-9)
            progress.update(task_id, advance=1, rate=completed / elapsed)
            bookkeeping_elapsed = time.perf_counter() - task_returned_at
            task_elapsed = task_returned_at - task_started_at
            CONSOLE.print(
                f"{description}: recorded result for {result['name']} "
                f"({completed}/{len(tasks)}) in {task_elapsed:.2f}s; "
                f"runner bookkeeping {bookkeeping_elapsed:.3f}s"
            )

    return results


def deduplicate_vary_together(
    bases: list[Path], kept_cols: np.ndarray
) -> np.ndarray:
    """Collapse kept RAM addresses that share identical per-frame traces.

    Streams each recording's .ram.npy and updates one hasher per kept column so
    memory stays bounded. For every vary-together group, the lowest-indexed
    address is retained as the representative and the others are dropped from
    ``kept_cols``. Returns the reduced kept_cols array.
    """
    if kept_cols.size < 2:
        return kept_cols

    n_cols = int(kept_cols.size)
    hashers = [hashlib.blake2b(digest_size=16) for _ in range(n_cols)]
    for base in bases:
        ram = np.load(str(base) + ".ram.npy", mmap_mode="r")
        kept = np.ascontiguousarray(ram[:, kept_cols])
        for i in range(n_cols):
            update_corrected_column_hash(hashers[i], kept[:, i])

    buckets: dict[bytes, list[int]] = {}
    for i, h in enumerate(hashers):
        buckets.setdefault(h.digest(), []).append(i)

    groups = [group for group in buckets.values() if len(group) >= 2]
    groups.sort(key=lambda g: (-len(g), g[0]))

    grouped_cols = sum(len(g) for g in groups)
    dropped_cols = sum(len(g) - 1 for g in groups)
    CONSOLE.print(
        f"RAM:     {len(groups)} vary-together group(s) covering {grouped_cols} / {n_cols} kept addresses; "
        f"dropping {dropped_cols} redundant address(es)"
    )

    if not groups:
        return kept_cols

    shown = groups
    for gi, group in enumerate(shown, start=1):
        addrs = [int(kept_cols[i]) for i in group]
        addr_strs = []
        for a in addrs:
            label = SMB1_RAM_LABELS.get(a, ("", ""))[0]
            addr_strs.append(f"${a:04X}" + (f"({label})" if label else ""))
        kept_addr = int(kept_cols[group[0]])
        CONSOLE.print(
            f"  group {gi} (size={len(group)}, keep ${kept_addr:04X}): {', '.join(addr_strs)}"
        )
    if len(groups) > len(shown):
        CONSOLE.print(f"  ... {len(groups) - len(shown)} more group(s) hidden")

    drop_local = {i for group in groups for i in group[1:]}
    keep_local = np.array(
        [i for i in range(n_cols) if i not in drop_local], dtype=kept_cols.dtype
    )
    return kept_cols[keep_local]


def filter_empty_recordings(bases: list[Path]) -> list[Path]:
    """Delete empty recordings in place and return the remaining base paths."""
    valid_bases: list[Path] = []
    deleted_count = 0
    for base in bases:
        frame_numbers = np.load(str(base) + ".frames.npy")
        if len(frame_numbers) == 0:
            deleted_count += 1
            for suffix in RAW_SUFFIXES:
                path = Path(str(base) + suffix)
                if path.exists():
                    path.unlink()
            states_dir = Path(str(base) + "_states")
            if states_dir.is_dir():
                shutil.rmtree(states_dir)
            continue
        valid_bases.append(base)

    if deleted_count:
        CONSOLE.print(f"Removed {deleted_count} empty recording(s).")
    return valid_bases


def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def run_extend_mode(
    *,
    base_norm_dir: Path,
    raw_dirs: list[Path],
    palette: np.ndarray,
    out_dir: Path,
) -> None:
    """Extend an existing normalized dataset in one low-memory streaming pass (no temp cache)."""
    from src.data.dataset_index import INDEX_VERSION, load_index, write_index

    base_pal_info = json.loads((base_norm_dir / "palette.json").read_text())
    base_pal_dist = json.loads((base_norm_dir / "palette_distribution.json").read_text())
    base_act_info = json.loads((base_norm_dir / "actions.json").read_text())
    base_ram_info = json.loads((base_norm_dir / "ram_addresses.json").read_text())

    used_pal_sorted = [int(v) for v in base_pal_info["reduced_to_original_index"]]
    pal_remap = np.full(len(palette), 255, dtype=np.uint8)
    for new_i, old_i in enumerate(used_pal_sorted):
        pal_remap[old_i] = new_i

    used_act_sorted = [int(v) for v in base_act_info["reduced_to_original_value"]]
    act_remap = np.full(256, 255, dtype=np.uint8)
    for new_i, old_i in enumerate(used_act_sorted):
        act_remap[old_i] = new_i

    kept_cols = np.asarray([int(a) for a in base_ram_info["kept_addresses"]], dtype=np.int64)
    ram_val_sets: list[set[int]] = [
        set(int(v) for v in vals) for vals in base_ram_info["values_per_address"]
    ]
    reduced_pal_counts = np.asarray(base_pal_dist["counts"], dtype=np.int64)

    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Hardlink existing normalized .npz and .sprite_mask.npy files (zero extra disk, zero re-decode)
    existing_index = load_index(base_norm_dir)
    index_entries: dict[str, dict[str, Any]] = {}
    if existing_index and isinstance(existing_index.get("files"), list):
        for entry in existing_index["files"]:
            index_entries[str(entry["filename"])] = dict(entry)

    linked_npz = 0
    linked_sm = 0
    for src_npz in sorted(base_norm_dir.glob("*.npz")):
        _link_or_copy(src_npz, out_dir / src_npz.name)
        linked_npz += 1
        src_sm = base_norm_dir / f"{src_npz.stem}.sprite_mask.npy"
        if src_sm.is_file():
            _link_or_copy(src_sm, out_dir / src_sm.name)
            linked_sm += 1
    CONSOLE.print(
        f"[extend] Hardlinked {linked_npz} existing .npz and {linked_sm} .sprite_mask.npy from {base_norm_dir}"
    )

    # 2) Stream-normalize only new raw recordings (1 file in memory at a time, zero temp disk)
    bases = scan_raw_recordings(raw_dirs)
    bases = filter_empty_recordings(bases)
    if not bases:
        raise SystemExit(f"No valid new recordings found in {raw_dirs}")

    rgb_lut = build_rgb_lut(palette)
    new_written = 0
    new_skipped = 0
    new_frames = 0
    t0 = time.perf_counter()

    with build_progress() as progress:
        task_id = progress.add_task("Streaming normalize (extend)", total=len(bases), rate=0.0)
        for idx, base in enumerate(bases, start=1):
            out_npz = out_dir / (base.name + ".npz")
            frame_numbers = np.load(str(base) + ".frames.npy")
            actions = np.load(str(base) + ".input.npy")
            ram = np.load(str(base) + ".ram.npy")
            try:
                validate_recording_lengths(base, frame_numbers, actions, ram)
            except ValueError as exc:
                CONSOLE.print(f"[yellow]Skipping {base.name}: {exc}[/yellow]")
                new_skipped += 1
                progress.update(task_id, advance=1, rate=idx / max(time.perf_counter() - t0, 1e-6))
                continue

            frame_count = len(frame_numbers)
            avi = Path(str(base) + ".avi")
            try:
                rgb, raw_audio, fps = decode_avi_and_audio(avi, frame_count)
            except SkipRecordingError as exc:
                CONSOLE.print(f"[yellow]Skipping {base.name}: {exc}[/yellow]")
                new_skipped += 1
                progress.update(task_id, advance=1, rate=idx / max(time.perf_counter() - t0, 1e-6))
                continue

            pal_idx = rgb_to_palette_indices(rgb, rgb_lut, palette)
            del rgb
            frames_out = pal_remap[pal_idx]
            if np.any(frames_out == 255):
                bad_cols = sorted(set(int(v) for v in np.unique(pal_idx[frames_out == 255]).tolist()))
                raise RuntimeError(
                    f"{base.name} contains palette index(es) {bad_cols} not in {base_norm_dir / 'palette.json'}"
                )
            frames_out = frames_out.astype(np.uint8, copy=False)
            del pal_idx

            actions_corr = corrected_per_frame_array(base, actions)
            actions_out = act_remap[actions_corr]
            if np.any(actions_out == 255):
                bad_acts = sorted(set(int(v) for v in np.unique(actions_corr[actions_out == 255]).tolist()))
                raise RuntimeError(
                    f"{base.name} contains action byte(s) {bad_acts} not in {base_norm_dir / 'actions.json'}"
                )
            ram_out = corrected_selected_ram(base, ram, kept_cols)

            # Update combined palette counts & RAM value vocabularies
            reduced_pal_counts += np.bincount(frames_out.ravel(), minlength=len(used_pal_sorted))
            for c_i in range(len(kept_cols)):
                ram_val_sets[c_i].update(int(v) for v in np.unique(ram_out[:, c_i]).tolist())

            audio_out, audio_lengths = frame_aligned_audio(raw_audio, frame_count, fps)
            del raw_audio

            np.savez_compressed(
                str(out_npz),
                frames=frames_out,
                actions=actions_out,
                ram=ram_out,
                audio=audio_out,
                audio_lengths=audio_lengths,
                audio_sample_rate=np.int32(AUDIO_SAMPLE_RATE),
                video_fps=np.float32(fps),
            )
            raw_sm = Path(str(base) + ".sprite_mask.npy")
            if raw_sm.is_file():
                _link_or_copy(raw_sm, out_dir / (base.name + ".sprite_mask.npy"))

            index_entries[out_npz.name] = {
                "filename": out_npz.name,
                "arrays": [
                    "frames",
                    "actions",
                    "ram",
                    "audio",
                    "audio_lengths",
                    "audio_sample_rate",
                    "video_fps",
                ],
                "frame_count": int(frames_out.shape[0]),
                "frame_shape": [int(dim) for dim in frames_out.shape[1:]],
                "audio_width": int(audio_out.shape[1]),
                "audio_sample_rate": int(AUDIO_SAMPLE_RATE),
                "video_fps": float(fps),
                "ram_columns": int(ram_out.shape[1]),
            }
            new_written += 1
            new_frames += int(frames_out.shape[0])
            progress.update(task_id, advance=1, rate=idx / max(time.perf_counter() - t0, 1e-6))

    # 3) Write merged metadata JSONs & dataset_index.json
    total_pal_pixels = int(reduced_pal_counts.sum())
    pal_probs = (
        reduced_pal_counts.astype(np.float64) / total_pal_pixels
        if total_pal_pixels > 0
        else np.zeros_like(reduced_pal_counts, dtype=np.float64)
    )
    merged_pal_dist = {
        "num_colors": len(used_pal_sorted),
        "total_pixels": total_pal_pixels,
        "counts": [int(v) for v in reduced_pal_counts.tolist()],
        "probabilities": [float(v) for v in pal_probs.tolist()],
    }
    merged_ram_info = {
        "num_addresses": int(len(kept_cols)),
        "kept_addresses": kept_cols.tolist(),
        "values_per_address": [sorted(s) for s in ram_val_sets],
    }

    for name, obj in [
        ("palette.json", base_pal_info),
        ("palette_distribution.json", merged_pal_dist),
        ("actions.json", base_act_info),
        ("ram_addresses.json", merged_ram_info),
    ]:
        with (out_dir / name).open("w") as handle:
            json.dump(obj, handle, indent=2)

    ds_index = {
        "version": INDEX_VERSION,
        "files": [index_entries[k] for k in sorted(index_entries.keys())],
    }
    idx_path = write_index(out_dir, ds_index)
    total_combined_frames = sum(int(e["frame_count"]) for e in ds_index["files"])
    CONSOLE.print(
        f"[extend] Done in {time.perf_counter() - t0:.1f}s: "
        f"{linked_npz} existing + {new_written} new (skipped {new_skipped}) = "
        f"{len(ds_index['files'])} files, {total_combined_frames:,} frames total -> {out_dir} (index: {idx_path})"
    )


def main():
    args = parse_args()
    out_dir = args.output_dir.expanduser().resolve()
    raw_dirs = [p.expanduser().resolve() for p in (args.raw_dirs or [RAW_DIR])]
    pal_file = args.palette_file.expanduser().resolve() if args.palette_file else None
    if pal_file is None:
        for d in raw_dirs:
            cand = d / "smb1_palette.pal"
            if cand.is_file():
                pal_file = cand
                break
        if pal_file is None:
            pal_file = PALETTE_FILE
    palette = load_palette(pal_file)

    if args.extend_from is not None:
        run_extend_mode(
            base_norm_dir=args.extend_from.expanduser().resolve(),
            raw_dirs=raw_dirs,
            palette=palette,
            out_dir=out_dir,
        )
        return

    bases = scan_raw_recordings(raw_dirs)

    if not bases:
        print("No recordings found in", ", ".join(str(d) for d in raw_dirs), file=sys.stderr)
        sys.exit(1)

    CONSOLE.print(f"Found {len(bases)} recording(s) across {len(raw_dirs)} dir(s): {', '.join(str(d) for d in raw_dirs)}")
    bases = filter_empty_recordings(bases)

    if not bases:
        print("No valid recordings remaining.", file=sys.stderr)
        sys.exit(1)

    CONSOLE.print("Using sequential processing")
    CONSOLE.print("Raw alignment: correcting Mesen end-of-frame input/RAM shift during normalization")

    # ── Pass 1: decode each AVI once, collect stats, cache to temp ──
    tmpdir = Path(tempfile.mkdtemp(prefix="normalize_"))
    CONSOLE.print("Pass 1: decoding, cropping, palette indexing, and audio alignment ...")

    used_pal: set[int] = set()
    palette_counts_full = np.zeros(len(palette), dtype=np.int64)
    used_act: set[int] = set()
    ram_min: np.ndarray | None = None
    ram_max: np.ndarray | None = None
    ram_unique_sets: list[set[int]] | None = None
    cache_meta: list[dict[str, Any]] = [dict() for _ in bases]

    try:
        pass1_results = run_tasks(
            [(i, str(base)) for i, base in enumerate(bases)],
            description="Pass 1: decoding recordings",
            fn=process_recording_pass1,
            initializer=init_pass1_worker,
            initargs=(palette, str(tmpdir)),
        )

        skipped_results = [result for result in pass1_results if result.get("skipped")]
        if skipped_results:
            CONSOLE.print(f"Skipped {len(skipped_results)} recording(s):")
            for result in skipped_results:
                CONSOLE.print(f"  {result['name']}: {result['skip_reason']}")

        valid_pass1_results = [result for result in pass1_results if not result.get("skipped")]
        valid_bases = [bases[result["index"]] for result in valid_pass1_results]

        for result in valid_pass1_results:
            palette_counts_full += np.asarray(result["palette_counts"], dtype=np.int64)
            used_pal.update(int(v) for v in np.asarray(result["used_palette"]).tolist())
            used_act.update(int(v) for v in np.asarray(result["used_actions"]).tolist())
            file_ram_min = np.asarray(result["ram_min"])
            file_ram_max = np.asarray(result["ram_max"])
            file_unique = result["ram_unique_per_col"]
            if ram_min is None:
                ram_min = file_ram_min
                ram_max = file_ram_max
                ram_unique_sets = [set(vals) for vals in file_unique]
            else:
                ram_min = np.minimum(ram_min, file_ram_min)
                ram_max = np.maximum(ram_max, file_ram_max)
                for col, vals in enumerate(file_unique):
                    ram_unique_sets[col].update(vals)
            cache_meta[result["index"]] = {
                "pal_idx_path": result["pal_idx_path"],
                "audio_path": result["audio_path"],
                "audio_lengths_path": result["audio_lengths_path"],
                "fps": result["fps"],
            }

        if ram_min is None or ram_max is None or ram_unique_sets is None:
            raise RuntimeError("No recording statistics were collected")

        # Build remapping tables
        used_pal_sorted = sorted(used_pal)
        pal_remap = np.zeros(len(palette), dtype=np.uint8)
        for new, old in enumerate(used_pal_sorted):
            pal_remap[old] = new

        reduced_palette_counts = palette_counts_full[used_pal_sorted]
        total_palette_pixels = int(reduced_palette_counts.sum())
        if total_palette_pixels > 0:
            reduced_palette_probs = reduced_palette_counts.astype(np.float64) / total_palette_pixels
        else:
            reduced_palette_probs = np.zeros_like(reduced_palette_counts, dtype=np.float64)

        used_act_sorted = sorted(used_act)
        act_remap = np.zeros(256, dtype=np.uint8)
        for new, old in enumerate(used_act_sorted):
            act_remap[old] = new

        constant_mask = ram_min == ram_max
        excluded_mask = np.zeros(ram_min.shape[0], dtype=bool)
        excluded_mask[0x100:0x200] = True
        excluded_label = "Stack excluded; OAM included"
        if not args.include_oam:
            excluded_mask[0x200:0x300] = True
            excluded_label = "Stack+OAM excluded"
        kept_cols = np.where(~constant_mask & ~excluded_mask)[0]

        CONSOLE.print(f"Palette: {len(used_pal_sorted)} / {len(palette)} colors used")
        CONSOLE.print(f"Actions: {len(used_act_sorted)} unique values")
        CONSOLE.print(
            f"RAM:     {len(kept_cols)} / {ram_min.shape[0]} non-constant addresses ({excluded_label})"
        )
        kept_cols = deduplicate_vary_together(valid_bases, kept_cols)
        CONSOLE.print(f"RAM:     {len(kept_cols)} address(es) kept after vary-together dedup")

        # ── Write JSON mapping files ─────────────────────────────────────
        out_dir.mkdir(parents=True, exist_ok=True)

        palette_info = {
            "num_colors": len(used_pal_sorted),
            "reduced_to_original_index": used_pal_sorted,
            "colors_rgb": [palette[i].tolist() for i in used_pal_sorted],
        }
        palette_distribution_info = {
            "num_colors": len(used_pal_sorted),
            "total_pixels": total_palette_pixels,
            "counts": [int(v) for v in reduced_palette_counts.tolist()],
            "probabilities": [float(v) for v in reduced_palette_probs.tolist()],
        }
        action_info = {
            "num_actions": len(used_act_sorted),
            "reduced_to_original_value": used_act_sorted,
        }
        values_per_address = [sorted(ram_unique_sets[c]) for c in kept_cols]
        ram_info = {
            "num_addresses": int(len(kept_cols)),
            "kept_addresses": kept_cols.tolist(),
            "values_per_address": values_per_address,
        }

        for name, obj in [
            ("palette.json", palette_info),
            ("palette_distribution.json", palette_distribution_info),
            ("actions.json", action_info),
            ("ram_addresses.json", ram_info),
        ]:
            path = out_dir / name
            with path.open("w") as handle:
                json.dump(obj, handle, indent=2)
            CONSOLE.print(f"Wrote {path}")

        # ── Pass 2: load cached data, remap, and save (no ffmpeg) ────────
        CONSOLE.print("Pass 2: remapping arrays and writing compressed .npz files ...")
        pass2_results = run_tasks(
            [(result["index"], result["base_str"], cache_meta[result["index"]]) for result in valid_pass1_results],
            description="Pass 2: saving normalized files",
            fn=process_recording_pass2,
            initializer=init_pass2_worker,
            initargs=(pal_remap, act_remap, kept_cols, str(out_dir)),
        )

        total_frames = sum(int(result["frames_shape"][0]) for result in pass2_results)
        CONSOLE.print(f"Done. Wrote {len(pass2_results)} normalized file(s), {total_frames:,} frames total.")
        CONSOLE.print(f"Output in {out_dir}")

        # ── Write dataset index for fast loading ─────────────────────────
        from src.data.dataset_index import write_index

        index_start = time.perf_counter()
        ds_index = normalized_index_from_pass2_results(pass2_results)
        idx_path = write_index(out_dir, ds_index)
        CONSOLE.print(f"Wrote {idx_path} in {time.perf_counter() - index_start:.2f}s")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    main()
