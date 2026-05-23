"""Utilities for repairing legacy raw recording frame alignment."""
from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np

FirstRowMode = Literal["duplicate", "zero"]

KNOWN_RECORDING_SUFFIXES = (
    ".sprite_mask.npy",
    ".frames.npy",
    ".input.npy",
    ".ram.npy",
    ".wram.npy",
    ".meta.json",
    ".mss",
    ".avi",
)


@dataclass(frozen=True)
class ShiftedArrayInfo:
    path: Path
    shape: tuple[int, ...]
    dtype: str
    first_row_mode: FirstRowMode


@dataclass(frozen=True)
class RecordingAlignmentResult:
    base: Path
    applied: bool
    skipped: bool = False
    reason: str | None = None
    arrays: list[ShiftedArrayInfo] = field(default_factory=list)


def resolve_recording_base(path: Path) -> Path:
    """Return a raw recording base path from any known recording sidecar."""
    path = Path(path)
    name = path.name
    for suffix in KNOWN_RECORDING_SUFFIXES:
        if name.endswith(suffix):
            return path.with_name(name[: -len(suffix)])
    return path


def scan_raw_recording_bases(data_dir: Path) -> list[Path]:
    """Find raw recording bases in a directory, keyed by .ram.npy sidecars."""
    data_dir = Path(data_dir)
    return [Path(str(path).removesuffix(".ram.npy")) for path in sorted(data_dir.glob("*.ram.npy"))]


def shift_array_to_next_frame(values: np.ndarray, *, first_row: FirstRowMode) -> np.ndarray:
    """Return an in-memory copy where row i moves to i+1 along axis 0."""
    if first_row not in ("duplicate", "zero"):
        raise ValueError(f"Unsupported first_row mode: {first_row}")
    if values.ndim == 0:
        raise ValueError("Expected at least 1D array")

    shifted = np.empty_like(values)
    frame_count = int(values.shape[0])
    if frame_count > 0:
        if first_row == "zero":
            shifted[0] = 0
        else:
            shifted[0] = values[0]
    if frame_count > 1:
        shifted[1:] = values[:-1]
    return shifted


def shift_first_axis_to_next_frame(source_path: Path, output_path: Path, *, first_row: FirstRowMode) -> None:
    """Write a shifted copy where row i moves to i+1 along axis 0.

    The first row cannot be recovered from legacy recordings. It is either
    duplicated from the old first row or zero-filled, depending on *first_row*.
    """
    if first_row not in ("duplicate", "zero"):
        raise ValueError(f"Unsupported first_row mode: {first_row}")

    source = np.load(source_path, mmap_mode="r")
    if source.ndim == 0:
        raise ValueError(f"Expected at least 1D array in {source_path}")

    output = np.lib.format.open_memmap(
        output_path,
        mode="w+",
        dtype=source.dtype,
        shape=source.shape,
    )
    try:
        frame_count = int(source.shape[0])
        if frame_count > 0:
            if first_row == "zero":
                output[0] = 0
            else:
                output[0] = source[0]
        if frame_count > 1:
            output[1:] = source[:-1]
        output.flush()
    finally:
        del output
        del source

def _validate_lengths(base: Path, frame_count: int, paths: list[Path]) -> list[ShiftedArrayInfo]:
    infos: list[ShiftedArrayInfo] = []
    for path in paths:
        array = np.load(path, mmap_mode="r")
        try:
            if array.ndim == 0:
                raise ValueError(f"Expected at least 1D array in {path}")
            if int(array.shape[0]) != frame_count:
                raise ValueError(
                    f"Mismatched frame count for {path.name}: frames={frame_count}, {path.name}={array.shape[0]}"
                )
            infos.append(ShiftedArrayInfo(path=path, shape=tuple(int(v) for v in array.shape), dtype=str(array.dtype), first_row_mode="duplicate"))
        finally:
            del array
    return infos


def fix_recording_alignment(
    base: Path,
    *,
    apply: bool = False,
    include_wram: bool = True,
    first_input_row: FirstRowMode = "duplicate",
    first_ram_row: FirstRowMode = "duplicate",
    backup_dir: Path | None = None,
) -> RecordingAlignmentResult:
    """Fix one legacy raw recording by shifting input/RAM rows one frame later."""
    base = resolve_recording_base(Path(base))

    frames_path = Path(str(base) + ".frames.npy")
    input_path = Path(str(base) + ".input.npy")
    ram_path = Path(str(base) + ".ram.npy")
    required = [frames_path, input_path, ram_path]
    missing = [path for path in required if not path.exists()]
    if missing:
        missing_names = ", ".join(path.name for path in missing)
        raise FileNotFoundError(f"Missing required sidecar(s) for {base.name}: {missing_names}")

    sidecars = [input_path, ram_path]
    wram_path = Path(str(base) + ".wram.npy")
    if include_wram and wram_path.exists():
        sidecars.append(wram_path)

    frames = np.load(frames_path, mmap_mode="r")
    try:
        frame_count = int(frames.shape[0])
    finally:
        del frames

    modes: dict[Path, FirstRowMode] = {input_path: first_input_row, ram_path: first_ram_row, wram_path: first_ram_row}
    infos = _validate_lengths(base, frame_count, sidecars)
    infos = [
        ShiftedArrayInfo(path=info.path, shape=info.shape, dtype=info.dtype, first_row_mode=modes[info.path])
        for info in infos
    ]

    if not apply:
        return RecordingAlignmentResult(base=base, applied=False, arrays=infos)

    temp_paths: list[Path] = []
    try:
        for info in infos:
            temp_path = info.path.with_name(info.path.name + ".alignment_tmp.npy")
            temp_path.unlink(missing_ok=True)
            shift_first_axis_to_next_frame(info.path, temp_path, first_row=info.first_row_mode)
            temp_paths.append(temp_path)

        if backup_dir is not None:
            backup_dir = Path(backup_dir)
            backup_dir.mkdir(parents=True, exist_ok=True)
            for info in infos:
                shutil.copy2(info.path, backup_dir / info.path.name)

        for info, temp_path in zip(infos, temp_paths, strict=True):
            temp_path.replace(info.path)
    except Exception:
        for temp_path in temp_paths:
            temp_path.unlink(missing_ok=True)
        raise

    return RecordingAlignmentResult(base=base, applied=True, arrays=infos)
