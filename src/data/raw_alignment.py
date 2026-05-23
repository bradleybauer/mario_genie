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