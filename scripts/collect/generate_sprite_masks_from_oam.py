#!/usr/bin/env python3
"""Generate .sprite_mask.npy sidecars from raw RAM OAM shadow bytes.

This backfills coarse rectangle sprite masks for recordings that predate the
pixel-accurate sprite mask exporter. Raw recordings are treated as immutable
input; generated masks are written to the normalized dataset directory with the
same ``<recording>.sprite_mask.npy`` sidecar convention as native sprite masks.

Usage:
    python scripts/collect/generate_sprite_masks_from_oam.py
    python scripts/collect/generate_sprite_masks_from_oam.py --overwrite
    python scripts/collect/generate_sprite_masks_from_oam.py data/raw/sample.ram.npy
    python scripts/collect/generate_sprite_masks_from_oam.py --output-dir data/normalized_alt
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numba import njit, prange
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

from src.data.oam_sprite_mask import (  # noqa: E402
    NES_SCREEN_HEIGHT,
    NES_SCREEN_WIDTH,
    OAM_NUM_BYTES,
    OAM_START_ADDRESS,
    SPRITE_WIDTH,
    normalize_oam_frame,
)
from src.data.raw_alignment import resolve_recording_base  # noqa: E402

RAW_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_OUT_DIR = PROJECT_ROOT / "data" / "normalized"
DEFAULT_CHUNK_FRAMES = 512
CONSOLE = Console()


@dataclass(frozen=True)
class SpriteMaskGenerationResult:
    base: Path
    output_path: Path
    frame_count: int
    written: bool
    skipped: bool = False
    reason: str | None = None
    elapsed_seconds: float = 0.0


@njit(cache=True, nogil=True, parallel=True)
def rasterize_oam_rectangles_batch(
    oam_frames: np.ndarray,
    output: np.ndarray,
    sprite_height: int,
    dilation: int,
    y_offset: int,
    skip_zero_y: bool,
) -> None:
    """Rasterize a chunk of OAM frames into a boolean NES-resolution mask."""
    frame_count = oam_frames.shape[0]
    screen_height = output.shape[1]
    screen_width = output.shape[2]

    for frame_index in prange(frame_count):
        for sprite_index in range(64):
            entry_offset = sprite_index * 4
            sprite_y_raw = int(oam_frames[frame_index, entry_offset])
            sprite_x = int(oam_frames[frame_index, entry_offset + 3])
            visible_y = sprite_y_raw + y_offset

            if (
                (skip_zero_y and sprite_y_raw == 0)
                or sprite_y_raw >= 0xEF
                or visible_y >= screen_height
                or sprite_x >= screen_width
            ):
                continue

            row_start = visible_y - dilation
            if row_start < 0:
                row_start = 0
            row_end = visible_y + sprite_height + dilation
            if row_end > screen_height:
                row_end = screen_height

            column_start = sprite_x - dilation
            if column_start < 0:
                column_start = 0
            column_end = sprite_x + SPRITE_WIDTH + dilation
            if column_end > screen_width:
                column_end = screen_width

            if row_end <= row_start or column_end <= column_start:
                continue

            for row in range(row_start, row_end):
                for column in range(column_start, column_end):
                    output[frame_index, row, column] = True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "recordings",
        nargs="*",
        type=Path,
        help="Optional recording bases or sidecar paths. Default: scan --data-dir for *.ram.npy.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=RAW_DIR,
        help="Raw recording directory to scan when no recordings are supplied.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Directory where generated .sprite_mask.npy sidecars are written.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing .sprite_mask.npy sidecars.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what would be generated without writing files.",
    )
    parser.add_argument(
        "--chunk-frames",
        type=int,
        default=DEFAULT_CHUNK_FRAMES,
        help="Number of frames to rasterize per chunk.",
    )
    parser.add_argument(
        "--sprite-height",
        type=int,
        choices=(8, 16),
        default=16,
        help="NES sprite rectangle height to use when PPU control state is unavailable.",
    )
    parser.add_argument(
        "--dilate",
        type=int,
        default=0,
        help="Square dilation radius in native NES pixels.",
    )
    parser.add_argument(
        "--y-offset",
        type=int,
        default=0,
        help="Offset added to raw OAM Y before rasterization. Default matches existing OAM-mask tooling.",
    )
    parser.add_argument(
        "--include-y-zero",
        action="store_true",
        help="Include OAM entries with raw Y=0 instead of treating them as empty padding.",
    )
    parser.add_argument(
        "--no-align-raw-ram",
        action="store_true",
        help="Do not shift raw RAM/OAM rows one frame later before generating video-facing masks.",
    )
    return parser.parse_args()


def build_progress() -> Progress:
    return Progress(
        SpinnerColumn(style="cyan"),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(bar_width=None),
        MofNCompleteColumn(),
        TextColumn("[cyan]{task.fields[rate]:>7.1f} frames/s"),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=CONSOLE,
        refresh_per_second=8,
    )


def scan_recording_bases(data_dir: Path) -> list[Path]:
    data_dir = data_dir.expanduser().resolve()
    return [resolve_recording_base(path) for path in sorted(data_dir.glob("*.ram.npy"))]


def resolve_input_bases(paths: list[Path], data_dir: Path) -> list[Path]:
    if not paths:
        return scan_recording_bases(data_dir)
    return [resolve_recording_base(path.expanduser().resolve()) for path in paths]


def sprite_mask_output_path(base: Path, output_dir: Path) -> Path:
    """Return the generated sprite-mask sidecar path for one raw recording base."""
    return output_dir.expanduser().resolve() / f"{base.name}.sprite_mask.npy"


def load_frame_count(base: Path, source: np.ndarray) -> int:
    frame_count = int(source.shape[0])
    frames_path = Path(str(base) + ".frames.npy")
    if not frames_path.is_file():
        return frame_count

    frames = np.load(frames_path, mmap_mode="r")
    try:
        expected = int(frames.shape[0])
    finally:
        del frames
    if expected != frame_count:
        raise ValueError(
            f"Mismatched frame counts for {base.name}: frames={expected}, ram={frame_count}"
        )
    return frame_count


def source_contains_dense_ram(source: np.ndarray, oam_start: int = OAM_START_ADDRESS) -> bool:
    return source.ndim == 2 and int(source.shape[1]) >= oam_start + OAM_NUM_BYTES


def source_contains_oam_rows(source: np.ndarray) -> bool:
    if source.ndim == 2 and int(source.shape[1]) == OAM_NUM_BYTES:
        return True
    return source.ndim == 3 and tuple(int(v) for v in source.shape[1:]) == (64, 4)


def validate_source_shape(path: Path, source: np.ndarray) -> None:
    if source.ndim == 0:
        raise ValueError(f"Expected a per-frame RAM/OAM array in {path}, got scalar data")
    if source_contains_dense_ram(source) or source_contains_oam_rows(source):
        return
    raise ValueError(
        f"Expected dense RAM with at least 0x300 columns or OAM rows shaped (N, 256)/(N, 64, 4) in {path}; "
        f"got shape {tuple(int(v) for v in source.shape)}"
    )


def read_oam_chunk(
    source: np.ndarray,
    start: int,
    end: int,
    *,
    align_raw_ram: bool,
    oam_start: int = OAM_START_ADDRESS,
) -> np.ndarray:
    if start < 0 or end < start or end > int(source.shape[0]):
        raise IndexError(f"Invalid chunk range [{start}, {end}) for source length {source.shape[0]}")

    indices = np.arange(start, end, dtype=np.int64)
    if align_raw_ram and len(indices) > 0:
        indices = np.maximum(indices - 1, 0)

    if source_contains_dense_ram(source, oam_start):
        chunk = source[indices, oam_start:oam_start + OAM_NUM_BYTES]
    elif source.ndim == 2:
        chunk = source[indices, :]
    else:
        chunk = source[indices].reshape(len(indices), OAM_NUM_BYTES)
    return np.ascontiguousarray(chunk, dtype=np.uint8)


def write_sprite_mask_sidecar(
    base: Path,
    *,
    output_dir: Path = DEFAULT_OUT_DIR,
    overwrite: bool = False,
    dry_run: bool = False,
    chunk_frames: int = DEFAULT_CHUNK_FRAMES,
    sprite_height: int = 16,
    dilation: int = 0,
    y_offset: int = 0,
    skip_zero_y: bool = True,
    align_raw_ram: bool = True,
) -> SpriteMaskGenerationResult:
    if chunk_frames <= 0:
        raise ValueError(f"chunk_frames must be positive, got {chunk_frames}")
    if dilation < 0:
        raise ValueError(f"dilate must be non-negative, got {dilation}")

    base = resolve_recording_base(base)
    source_path = Path(str(base) + ".ram.npy")
    output_path = sprite_mask_output_path(base, output_dir)
    started_at = time.perf_counter()

    if not source_path.is_file():
        raise FileNotFoundError(f"RAM/OAM source sidecar not found: {source_path}")
    if output_path.exists() and not overwrite:
        return SpriteMaskGenerationResult(
            base=base,
            output_path=output_path,
            frame_count=0,
            written=False,
            skipped=True,
            reason="exists",
        )

    source = np.load(source_path, mmap_mode="r")
    temp_path = output_path.with_name(output_path.name + ".tmp")
    try:
        validate_source_shape(source_path, source)
        frame_count = load_frame_count(base, source)
        if dry_run:
            return SpriteMaskGenerationResult(
                base=base,
                output_path=output_path,
                frame_count=frame_count,
                written=False,
                elapsed_seconds=time.perf_counter() - started_at,
            )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path.unlink(missing_ok=True)
        output = np.lib.format.open_memmap(
            temp_path,
            mode="w+",
            dtype=np.bool_,
            shape=(frame_count, NES_SCREEN_HEIGHT, NES_SCREEN_WIDTH),
        )
        try:
            with build_progress() as progress:
                task = progress.add_task(
                    f"{base.name}",
                    total=frame_count,
                    rate=0.0,
                )
                processed = 0
                chunk_started_at = time.perf_counter()
                for start in range(0, frame_count, chunk_frames):
                    end = min(start + chunk_frames, frame_count)
                    output[start:end] = False
                    oam_chunk = read_oam_chunk(
                        source,
                        start,
                        end,
                        align_raw_ram=align_raw_ram,
                    )
                    if oam_chunk.size:
                        normalize_oam_frame(oam_chunk[0])
                    rasterize_oam_rectangles_batch(
                        oam_chunk,
                        output[start:end],
                        sprite_height,
                        dilation,
                        y_offset,
                        skip_zero_y,
                    )
                    processed += end - start
                    elapsed = max(time.perf_counter() - chunk_started_at, 1e-6)
                    progress.update(
                        task,
                        completed=processed,
                        rate=processed / elapsed,
                    )
            output.flush()
        finally:
            del output

        temp_path.replace(output_path)
        return SpriteMaskGenerationResult(
            base=base,
            output_path=output_path,
            frame_count=frame_count,
            written=True,
            elapsed_seconds=time.perf_counter() - started_at,
        )
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise
    finally:
        del source


def main() -> None:
    args = parse_args()
    bases = resolve_input_bases(args.recordings, args.data_dir)
    if not bases:
        print(f"No raw RAM sidecars found in {args.data_dir}", file=sys.stderr)
        sys.exit(1)

    CONSOLE.print(f"Found {len(bases)} recording(s).")
    CONSOLE.print(f"Writing generated masks to {args.output_dir.expanduser().resolve()}")
    if not args.no_align_raw_ram:
        CONSOLE.print("Raw alignment: shifting RAM/OAM rows one frame later for video-facing mask sidecars.")

    results: list[SpriteMaskGenerationResult] = []
    for base in bases:
        result = write_sprite_mask_sidecar(
            base,
            output_dir=args.output_dir,
            overwrite=args.overwrite,
            dry_run=args.dry_run,
            chunk_frames=args.chunk_frames,
            sprite_height=args.sprite_height,
            dilation=args.dilate,
            y_offset=args.y_offset,
            skip_zero_y=not args.include_y_zero,
            align_raw_ram=not args.no_align_raw_ram,
        )
        results.append(result)
        if result.skipped:
            CONSOLE.print(f"[yellow]Skipped[/yellow] {base.name}: {result.reason}")
        elif args.dry_run:
            CONSOLE.print(f"Would write {result.output_path} ({result.frame_count:,} frames)")
        else:
            CONSOLE.print(
                f"[green]Wrote[/green] {result.output_path} "
                f"({result.frame_count:,} frames in {result.elapsed_seconds:.1f}s)"
            )

    written = sum(1 for result in results if result.written)
    skipped = sum(1 for result in results if result.skipped)
    planned = sum(1 for result in results if not result.written and not result.skipped)
    CONSOLE.print(f"Done. written={written} skipped={skipped} dry_run={planned}")


if __name__ == "__main__":
    main()