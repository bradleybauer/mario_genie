#!/usr/bin/env python3
"""Fast full-corpus UMAP visualization for precomputed VideoVAE latents.

This script is built for very large latent directories. It does not load the
full latent matrix into RAM and it does not ask Matplotlib to draw millions of
interactive artists. Instead it:

1. streams latent timesteps from .npz files;
2. fits an IncrementalPCA reducer and writes compact features to disk;
3. fits UMAP on a landmark subset, then transforms every latent timestep;
4. opens a native pygame viewer that rasterizes the current viewport from coords;
5. decodes hover previews from a temporal-difference preview encoding.

Usage:
    python scripts/eval/visualize_latent_umap.py --latent-dir data/latents
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import numpy as np
from numpy.lib.format import open_memmap

PROJECT_ROOT = Path(__file__).resolve().parents[2]
project_root_str = str(PROJECT_ROOT)
if project_root_str not in sys.path:
    sys.path.insert(0, project_root_str)

from src.path_utils import resolve_workspace_path, serialize_project_path
from src.data.video_frames import resize_palette_frames


@dataclass(frozen=True)
class DatasetIndex:
    latent_files: list[Path]
    counts: np.ndarray
    active_counts: np.ndarray
    latent_shape: tuple[int, int, int]

    @property
    def total_points(self) -> int:
        return int(self.active_counts.sum())

    @property
    def feature_dim(self) -> int:
        channels, height, width = self.latent_shape
        return int(channels * height * width)


@dataclass(frozen=True)
class LatentStats:
    mean: np.ndarray
    std: np.ndarray
    path: Path


@dataclass(frozen=True)
class ArtifactPaths:
    output_dir: Path
    reduced_features: Path
    coords: Path
    coords_manifest: Path
    density_png: Path
    density_counts: Path
    point_index: Path
    manifest: Path
    pca_model: Path


@dataclass(frozen=True)
class PreviewEncodingPaths:
    keyframes: Path
    offsets: Path
    deltas: Path
    manifest: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stream VideoVAE latents into a UMAP density viewer without loading the full corpus into RAM."
    )
    parser.add_argument("--latent-dir", type=Path, default=Path("data/latents"))
    parser.add_argument(
        "--normalized-dir",
        type=Path,
        default=None,
        help="Directory containing normalized .npz files for hover previews. Defaults to latent_config.json source_data_dir.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for generated artifacts and viewer files. Defaults to results/latent_umap/<latent-dir-name>.",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "cuml", "cpu"),
        default="auto",
        help="UMAP backend. auto uses RAPIDS cuML when available, otherwise umap-learn.",
    )
    parser.add_argument("--fit-points", type=int, default=100_000, help="Landmark points used to fit UMAP.")
    parser.add_argument("--pca-dims", type=int, default=128, help="Streaming PCA dimensions before UMAP.")
    parser.add_argument("--batch-size", type=int, default=8192, help="Latent timesteps per streaming batch.")
    parser.add_argument(
        "--transform-batch-size",
        type=int,
        default=65_536,
        help="Reduced feature rows per UMAP transform batch.",
    )
    parser.add_argument("--n-neighbors", type=int, default=15)
    parser.add_argument("--min-dist", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--standardize",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Standardize latent components with latent_stats.json before PCA.",
    )
    parser.add_argument(
        "--max-points",
        type=int,
        default=0,
        help="Use only the first N latent timesteps for quick test runs. 0 means the full corpus.",
    )
    parser.add_argument(
        "--density-size",
        type=int,
        default=12288,
        help="Width and height of optional --write-density count/index artifacts.",
    )
    parser.add_argument("--window-width", type=int, default=2560, help="Width of the viewer window.")
    parser.add_argument("--window-height", type=int, default=1440, help="Height of the viewer window.")
    parser.add_argument("--preview-size", type=int, default=336)
    parser.add_argument(
        "--floating-preview",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Show the hover preview as a floating image near the mouse instead of inside the side panel.",
    )
    parser.add_argument("--hover-radius", type=int, default=36, help="Screen-pixel radius used to snap the mouse to a nearby latent point.")
    parser.add_argument(
        "--plot-scale",
        type=float,
        default=1.0,
        help="Screen-space plot raster scale. 1.0 renders at native viewport resolution; lower values are softer and faster.",
    )
    parser.add_argument("--preview-block-size", type=int, default=20)
    parser.add_argument("--preview-frame-size", type=int, default=224)
    parser.add_argument("--rebuild-preview-encoding", action="store_true")
    parser.add_argument("--cmap", default="magma", help="Matplotlib colormap used for dynamic density rendering.")
    parser.add_argument(
        "--density-gamma",
        type=float,
        default=0.34,
        help="Gamma applied to non-empty density bins after log scaling; lower values brighten sparse regions.",
    )
    parser.add_argument(
        "--density-floor",
        type=float,
        default=0.28,
        help="Minimum normalized color value for non-empty density bins.",
    )
    parser.add_argument("--force", action="store_true", help="Rebuild PCA, UMAP, and optional density artifacts.")
    parser.add_argument("--write-density", action="store_true", help="Also write high-resolution density count/index artifacts.")
    parser.add_argument(
        "--reuse-coords",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Reuse coords.npy when present and only rebuild the density viewer.",
    )
    parser.add_argument(
        "--reuse-density",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Reuse density_counts.npy and point_index.npy when they match the current dataset and density size.",
    )
    parser.add_argument("--open", action="store_true", default=True, help="Open the native pygame viewer after building artifacts.")
    args = parser.parse_args()

    if args.fit_points <= 1:
        parser.error("--fit-points must be greater than 1")
    if args.pca_dims <= 1:
        parser.error("--pca-dims must be greater than 1")
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    if args.transform_batch_size <= 0:
        parser.error("--transform-batch-size must be positive")
    if args.n_neighbors <= 1:
        parser.error("--n-neighbors must be greater than 1")
    if args.min_dist < 0:
        parser.error("--min-dist must be non-negative")
    if args.max_points < 0:
        parser.error("--max-points must be non-negative")
    if args.density_size < 512:
        parser.error("--density-size must be at least 512")
    if args.window_width < 640 or args.window_height < 480:
        parser.error("--window-width/--window-height are too small")
    if args.preview_size < 64:
        parser.error("--preview-size must be at least 64")
    if args.hover_radius < 1:
        parser.error("--hover-radius must be at least 1")
    if not (0.1 <= args.plot_scale <= 1.0):
        parser.error("--plot-scale must be in [0.1, 1.0]")
    if args.preview_block_size <= 0:
        parser.error("--preview-block-size must be positive")
    if args.preview_frame_size <= 0:
        parser.error("--preview-frame-size must be positive")
    if args.density_gamma <= 0:
        parser.error("--density-gamma must be positive")
    if not (0.0 <= args.density_floor < 1.0):
        parser.error("--density-floor must be in [0, 1)")
    return args


def log(message: str) -> None:
    print(message, flush=True)


def format_count(value: int) -> str:
    return f"{int(value):,}"


def format_seconds(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, rem = divmod(seconds, 60)
    if minutes < 60:
        return f"{int(minutes)}m {rem:.0f}s"
    hours, minutes = divmod(minutes, 60)
    return f"{int(hours)}h {int(minutes)}m"


def format_bytes(byte_count: int) -> str:
    units = ("B", "KB", "MB", "GB", "TB")
    value = float(byte_count)
    for unit in units:
        if value < 1024.0 or unit == units[-1]:
            return f"{int(value)} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024.0
    return f"{value:.1f} TB"


def load_json(path: Path) -> dict[str, Any]:
    with path.open() as handle:
        return json.load(handle)


def resolve_optional_path(value: str | Path | None, *, config_dir: Path | None = None) -> Path | None:
    if value is None:
        return None
    return resolve_workspace_path(str(value), project_root=PROJECT_ROOT, config_dir=config_dir)


def resolve_output_dir(latent_dir: Path, requested: Path | None) -> Path:
    if requested is not None:
        return resolve_workspace_path(str(requested), project_root=PROJECT_ROOT) or requested.resolve()
    name = latent_dir.name or "latents"
    return (PROJECT_ROOT / "results" / "latent_umap" / name).resolve()


def artifact_paths(output_dir: Path) -> ArtifactPaths:
    return ArtifactPaths(
        output_dir=output_dir,
        reduced_features=output_dir / "features_pca.npy",
        coords=output_dir / "coords.npy",
        coords_manifest=output_dir / "coords_manifest.json",
        density_png=output_dir / "density.png",
        density_counts=output_dir / "density_counts.npy",
        point_index=output_dir / "point_index.npy",
        manifest=output_dir / "manifest.json",
        pca_model=output_dir / "pca_model.npz",
    )


def preview_encoding_paths(output_dir: Path) -> PreviewEncodingPaths:
    return PreviewEncodingPaths(
        keyframes=output_dir / "preview_keyframes.npy",
        offsets=output_dir / "preview_offsets.npy",
        deltas=output_dir / "preview_deltas.bin",
        manifest=output_dir / "preview_encoding_manifest.json",
    )


def latent_npz_files(latent_dir: Path) -> list[Path]:
    files = sorted(path for path in latent_dir.glob("*.npz") if path.is_file())
    if not files:
        raise FileNotFoundError(f"No latent .npz files found in {latent_dir}")
    return files


def clamp_counts(counts: np.ndarray, max_points: int) -> np.ndarray:
    if max_points <= 0 or int(counts.sum()) <= max_points:
        return counts.copy()

    active = np.zeros_like(counts)
    remaining = int(max_points)
    for index, count in enumerate(counts):
        if remaining <= 0:
            break
        take = min(int(count), remaining)
        active[index] = take
        remaining -= take
    return active


def index_latents(latent_dir: Path, max_points: int) -> DatasetIndex:
    latent_files = latent_npz_files(latent_dir)
    counts: list[int] = []
    latent_shape: tuple[int, int, int] | None = None

    for path in latent_files:
        with np.load(path, mmap_mode="r") as data:
            if "latents" not in data.files:
                raise ValueError(f"{path.name} is missing the 'latents' array")
            latents = data["latents"]
            if latents.ndim != 4:
                raise ValueError(f"{path.name} has invalid latents shape {tuple(latents.shape)}")
            current_shape = (int(latents.shape[0]), int(latents.shape[2]), int(latents.shape[3]))
            if latent_shape is None:
                latent_shape = current_shape
            elif current_shape != latent_shape:
                raise ValueError(f"{path.name} has latent shape {current_shape}; expected {latent_shape}")
            counts.append(int(latents.shape[1]))

    if latent_shape is None:
        raise RuntimeError("Could not determine latent shape")

    count_array = np.asarray(counts, dtype=np.int64)
    active_counts = clamp_counts(count_array, max_points)
    if int(active_counts.sum()) < 2:
        raise ValueError("Need at least two latent timesteps to build a UMAP embedding")
    return DatasetIndex(
        latent_files=latent_files,
        counts=count_array,
        active_counts=active_counts,
        latent_shape=latent_shape,
    )


def load_latent_config(latent_dir: Path) -> dict[str, Any]:
    path = latent_dir / "latent_config.json"
    return load_json(path) if path.is_file() else {}


def load_latent_stats(latent_dir: Path, latent_config: dict[str, Any]) -> LatentStats | None:
    stats_path = resolve_optional_path(latent_config.get("latent_stats_path"), config_dir=latent_dir)
    if stats_path is None or not stats_path.is_file():
        fallback = latent_dir / str(latent_config.get("latent_stats_file", "latent_stats.json"))
        stats_path = fallback if fallback.is_file() else None
    if stats_path is None:
        return None

    stats = load_json(stats_path)
    if stats.get("latent_stats_version") != 2:
        return None
    mean = np.asarray(stats["component_mean"], dtype=np.float32)
    std = np.asarray(stats["component_std_clamped"], dtype=np.float32)
    return LatentStats(mean=mean, std=std, path=stats_path)


def resolve_normalized_dir(args: argparse.Namespace, latent_config: dict[str, Any]) -> Path | None:
    if args.normalized_dir is not None:
        return args.normalized_dir.resolve()
    normalized_dir = resolve_optional_path(latent_config.get("source_data_dir"), config_dir=args.latent_dir.resolve())
    if normalized_dir is not None:
        return normalized_dir.resolve()
    fallback = PROJECT_ROOT / "data" / "normalized"
    return fallback.resolve() if fallback.is_dir() else None


def matching_normalized_files(latent_files: list[Path], normalized_dir: Path | None) -> list[Path]:
    if normalized_dir is None:
        return []
    normalized_files = [normalized_dir / path.name for path in latent_files]
    missing = [path.name for path in normalized_files if not path.is_file()]
    if missing:
        preview = ", ".join(missing[:5])
        suffix = "..." if len(missing) > 5 else ""
        log(f"Hover previews disabled; missing {len(missing)} normalized file(s): {preview}{suffix}")
        return []
    return normalized_files


def load_palette_rgb(normalized_dir: Path | None, latent_dir: Path) -> np.ndarray | None:
    candidates = [latent_dir / "palette.json"]
    if normalized_dir is not None:
        candidates.append(normalized_dir / "palette.json")
    for path in candidates:
        if not path.is_file():
            continue
        info = load_json(path)
        colors = np.asarray(info["colors_rgb"], dtype=np.uint8)
        if colors.ndim != 2 or colors.shape[1] != 3:
            raise ValueError(f"Invalid palette data in {path}")
        return colors
    log("Hover previews disabled; no palette.json found beside latents or normalized data")
    return None


def latent_stride_from_config(latent_config: dict[str, Any]) -> int:
    return int(latent_config.get("latent_temporal_stride", 2 ** int(latent_config.get("temporal_downsample", 0))))


def preview_delta_index_dtype(frame_size: int) -> np.dtype:
    flat_size = int(frame_size) * int(frame_size)
    return np.dtype("<u2") if flat_size <= np.iinfo(np.uint16).max + 1 else np.dtype("<u4")


def preview_encoding_is_current(
    paths: PreviewEncodingPaths,
    *,
    dataset: DatasetIndex,
    normalized_dir: Path,
    latent_stride: int,
    block_size: int,
    frame_size: int,
) -> bool:
    if not paths.manifest.is_file() or not paths.keyframes.is_file() or not paths.offsets.is_file() or not paths.deltas.is_file():
        return False
    manifest = load_json(paths.manifest)
    index_dtype = preview_delta_index_dtype(frame_size)
    return (
        int(manifest.get("schema_version", -1)) == 2
        and int(manifest.get("total_points", -1)) == dataset.total_points
        and int(manifest.get("block_size", -1)) == int(block_size)
        and int(manifest.get("frame_size", -1)) == int(frame_size)
        and int(manifest.get("latent_stride", -1)) == int(latent_stride)
        and manifest.get("delta_index_dtype") == index_dtype.str
        and manifest.get("normalized_dir") == serialize_project_path(normalized_dir, project_root=PROJECT_ROOT)
        and manifest.get("latent_files") == [path.name for path in dataset.latent_files]
        and manifest.get("active_counts") == dataset.active_counts.astype(int).tolist()
    )


def point_file_latent_starts(active_counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    cumulative = np.cumsum(active_counts)
    starts = np.concatenate([np.asarray([0], dtype=np.int64), cumulative[:-1]])
    return cumulative, starts


def build_preview_encoding(
    paths: PreviewEncodingPaths,
    *,
    dataset: DatasetIndex,
    normalized_files: list[Path],
    normalized_dir: Path,
    latent_stride: int,
    block_size: int,
    frame_size: int,
) -> None:
    if not normalized_files:
        raise RuntimeError("Temporal preview encoding requires matching normalized .npz files.")

    total_points = dataset.total_points
    block_size = int(block_size)
    frame_size = int(frame_size)
    num_blocks = (total_points + block_size - 1) // block_size
    keyframe_bytes = num_blocks * frame_size * frame_size
    log(
        f"Building temporal preview encoding: {format_count(total_points)} frames, "
        f"block={block_size}, size={frame_size}x{frame_size}, keyframes={format_bytes(keyframe_bytes)}"
    )
    started = time.perf_counter()
    keyframes = open_memmap(paths.keyframes, mode="w+", dtype=np.uint8, shape=(num_blocks, frame_size, frame_size))
    offsets = open_memmap(paths.offsets, mode="w+", dtype=np.uint64, shape=(total_points + 1,))
    flat_size = frame_size * frame_size
    index_dtype = preview_delta_index_dtype(frame_size)

    global_idx = 0
    current_block_prev: np.ndarray | None = None
    with paths.deltas.open("wb") as delta_file:
        for file_idx, normalized_path in enumerate(normalized_files):
            active_count = int(dataset.active_counts[file_idx])
            if active_count <= 0:
                continue
            with np.load(normalized_path) as data:
                frames = np.asarray(data["frames"], dtype=np.uint8)
            for latent_idx in range(active_count):
                frame_idx = min(max(0, latent_idx * latent_stride), len(frames) - 1)
                frame = resize_palette_frames(
                    frames[frame_idx],
                    target_height=frame_size,
                    target_width=frame_size,
                )
                frame = np.ascontiguousarray(frame, dtype=np.uint8)
                offsets[global_idx] = delta_file.tell()
                block_offset = global_idx % block_size
                if block_offset == 0:
                    keyframes[global_idx // block_size] = frame
                    delta_file.write(np.asarray([0], dtype="<u4").tobytes())
                    current_block_prev = frame.reshape(flat_size).copy()
                else:
                    assert current_block_prev is not None
                    flat = frame.reshape(flat_size)
                    changed = np.flatnonzero(flat != current_block_prev).astype(index_dtype, copy=False)
                    delta_file.write(np.asarray([len(changed)], dtype="<u4").tobytes())
                    if len(changed):
                        delta_file.write(changed.tobytes())
                        delta_file.write(flat[changed].astype(np.uint8, copy=False).tobytes())
                        current_block_prev[changed] = flat[changed]
                global_idx += 1
            if file_idx + 1 == len(normalized_files) or (file_idx + 1) % 10 == 0:
                log(f"  Encoded previews from {file_idx + 1}/{len(normalized_files)} files")
        offsets[total_points] = delta_file.tell()

    keyframes.flush()
    offsets.flush()
    if global_idx != total_points:
        raise RuntimeError(f"Expected to encode {total_points} previews, encoded {global_idx}")

    manifest = {
        "schema_version": 2,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "normalized_dir": serialize_project_path(normalized_dir, project_root=PROJECT_ROOT),
        "latent_files": [path.name for path in dataset.latent_files],
        "active_counts": dataset.active_counts.astype(int).tolist(),
        "total_points": total_points,
        "block_size": block_size,
        "frame_size": frame_size,
        "latent_stride": int(latent_stride),
        "keyframes": paths.keyframes.name,
        "offsets": paths.offsets.name,
        "deltas": paths.deltas.name,
        "delta_index_dtype": index_dtype.str,
        "delta_bytes": int(paths.deltas.stat().st_size),
    }
    paths.manifest.write_text(json.dumps(manifest, indent=2))
    log(f"Preview encoding finished in {format_seconds(time.perf_counter() - started)}")
    log(f"Preview delta bytes: {format_bytes(int(paths.deltas.stat().st_size))}")


class DeltaPreviewLoader:
    def __init__(
        self,
        *,
        paths: PreviewEncodingPaths,
        dataset: DatasetIndex,
        palette_rgb: np.ndarray | None,
        block_size: int,
        preview_size: int,
    ) -> None:
        self.paths = paths
        self.palette_rgb = palette_rgb
        self.block_size = int(block_size)
        self.preview_size = int(preview_size)
        self.keyframes = np.load(paths.keyframes, mmap_mode="r")
        self.offsets = np.load(paths.offsets, mmap_mode="r")
        self.deltas = np.memmap(paths.deltas, mode="r", dtype=np.uint8)
        manifest = load_json(paths.manifest)
        self.index_dtype = np.dtype(manifest["delta_index_dtype"])
        self.cumulative, self.starts = point_file_latent_starts(dataset.active_counts)
        self.latent_files = dataset.latent_files

    @property
    def enabled(self) -> bool:
        return self.palette_rgb is not None

    def point_title(self, point_idx: int) -> str:
        file_idx = int(np.searchsorted(self.cumulative, int(point_idx), side="right"))
        latent_idx = int(point_idx - self.starts[file_idx])
        return f"{self.latent_files[file_idx].name} | latent {latent_idx}"

    def _apply_delta(self, flat: np.ndarray, point_idx: int) -> None:
        start = int(self.offsets[point_idx])
        end = int(self.offsets[point_idx + 1])
        if end <= start:
            return
        record = self.deltas[start:end]
        count = int(record[:4].view("<u4")[0])
        if count <= 0:
            return
        index_end = 4 + count * self.index_dtype.itemsize
        indices = record[4:index_end].view(self.index_dtype)
        values = record[index_end:index_end + count]
        flat[indices] = values

    def preview_rgb(self, point_idx: int) -> tuple[np.ndarray, str] | None:
        if not self.enabled:
            return None
        point_idx = int(point_idx)
        block_idx = point_idx // self.block_size
        block_start = block_idx * self.block_size
        frame = np.array(self.keyframes[block_idx], dtype=np.uint8, copy=True)
        flat = frame.reshape(-1)
        for idx in range(block_start + 1, point_idx + 1):
            self._apply_delta(flat, idx)
        if self.preview_size != frame.shape[0]:
            frame = resize_palette_frames(
                frame,
                target_height=self.preview_size,
                target_width=self.preview_size,
            )
        assert self.palette_rgb is not None
        rgb = np.ascontiguousarray(self.palette_rgb[frame])
        return rgb, self.point_title(point_idx)


def iter_latent_feature_batches(
    dataset: DatasetIndex,
    *,
    batch_size: int,
    stats: LatentStats | None,
) -> Iterator[np.ndarray]:
    for file_idx, path in enumerate(dataset.latent_files):
        active_count = int(dataset.active_counts[file_idx])
        if active_count <= 0:
            continue

        with np.load(path, mmap_mode="r") as data:
            latents = np.asarray(data["latents"][:, :active_count])

        for start in range(0, active_count, batch_size):
            stop = min(start + batch_size, active_count)
            chunk = np.moveaxis(latents[:, start:stop], 1, 0).astype(np.float32, copy=False)
            if stats is not None:
                chunk = (chunk - stats.mean[None, :, :, :]) / stats.std[None, :, :, :]
            yield chunk.reshape(chunk.shape[0], -1)


def fit_streaming_pca(
    dataset: DatasetIndex,
    *,
    pca_dims: int,
    batch_size: int,
    stats: LatentStats | None,
) -> Any:
    from sklearn.decomposition import IncrementalPCA

    effective_dims = min(int(pca_dims), dataset.feature_dim, dataset.total_points)
    if effective_dims < 2:
        raise ValueError("Effective PCA dimension is below 2")

    log(f"Fitting streaming PCA: {effective_dims} dims from {dataset.feature_dim:,} raw features")
    started = time.perf_counter()
    pca = IncrementalPCA(n_components=effective_dims, batch_size=max(batch_size, effective_dims))
    fitted_batches = 0
    pending: list[np.ndarray] = []
    pending_rows = 0

    def flush_pending(force: bool = False) -> None:
        nonlocal fitted_batches, pending, pending_rows
        if pending_rows <= 0:
            return
        if pending_rows < effective_dims and not force:
            return
        batch = pending[0] if len(pending) == 1 else np.concatenate(pending, axis=0)
        if batch.shape[0] < effective_dims:
            return
        pca.partial_fit(batch)
        fitted_batches += 1
        if fitted_batches == 1 or fitted_batches % 25 == 0:
            rows = min(fitted_batches * max(batch_size, effective_dims), dataset.total_points)
            log(f"  PCA batches: {fitted_batches:,} (~{format_count(rows)} rows seen)")
        pending = []
        pending_rows = 0

    for batch in iter_latent_feature_batches(dataset, batch_size=batch_size, stats=stats):
        pending.append(batch)
        pending_rows += int(batch.shape[0])
        flush_pending()

    flush_pending(force=fitted_batches == 0)
    if pending_rows:
        log(f"  PCA kept final short tail out of fit: {format_count(pending_rows)} rows")
    log(f"PCA fit finished in {format_seconds(time.perf_counter() - started)}")
    return pca


def write_reduced_features(
    paths: ArtifactPaths,
    dataset: DatasetIndex,
    *,
    pca: Any,
    batch_size: int,
    stats: LatentStats | None,
) -> np.memmap:
    reduced_dims = int(pca.n_components_)
    expected_bytes = dataset.total_points * reduced_dims * np.dtype(np.float32).itemsize
    log(f"Writing PCA features: {format_count(dataset.total_points)} x {reduced_dims} ({format_bytes(expected_bytes)})")
    started = time.perf_counter()
    reduced = open_memmap(paths.reduced_features, mode="w+", dtype=np.float32, shape=(dataset.total_points, reduced_dims))

    offset = 0
    for batch_index, batch in enumerate(iter_latent_feature_batches(dataset, batch_size=batch_size, stats=stats), start=1):
        transformed = pca.transform(batch).astype(np.float32, copy=False)
        stop = offset + transformed.shape[0]
        reduced[offset:stop] = transformed
        offset = stop
        if batch_index == 1 or batch_index % 25 == 0:
            log(f"  PCA transformed {format_count(offset)}/{format_count(dataset.total_points)} rows")

    reduced.flush()
    if offset != dataset.total_points:
        raise RuntimeError(f"Expected to write {dataset.total_points} rows, wrote {offset}")
    log(f"PCA feature write finished in {format_seconds(time.perf_counter() - started)}")
    return reduced


def load_reduced_features(paths: ArtifactPaths, dataset: DatasetIndex) -> np.memmap:
    reduced = np.load(paths.reduced_features, mmap_mode="r")
    if reduced.ndim != 2 or reduced.shape[0] != dataset.total_points:
        raise ValueError(
            f"{paths.reduced_features} has shape {tuple(reduced.shape)}; expected ({dataset.total_points}, pca_dims)"
        )
    return reduced


def choose_umap_backend(requested: str) -> tuple[str, Any]:
    if requested in ("auto", "cuml"):
        try:
            from cuml.manifold import UMAP as CudaUMAP  # type: ignore[import-not-found]

            return "cuml", CudaUMAP
        except Exception as exc:
            if requested == "cuml":
                raise SystemExit(f"--backend cuml requested, but RAPIDS cuML is unavailable: {exc}") from exc
            log(f"RAPIDS cuML is unavailable ({exc}); using CPU UMAP")

    try:
        import umap  # type: ignore[import-not-found]
    except ImportError as exc:
        raise SystemExit("umap-learn is not installed. Install umap-learn or use --backend cuml.") from exc
    return "cpu", umap.UMAP


def make_umap(model_cls: Any, backend: str, args: argparse.Namespace, fit_size: int) -> Any:
    n_neighbors = min(int(args.n_neighbors), max(2, int(fit_size) - 1))
    if n_neighbors != int(args.n_neighbors):
        log(f"Clamped n_neighbors to {n_neighbors} for {fit_size} UMAP landmarks")
    common_kwargs: dict[str, Any] = {
        "n_components": 2,
        "n_neighbors": n_neighbors,
        "min_dist": float(args.min_dist),
        "metric": "euclidean",
        "verbose": False,
    }
    if backend == "cuml":
        common_kwargs["random_state"] = int(args.seed)
    else:
        common_kwargs["low_memory"] = True
        common_kwargs["n_jobs"] = max(1, os.cpu_count() or 1)
        common_kwargs["transform_seed"] = int(args.seed)

    try:
        return model_cls(**common_kwargs)
    except TypeError:
        common_kwargs.pop("verbose", None)
        return model_cls(**common_kwargs)


def as_numpy(array: Any) -> np.ndarray:
    if hasattr(array, "get"):
        array = array.get()
    elif hasattr(array, "to_numpy"):
        array = array.to_numpy()
    return np.asarray(array, dtype=np.float32)


def sample_fit_matrix(reduced: np.memmap, fit_points: int, seed: int) -> np.ndarray:
    total = int(reduced.shape[0])
    size = min(int(fit_points), total)
    rng = np.random.default_rng(seed)
    indices = np.sort(rng.choice(total, size=size, replace=False)) if size < total else np.arange(total)
    matrix = np.asarray(reduced[indices], dtype=np.float32)
    log(f"UMAP landmarks: {format_count(size)} of {format_count(total)} rows")
    return matrix


def fit_and_transform_umap(
    paths: ArtifactPaths,
    reduced: np.memmap,
    *,
    args: argparse.Namespace,
) -> tuple[np.memmap, str]:
    backend, model_cls = choose_umap_backend(args.backend)
    log(f"UMAP backend: {backend}")
    started = time.perf_counter()
    fit_matrix = sample_fit_matrix(reduced, fit_points=args.fit_points, seed=args.seed)
    model = make_umap(model_cls, backend, args, fit_size=int(fit_matrix.shape[0]))
    model.fit(fit_matrix)
    log(f"UMAP fit finished in {format_seconds(time.perf_counter() - started)}")

    coords = open_memmap(paths.coords, mode="w+", dtype=np.float32, shape=(reduced.shape[0], 2))
    started = time.perf_counter()
    total = int(reduced.shape[0])
    batch_size = int(args.transform_batch_size)
    for start in range(0, total, batch_size):
        stop = min(start + batch_size, total)
        transformed = as_numpy(model.transform(np.asarray(reduced[start:stop], dtype=np.float32)))
        if transformed.shape != (stop - start, 2):
            raise RuntimeError(f"UMAP transform returned shape {tuple(transformed.shape)} for rows {start}:{stop}")
        coords[start:stop] = transformed
        if start == 0 or stop == total or (start // batch_size + 1) % 10 == 0:
            log(f"  UMAP transformed {format_count(stop)}/{format_count(total)} rows")
    coords.flush()
    log(f"UMAP transform finished in {format_seconds(time.perf_counter() - started)}")
    return coords, backend


def load_coords(paths: ArtifactPaths, dataset: DatasetIndex) -> np.memmap:
    coords = np.load(paths.coords, mmap_mode="r")
    if coords.shape != (dataset.total_points, 2):
        raise ValueError(f"{paths.coords} has shape {tuple(coords.shape)}; expected ({dataset.total_points}, 2)")
    return coords


def finite_bounds(coords: np.ndarray, *, batch_size: int = 1_000_000) -> tuple[float, float, float, float]:
    x_min = math.inf
    x_max = -math.inf
    y_min = math.inf
    y_max = -math.inf
    for start in range(0, len(coords), batch_size):
        chunk = np.asarray(coords[start:start + batch_size])
        finite = np.isfinite(chunk).all(axis=1)
        if not np.any(finite):
            continue
        finite_chunk = chunk[finite]
        x_min = min(x_min, float(finite_chunk[:, 0].min()))
        x_max = max(x_max, float(finite_chunk[:, 0].max()))
        y_min = min(y_min, float(finite_chunk[:, 1].min()))
        y_max = max(y_max, float(finite_chunk[:, 1].max()))

    if not np.isfinite([x_min, x_max, y_min, y_max]).all():
        raise ValueError("UMAP coordinates contain no finite points")
    if x_min == x_max:
        x_min -= 0.5
        x_max += 0.5
    if y_min == y_max:
        y_min -= 0.5
        y_max += 0.5

    x_pad = (x_max - x_min) * 0.02
    y_pad = (y_max - y_min) * 0.02
    return x_min - x_pad, x_max + x_pad, y_min - y_pad, y_max + y_pad


def render_density_grid(
    coords: np.ndarray,
    paths: ArtifactPaths,
    *,
    density_size: int,
    cmap_name: str,
    density_gamma: float,
    density_floor: float,
) -> dict[str, Any]:
    size = int(density_size)
    log(f"Rendering density grid: {size}x{size}")
    started = time.perf_counter()
    if len(coords) > np.iinfo(np.int32).max:
        raise ValueError("point_index.npy uses int32 ids; density export supports up to 2.1B latent points")
    x_min, x_max, y_min, y_max = finite_bounds(coords)
    counts = open_memmap(paths.density_counts, mode="w+", dtype=np.uint32, shape=(size, size))
    counts[:] = 0
    point_index = open_memmap(paths.point_index, mode="w+", dtype=np.int32, shape=(size, size))
    point_index[:] = -1
    x_scale = (size - 1) / (x_max - x_min)
    y_scale = (size - 1) / (y_max - y_min)

    total = int(len(coords))
    batch_size = 1_000_000
    finite_points = 0
    for start in range(0, total, batch_size):
        chunk = np.asarray(coords[start:start + batch_size])
        finite = np.isfinite(chunk).all(axis=1)
        if not np.any(finite):
            continue
        chunk = chunk[finite]
        point_ids = np.arange(start, start + len(finite), dtype=np.int64)[finite]
        finite_points += int(chunk.shape[0])
        x_idx = np.clip(((chunk[:, 0] - x_min) * x_scale).astype(np.int64), 0, size - 1)
        y_idx = np.clip(((chunk[:, 1] - y_min) * y_scale).astype(np.int64), 0, size - 1)
        rows = size - 1 - y_idx
        np.add.at(counts, (rows, x_idx), 1)
        point_index[rows, x_idx] = point_ids.astype(np.int32, copy=False)

    peak_bin_count = int(counts.max())
    gamma = float(density_gamma)
    floor = float(density_floor)
    if paths.density_png.exists():
        paths.density_png.unlink()
    counts.flush()
    point_index.flush()
    nonempty_bins = int(np.count_nonzero(counts))
    log(f"Density grid finished in {format_seconds(time.perf_counter() - started)}")
    return {
        "bounds": [x_min, x_max, y_min, y_max],
        "density_size": size,
        "finite_points": finite_points,
        "nonempty_bins": nonempty_bins,
        "peak_bin_count": peak_bin_count,
        "counts": paths.density_counts.name,
        "point_index": paths.point_index.name,
        "cmap": cmap_name,
        "gamma": gamma,
        "floor": floor,
    }


def wrap_text(text: str, font: Any, max_width: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = word if not current else f"{current} {word}"
        if font.size(candidate)[0] <= max_width:
            current = candidate
            continue
        if current:
            lines.append(current)
        current = word
    if current:
        lines.append(current)
    return lines


def preview_surface_from_rgb(rgb: np.ndarray, pygame_module: Any) -> Any:
    rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
    height, width = rgb.shape[:2]
    return pygame_module.image.frombuffer(rgb.tobytes(), (width, height), "RGB").convert()


def density_surface_from_rgba(rgba: np.ndarray, pygame_module: Any) -> Any:
    rgba = np.ascontiguousarray(rgba, dtype=np.uint8)
    height, width = rgba.shape[:2]
    return pygame_module.image.frombuffer(rgba.tobytes(), (width, height), "RGBA").convert_alpha()


def colorize_density_counts(
    counts: np.ndarray,
    *,
    peak: int,
    cmap: Any,
    gamma: float,
    floor: float,
) -> np.ndarray:
    values = np.log1p(counts.astype(np.float32, copy=False)) / max(1.0, math.log1p(float(peak)))
    nonzero = counts > 0
    if np.any(nonzero):
        values[nonzero] = floor + (1.0 - floor) * np.power(np.clip(values[nonzero], 0.0, 1.0), gamma)
    rgba = cmap(np.clip(values, 0.0, 1.0), bytes=True)
    rgba[~nonzero, 3] = 0
    return np.ascontiguousarray(rgba)


def open_native_viewer(
    *,
    paths: ArtifactPaths,
    manifest: dict[str, Any],
    preview_loader: DeltaPreviewLoader,
    window_width: int,
    window_height: int,
    preview_size: int,
    floating_preview: bool,
    hover_radius: int,
    plot_scale: float,
    cmap_name: str,
    density_gamma: float,
    density_floor: float,
) -> None:
    import warnings

    warnings.filterwarnings("ignore", message="Your system is avx2 capable.*", category=RuntimeWarning)
    warnings.filterwarnings("ignore", message="pkg_resources is deprecated as an API.*", category=UserWarning)
    import pygame
    from matplotlib import colormaps

    pygame.init()
    pygame.display.set_caption("Latent UMAP")
    screen = pygame.display.set_mode((int(window_width), int(window_height)), pygame.RESIZABLE)
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("DejaVu Sans", 15)
    small_font = pygame.font.SysFont("DejaVu Sans", 13)
    title_font = pygame.font.SysFont("DejaVu Sans", 18, bold=True)

    coords = np.asarray(np.load(paths.coords, mmap_mode="r"), dtype=np.float32)
    finite_mask = np.isfinite(coords).all(axis=1)
    point_ids = np.arange(len(coords), dtype=np.int32)
    x_min, x_max, y_min, y_max = finite_bounds(coords)
    x_span = x_max - x_min
    y_span = y_max - y_min
    density_cmap = colormaps[str(cmap_name)]
    plot_scale = float(plot_scale)

    panel_width = 300 if floating_preview else max(int(preview_size) + 32, 380)
    scale = 1.0
    offset_x = 0.0
    offset_y = 0.0
    dragging = False
    last_mouse = (0, 0)
    hover_point_idx: int | None = None
    hover_image_point: tuple[int, int] | None = None
    hover_mouse_pos: tuple[int, int] | None = None
    hover_surface = None
    hover_title = ""
    plot_surface = None
    plot_signature: tuple[int, int, int, int, int, int, int] | None = None
    plot_point_index: np.ndarray | None = None
    plot_rect_snapshot = None
    dirty = True

    def view_rect() -> Any:
        width, height = screen.get_size()
        return pygame.Rect(0, 0, max(1, width - panel_width), height)

    def fit_view() -> None:
        nonlocal scale, offset_x, offset_y, dirty
        rect = view_rect()
        scale = 0.94 * min(rect.width / x_span, rect.height / y_span)
        offset_x = rect.x + (rect.width - x_span * scale) * 0.5 - x_min * scale
        offset_y = rect.y + (rect.height - y_span * scale) * 0.5 + y_max * scale
        dirty = True

    def world_point(mouse_pos: tuple[int, int]) -> tuple[float, float] | None:
        rect = view_rect()
        if not rect.collidepoint(mouse_pos):
            return None
        return (mouse_pos[0] - offset_x) / scale, (offset_y - mouse_pos[1]) / scale

    def screen_point(point_idx: int) -> tuple[int, int]:
        x, y = coords[int(point_idx)]
        return int(offset_x + x * scale), int(offset_y - y * scale)

    def nearest_indexed_point(mouse_pos: tuple[int, int]) -> int | None:
        if plot_point_index is None or plot_rect_snapshot is None:
            return None
        if not plot_rect_snapshot.collidepoint(mouse_pos):
            return None
        x = int((mouse_pos[0] - plot_rect_snapshot.left) * plot_scale)
        y = int((mouse_pos[1] - plot_rect_snapshot.top) * plot_scale)
        radius = max(1, int(math.ceil(int(hover_radius) * plot_scale)))
        x0 = max(0, x - radius)
        x1 = min(plot_point_index.shape[1], x + radius + 1)
        y0 = max(0, y - radius)
        y1 = min(plot_point_index.shape[0], y + radius + 1)
        window = plot_point_index[y0:y1, x0:x1]
        populated = window >= 0
        if not np.any(populated):
            return None
        rows, cols = np.nonzero(populated)
        dx = cols + x0 - x
        dy = rows + y0 - y
        distances = dx * dx + dy * dy
        nearest = int(np.argmin(distances))
        return int(window[rows[nearest], cols[nearest]])

    def zoom_at(mouse_pos: tuple[int, int], factor: float) -> None:
        nonlocal scale, offset_x, offset_y, dirty
        before_x = (mouse_pos[0] - offset_x) / scale
        before_y = (mouse_pos[1] - offset_y) / scale
        scale = min(max(scale * factor, 0.02), 512.0)
        offset_x = mouse_pos[0] - before_x * scale
        offset_y = mouse_pos[1] - before_y * scale
        dirty = True

    def update_hover(mouse_pos: tuple[int, int]) -> None:
        nonlocal hover_point_idx, hover_image_point, hover_mouse_pos, hover_surface, hover_title, dirty
        def clear_floating_hover() -> None:
            nonlocal hover_point_idx, hover_image_point, hover_mouse_pos, hover_surface, hover_title, dirty
            if not floating_preview or hover_point_idx is None:
                return
            hover_point_idx = None
            hover_image_point = None
            hover_mouse_pos = None
            hover_surface = None
            hover_title = ""
            dirty = True

        if world_point(mouse_pos) is None:
            clear_floating_hover()
            return
        point_idx = nearest_indexed_point(mouse_pos)
        if point_idx is None:
            clear_floating_hover()
            return
        snapped_point = screen_point(point_idx)
        if point_idx == hover_point_idx and hover_image_point == snapped_point and hover_mouse_pos == mouse_pos:
            return
        hover_point_idx = point_idx
        hover_image_point = snapped_point
        hover_mouse_pos = mouse_pos
        preview = preview_loader.preview_rgb(point_idx)
        if preview is None:
            hover_surface = None
            hover_title = f"point {point_idx:,}"
        else:
            rgb, hover_title = preview
            hover_surface = preview_surface_from_rgb(rgb, pygame)
        dirty = True

    def floating_preview_rect(surface: Any, mouse_pos: tuple[int, int]) -> Any:
        rect = view_rect()
        margin = 14
        gap = 18
        width, height = surface.get_size()
        x = mouse_pos[0] + gap
        y = mouse_pos[1] + gap
        if x + width + margin > rect.right:
            x = mouse_pos[0] - width - gap
        if y + height + margin > rect.bottom:
            y = mouse_pos[1] - height - gap
        x = min(max(rect.left + margin, x), rect.right - width - margin)
        y = min(max(rect.top + margin, y), rect.bottom - height - margin)
        return pygame.Rect(int(x), int(y), width, height)

    def draw_floating_preview() -> None:
        if not floating_preview or hover_surface is None or hover_mouse_pos is None:
            return
        image_rect = floating_preview_rect(hover_surface, hover_mouse_pos)
        frame_rect = image_rect.inflate(8, 8)
        pygame.draw.rect(screen, (9, 10, 12), frame_rect)
        pygame.draw.rect(screen, (235, 240, 242), frame_rect, 1)
        screen.blit(hover_surface, image_rect.topleft)

    def draw_density(rect: Any) -> None:
        nonlocal plot_surface, plot_signature, plot_point_index, plot_rect_snapshot
        render_width = max(1, int(rect.width * plot_scale))
        render_height = max(1, int(rect.height * plot_scale))
        signature = (
            render_width,
            render_height,
            int(round(scale * 1_000_000)),
            int(round(offset_x * 100)),
            int(round(offset_y * 100)),
            int(rect.width),
            int(rect.height),
        )
        if plot_signature != signature or plot_surface is None:
            counts = np.zeros((render_height, render_width), dtype=np.uint32)
            point_map = np.full((render_height, render_width), -1, dtype=np.int32)
            sx = (coords[:, 0] * scale + offset_x - rect.left) * plot_scale
            sy = (offset_y - coords[:, 1] * scale - rect.top) * plot_scale
            visible = (
                finite_mask
                & (sx >= 0.0)
                & (sx < render_width)
                & (sy >= 0.0)
                & (sy < render_height)
            )
            if np.any(visible):
                x_idx = sx[visible].astype(np.int32, copy=False)
                y_idx = sy[visible].astype(np.int32, copy=False)
                np.add.at(counts, (y_idx, x_idx), 1)
                point_map[y_idx, x_idx] = point_ids[visible]
            peak = max(1, int(counts.max()))
            rgba = colorize_density_counts(
                counts,
                peak=peak,
                cmap=density_cmap,
                gamma=density_gamma,
                floor=density_floor,
            )
            tile_surface = density_surface_from_rgba(rgba, pygame)
            plot_surface = pygame.transform.smoothscale(tile_surface, rect.size)
            plot_signature = signature
            plot_point_index = point_map
            plot_rect_snapshot = rect.copy()
        screen.blit(plot_surface, rect.topleft)

    def draw_panel() -> None:
        width, height = screen.get_size()
        x0 = width - panel_width
        panel_rect = pygame.Rect(x0, 0, panel_width, height)
        pygame.draw.rect(screen, (16, 18, 21), panel_rect)
        pygame.draw.line(screen, (55, 60, 66), (x0, 0), (x0, height), 1)
        x = x0 + 16
        y = 16
        screen.blit(title_font.render("Latent UMAP", True, (235, 240, 242)), (x, y))
        y += 30
        meta = f"{format_count(int(manifest['total_points']))} points | {manifest.get('umap_backend', 'unknown')} | {scale:.2f}x"
        for line in wrap_text(meta, small_font, panel_width - 32):
            screen.blit(small_font.render(line, True, (180, 190, 195)), (x, y))
            y += 18
        y += 10
        if hover_surface is not None and not floating_preview:
            screen.blit(hover_surface, (x, y))
            y += hover_surface.get_height() + 12
        elif hover_surface is None and not floating_preview:
            box = pygame.Rect(x, y, int(preview_size), int(preview_size))
            pygame.draw.rect(screen, (28, 31, 35), box)
            pygame.draw.rect(screen, (70, 76, 82), box, 1)
            screen.blit(font.render("Hover a non-empty pixel", True, (170, 180, 185)), (x + 14, y + 14))
            y += int(preview_size) + 12
        else:
            y += 4
        if hover_title:
            for line in wrap_text(hover_title, small_font, panel_width - 32):
                screen.blit(small_font.render(line, True, (220, 225, 228)), (x, y))
                y += 18
        y = max(y + 16, height - 84)
        for line in ("Wheel: zoom", "Drag: pan", "F: fit   Esc: quit"):
            screen.blit(small_font.render(line, True, (150, 158, 164)), (x, y))
            y += 18

    fit_view()
    update_hover(pygame.mouse.get_pos())

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                elif event.key == pygame.K_f:
                    fit_view()
                elif event.key in (pygame.K_EQUALS, pygame.K_PLUS):
                    zoom_at(pygame.mouse.get_pos(), 1.25)
                elif event.key == pygame.K_MINUS:
                    zoom_at(pygame.mouse.get_pos(), 0.8)
            elif event.type == pygame.VIDEORESIZE:
                dirty = True
            elif event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 1 and view_rect().collidepoint(event.pos):
                    dragging = True
                    last_mouse = event.pos
                elif event.button == 4:
                    zoom_at(event.pos, 1.2)
                elif event.button == 5:
                    zoom_at(event.pos, 1 / 1.2)
            elif event.type == pygame.MOUSEBUTTONUP:
                if event.button == 1:
                    dragging = False
            elif event.type == pygame.MOUSEWHEEL:
                wheel_y = float(getattr(event, "precise_y", event.y))
                if wheel_y != 0.0:
                    zoom_at(pygame.mouse.get_pos(), 1.2 ** wheel_y)
            elif event.type == pygame.MOUSEMOTION:
                if dragging:
                    dx = event.pos[0] - last_mouse[0]
                    dy = event.pos[1] - last_mouse[1]
                    offset_x += dx
                    offset_y += dy
                    last_mouse = event.pos
                    dirty = True
                update_hover(event.pos)

        if dirty:
            screen.fill((8, 9, 11))
            rect = view_rect()
            draw_density(rect)
            if hover_point_idx is not None:
                hover_image_point = screen_point(hover_point_idx)
            if hover_image_point is not None:
                sx, sy = hover_image_point
                pygame.draw.circle(screen, (255, 72, 72), (sx, sy), 5, 1)
            draw_floating_preview()
            draw_panel()
            pygame.display.flip()
            dirty = False
        clock.tick(144)

    pygame.quit()


def write_manifest(paths: ArtifactPaths, manifest: dict[str, Any]) -> None:
    paths.manifest.write_text(json.dumps(manifest, indent=2))


def load_reusable_density(
    paths: ArtifactPaths,
    dataset: DatasetIndex,
    *,
    density_size: int,
    cmap_name: str,
    density_gamma: float,
    density_floor: float,
) -> dict[str, Any] | None:
    if not paths.manifest.is_file() or not paths.density_counts.is_file() or not paths.point_index.is_file():
        return None
    manifest = load_json(paths.manifest)
    density = manifest.get("density")
    if not isinstance(density, dict):
        return None
    if int(manifest.get("total_points", -1)) != dataset.total_points:
        return None
    if int(density.get("density_size", -1)) != int(density_size):
        return None
    if density.get("counts") != paths.density_counts.name:
        return None
    if density.get("point_index") != paths.point_index.name:
        return None
    if density.get("cmap") != cmap_name:
        return None
    if abs(float(density.get("gamma", -1.0)) - float(density_gamma)) > 1e-9:
        return None
    if abs(float(density.get("floor", -1.0)) - float(density_floor)) > 1e-9:
        return None
    return density


def build_manifest(
    *,
    args: argparse.Namespace,
    latent_dir: Path,
    normalized_dir: Path | None,
    dataset: DatasetIndex,
    stats: LatentStats | None,
    pca_dims: int,
    umap_backend: str,
    density: dict[str, Any] | None,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "latent_dir": serialize_project_path(latent_dir, project_root=PROJECT_ROOT),
        "normalized_dir": None if normalized_dir is None else serialize_project_path(normalized_dir, project_root=PROJECT_ROOT),
        "latent_files": [path.name for path in dataset.latent_files],
        "latent_counts": dataset.counts.astype(int).tolist(),
        "active_counts": dataset.active_counts.astype(int).tolist(),
        "total_points": dataset.total_points,
        "latent_shape": list(dataset.latent_shape),
        "standardized": stats is not None,
        "latent_stats_path": None if stats is None else serialize_project_path(stats.path, project_root=PROJECT_ROOT),
        "pca_dims": int(pca_dims),
        "umap_backend": umap_backend,
        "umap": {
            "fit_points": min(int(args.fit_points), dataset.total_points),
            "n_neighbors": int(args.n_neighbors),
            "min_dist": float(args.min_dist),
            "seed": int(args.seed),
        },
        "density": density,
    }


def save_pca_model(paths: ArtifactPaths, pca: Any) -> None:
    np.savez(
        paths.pca_model,
        components=np.asarray(pca.components_, dtype=np.float32),
        mean=np.asarray(pca.mean_, dtype=np.float32),
        explained_variance=np.asarray(pca.explained_variance_, dtype=np.float32),
        explained_variance_ratio=np.asarray(pca.explained_variance_ratio_, dtype=np.float32),
    )


def build_coords_manifest(
    *,
    args: argparse.Namespace,
    latent_dir: Path,
    dataset: DatasetIndex,
    stats: LatentStats | None,
    pca_dims: int,
    umap_backend: str,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "latent_dir": serialize_project_path(latent_dir, project_root=PROJECT_ROOT),
        "latent_files": [path.name for path in dataset.latent_files],
        "latent_counts": dataset.counts.astype(int).tolist(),
        "active_counts": dataset.active_counts.astype(int).tolist(),
        "total_points": dataset.total_points,
        "latent_shape": list(dataset.latent_shape),
        "standardized": stats is not None,
        "latent_stats_path": None if stats is None else serialize_project_path(stats.path, project_root=PROJECT_ROOT),
        "pca_dims": int(pca_dims),
        "umap_backend": umap_backend,
        "umap": {
            "fit_points": min(int(args.fit_points), dataset.total_points),
            "n_neighbors": int(args.n_neighbors),
            "min_dist": float(args.min_dist),
            "seed": int(args.seed),
        },
    }


def coords_manifest_matches(
    manifest: dict[str, Any],
    *,
    args: argparse.Namespace,
    latent_dir: Path,
    dataset: DatasetIndex,
    stats: LatentStats | None,
) -> bool:
    expected_stats_path = None if stats is None else serialize_project_path(stats.path, project_root=PROJECT_ROOT)
    return (
        int(manifest.get("schema_version", -1)) == 1
        and manifest.get("latent_dir") == serialize_project_path(latent_dir, project_root=PROJECT_ROOT)
        and manifest.get("latent_files") == [path.name for path in dataset.latent_files]
        and manifest.get("latent_counts") == dataset.counts.astype(int).tolist()
        and manifest.get("active_counts") == dataset.active_counts.astype(int).tolist()
        and int(manifest.get("total_points", -1)) == dataset.total_points
        and manifest.get("latent_shape") == list(dataset.latent_shape)
        and bool(manifest.get("standardized", False)) == (stats is not None)
        and manifest.get("latent_stats_path") == expected_stats_path
        and int(manifest.get("pca_dims", -1)) == min(int(args.pca_dims), dataset.feature_dim, dataset.total_points)
        and isinstance(manifest.get("umap"), dict)
        and int(manifest["umap"].get("fit_points", -1)) == min(int(args.fit_points), dataset.total_points)
        and int(manifest["umap"].get("n_neighbors", -1)) == int(args.n_neighbors)
        and abs(float(manifest["umap"].get("min_dist", -1.0)) - float(args.min_dist)) < 1e-12
        and int(manifest["umap"].get("seed", -1)) == int(args.seed)
    )


def load_reusable_coords(
    paths: ArtifactPaths,
    *,
    args: argparse.Namespace,
    latent_dir: Path,
    dataset: DatasetIndex,
    stats: LatentStats | None,
) -> tuple[np.memmap, dict[str, Any]] | None:
    if not paths.coords.is_file() or not paths.coords_manifest.is_file():
        return None
    manifest = load_json(paths.coords_manifest)
    if not coords_manifest_matches(manifest, args=args, latent_dir=latent_dir, dataset=dataset, stats=stats):
        log("Existing UMAP coordinates do not match the current latent/config fingerprint; rebuilding")
        return None
    coords = load_coords(paths, dataset)
    return coords, manifest


def main() -> None:
    args = parse_args()
    latent_dir = args.latent_dir.resolve()
    if not latent_dir.is_dir():
        raise FileNotFoundError(f"Latent directory not found: {latent_dir}")

    output_dir = resolve_output_dir(latent_dir, args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = artifact_paths(output_dir)

    log(f"Latents: {latent_dir}")
    log(f"Output:  {output_dir}")
    latent_config = load_latent_config(latent_dir)
    normalized_dir = resolve_normalized_dir(args, latent_config)
    dataset = index_latents(latent_dir, max_points=int(args.max_points))
    log(
        f"Dataset: {len(dataset.latent_files):,} files, {format_count(dataset.total_points)} active timesteps, "
        f"latent shape {dataset.latent_shape}"
    )
    if args.max_points > 0 and dataset.total_points < int(dataset.counts.sum()):
        log(f"Using --max-points cap; full corpus has {format_count(int(dataset.counts.sum()))} timesteps")
    normalized_files = matching_normalized_files(dataset.latent_files, normalized_dir)
    palette_rgb = load_palette_rgb(normalized_dir, latent_dir) if normalized_files else None
    if normalized_files and palette_rgb is not None:
        log(f"Hover previews: {normalized_dir}")

    stats = load_latent_stats(latent_dir, latent_config) if args.standardize else None
    if args.standardize and stats is None:
        log("Latent stats not found; continuing without standardization")
    elif stats is not None:
        log(f"Standardizing with {stats.path}")

    coords: np.memmap
    coords_metadata: dict[str, Any] | None = None
    coords_rebuilt = False
    reusable_coords = None if args.force or not args.reuse_coords else load_reusable_coords(
        paths,
        args=args,
        latent_dir=latent_dir,
        dataset=dataset,
        stats=stats,
    )
    if reusable_coords is not None:
        log(f"Reusing UMAP coordinates from {paths.coords}")
        coords, coords_metadata = reusable_coords
    else:
        pca = fit_streaming_pca(
            dataset,
            pca_dims=int(args.pca_dims),
            batch_size=int(args.batch_size),
            stats=stats,
        )
        save_pca_model(paths, pca)
        reduced = write_reduced_features(
            paths,
            dataset,
            pca=pca,
            batch_size=int(args.batch_size),
            stats=stats,
        )
        coords, umap_backend = fit_and_transform_umap(paths, reduced, args=args)
        coords_metadata = build_coords_manifest(
            args=args,
            latent_dir=latent_dir,
            dataset=dataset,
            stats=stats,
            pca_dims=int(reduced.shape[1]),
            umap_backend=umap_backend,
        )
        paths.coords_manifest.write_text(json.dumps(coords_metadata, indent=2))
        coords_rebuilt = True

    assert coords_metadata is not None

    density = None
    if args.write_density:
        density = None if args.force or coords_rebuilt or not args.reuse_density else load_reusable_density(
            paths,
            dataset,
            density_size=int(args.density_size),
            cmap_name=str(args.cmap),
            density_gamma=float(args.density_gamma),
            density_floor=float(args.density_floor),
        )
        if density is None:
            density = render_density_grid(
                coords,
                paths,
                density_size=int(args.density_size),
                cmap_name=str(args.cmap),
                density_gamma=float(args.density_gamma),
                density_floor=float(args.density_floor),
            )
        else:
            log(f"Reusing density grid from {paths.density_counts}")
    else:
        log("Skipping precomputed density artifacts; native viewer renders UMAP coordinates dynamically")
    manifest = build_manifest(
        args=args,
        latent_dir=latent_dir,
        normalized_dir=normalized_dir if normalized_files else None,
        dataset=dataset,
        stats=stats,
        pca_dims=int(coords_metadata["pca_dims"]),
        umap_backend=str(coords_metadata["umap_backend"]),
        density=density,
    )
    write_manifest(paths, manifest)

    if args.write_density:
        log(f"Density counts: {paths.density_counts}")
        log(f"Point index: {paths.point_index}")
    preview_paths = preview_encoding_paths(output_dir)
    latent_stride = latent_stride_from_config(latent_config)
    if args.open or args.rebuild_preview_encoding:
        if normalized_dir is None or not normalized_files:
            raise SystemExit("Temporal preview encoding requires matching normalized files. Set --normalized-dir if needed.")
        if palette_rgb is None:
            raise SystemExit("Temporal preview encoding requires palette.json beside latents or normalized data.")
        preview_current = preview_encoding_is_current(
            preview_paths,
            dataset=dataset,
            normalized_dir=normalized_dir,
            latent_stride=latent_stride,
            block_size=int(args.preview_block_size),
            frame_size=int(args.preview_frame_size),
        )
        if args.rebuild_preview_encoding or not preview_current:
            build_preview_encoding(
                preview_paths,
                dataset=dataset,
                normalized_files=normalized_files,
                normalized_dir=normalized_dir,
                latent_stride=latent_stride,
                block_size=int(args.preview_block_size),
                frame_size=int(args.preview_frame_size),
            )
        else:
            log(f"Reusing temporal preview encoding from {preview_paths.keyframes}")

    if args.open:
        preview_loader = DeltaPreviewLoader(
            paths=preview_paths,
            dataset=dataset,
            palette_rgb=palette_rgb,
            block_size=int(args.preview_block_size),
            preview_size=int(args.preview_size),
        )
        open_native_viewer(
            paths=paths,
            manifest=manifest,
            preview_loader=preview_loader,
            window_width=int(args.window_width),
            window_height=int(args.window_height),
            preview_size=int(args.preview_size),
            floating_preview=bool(args.floating_preview),
            hover_radius=int(args.hover_radius),
            plot_scale=float(args.plot_scale),
            cmap_name=str(args.cmap),
            density_gamma=float(args.density_gamma),
            density_floor=float(args.density_floor),
        )


if __name__ == "__main__":
    main()
