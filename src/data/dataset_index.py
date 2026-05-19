"""Build and load dataset index JSON files.

The index pre-computes per-file metadata (frame counts, shapes, available
arrays) so that dataset classes can skip opening every .npz on init.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

INDEX_FILENAME = "dataset_index.json"
INDEX_VERSION = 1


def build_normalized_index(data_dir: str | Path) -> dict[str, Any]:
    """Scan normalized .npz files and return an index dict."""
    data_dir = Path(data_dir)
    npz_files = sorted(data_dir.glob("*.npz"))
    files: list[dict[str, Any]] = []
    for path in npz_files:
        with np.load(path, mmap_mode="r") as npz:
            entry: dict[str, Any] = {"filename": path.name, "arrays": list(npz.files)}
            # Determine sequence length from first available sequenced array
            seq_len: int | None = None
            for key in ("frames", "actions", "ram", "audio"):
                if key in npz.files:
                    seq_len = int(npz[key].shape[0])
                    break
            entry["frame_count"] = seq_len or 0
            if "frames" in npz.files:
                entry["frame_shape"] = list(int(d) for d in npz["frames"].shape[1:])
            if "audio" in npz.files:
                entry["audio_width"] = int(npz["audio"].shape[1])
            if "audio_sample_rate" in npz.files:
                entry["audio_sample_rate"] = int(np.asarray(npz["audio_sample_rate"]).item())
            if "video_fps" in npz.files:
                entry["video_fps"] = float(np.asarray(npz["video_fps"]).item())
            if "ram" in npz.files:
                entry["ram_columns"] = int(npz["ram"].shape[1])
            files.append(entry)
    return {"version": INDEX_VERSION, "files": files}


def build_latent_index(data_dir: str | Path) -> dict[str, Any]:
    """Scan latent .npz files and return an index dict."""
    data_dir = Path(data_dir)
    npz_files = sorted(p for p in data_dir.glob("*.npz"))
    files: list[dict[str, Any]] = []
    for path in npz_files:
        with np.load(path, mmap_mode="r") as npz:
            entry: dict[str, Any] = {"filename": path.name, "arrays": list(npz.files)}
            if "latents" in npz.files:
                shape = npz["latents"].shape  # (C, T, H, W)
                entry["frame_count"] = int(shape[1])
                entry["latent_shape"] = [int(shape[0]), int(shape[2]), int(shape[3])]
            else:
                entry["frame_count"] = 0
            if "actions" in npz.files:
                entry["action_count"] = int(npz["actions"].shape[0])
                entry["action_shape"] = [int(dim) for dim in npz["actions"].shape[1:]]
            files.append(entry)
    return {"version": INDEX_VERSION, "files": files}


def write_index(data_dir: str | Path, index: dict[str, Any]) -> Path:
    """Write an index dict to dataset_index.json and return the path."""
    path = Path(data_dir) / INDEX_FILENAME
    with path.open("w") as f:
        json.dump(index, f, indent=2)
    return path


def load_index(data_dir: str | Path) -> dict[str, Any] | None:
    """Load dataset_index.json if it exists and is valid, else return None."""
    path = Path(data_dir) / INDEX_FILENAME
    if not path.is_file():
        return None
    try:
        with path.open() as f:
            index = json.load(f)
        if not isinstance(index, dict) or index.get("version") != INDEX_VERSION:
            return None
        return index
    except (json.JSONDecodeError, KeyError):
        return None
