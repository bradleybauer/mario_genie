#!/usr/bin/env python3
"""Export a compact RAM + actions dataset from data/normalized into data/ram.

Each episode .npz stores only ``ram`` (uint8) and ``actions`` (uint8) with
``np.savez_compressed``, shrinking the 162 GB normalized dataset to ~60-100 MB
while staying 100% compatible with ``NormalizedSequenceDataset``,
``scripts/train/ram_world_model.py``, ``scripts/train/ram_vae.py``, and
``scripts/eval/eval_ram_world_model.py``.

Usage:
    uv run python scripts/collect/export_ram_dataset.py
"""
from __future__ import annotations

import argparse
import concurrent.futures
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset_index import build_normalized_index, write_index


METADATA_FILES = ("ram_addresses.json", "actions.json")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export compact RAM + actions dataset from data/normalized.")
    parser.add_argument("--source-dir", type=str, default="data/normalized")
    parser.add_argument("--output-dir", type=str, default="data/ram")
    parser.add_argument("--num-workers", type=int, default=min(os.cpu_count() or 1, 12))
    parser.add_argument("--overwrite", action="store_true", help="Re-export files that already exist.")
    return parser.parse_args()


def _export_one(src: Path, dst: Path, *, overwrite: bool) -> tuple[str, int, int, bool]:
    if dst.is_file() and not overwrite:
        return src.name, src.stat().st_size, dst.stat().st_size, True
    with np.load(src) as npz:
        if "ram" not in npz.files or "actions" not in npz.files:
            raise KeyError(f"{src.name} missing 'ram' or 'actions' (found {npz.files})")
        ram = np.asarray(npz["ram"], dtype=np.uint8)
        actions = np.asarray(npz["actions"], dtype=np.uint8)
    tmp_dst = dst.with_name(f".{dst.stem}.tmp.npz")
    np.savez_compressed(tmp_dst, ram=ram, actions=actions)
    tmp_dst.replace(dst)
    return src.name, src.stat().st_size, dst.stat().st_size, False


def main() -> None:
    args = parse_args()
    src_dir = Path(args.source_dir).resolve()
    out_dir = Path(args.output_dir).resolve()
    if not src_dir.is_dir():
        raise SystemExit(f"Source directory not found: {src_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    npz_files = sorted(src_dir.glob("*.npz"))
    if not npz_files:
        raise SystemExit(f"No .npz files found in {src_dir}")

    t0 = time.perf_counter()
    total_src = 0
    total_dst = 0
    skipped = 0
    done = 0

    print(f"Exporting {len(npz_files)} episodes from {src_dir} -> {out_dir} ({args.num_workers} workers)...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(args.num_workers))) as pool:
        futures = [
            pool.submit(_export_one, src, out_dir / src.name, overwrite=args.overwrite)
            for src in npz_files
        ]
        for fut in concurrent.futures.as_completed(futures):
            _, s_bytes, d_bytes, was_skipped = fut.result()
            total_src += s_bytes
            total_dst += d_bytes
            skipped += int(was_skipped)
            done += 1
            if done == len(npz_files) or done % 25 == 0:
                print(f"  {done}/{len(npz_files)} exported ({total_dst / 1e6:.1f} MB written)", flush=True)

    for meta_name in METADATA_FILES:
        src_meta = src_dir / meta_name
        if not src_meta.is_file():
            raise SystemExit(f"Missing required metadata file: {src_meta}")
        shutil.copy2(src_meta, out_dir / meta_name)

    index = build_normalized_index(out_dir)
    index_path = write_index(out_dir, index)
    elapsed = time.perf_counter() - t0
    ratio = total_src / max(total_dst, 1)
    print(
        f"Done in {elapsed:.1f}s: {len(npz_files)} files ({skipped} skipped) | "
        f"{total_src / 1e9:.2f} GB -> {total_dst / 1e6:.1f} MB ({ratio:.0f}x smaller) | "
        f"wrote {index_path.name}"
    )


if __name__ == "__main__":
    main()
