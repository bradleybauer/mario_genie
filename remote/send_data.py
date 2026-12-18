#!/usr/bin/env python3
"""Sync local data/ to remote machines."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
project_root_str = str(PROJECT_ROOT)
if project_root_str not in sys.path:
    sys.path.insert(0, project_root_str)

from remote.helpers import (
    load_workers,
    report_results,
    rsync_to,
    run_on_all,
    show_workers,
    ssh,
)


def _data_root(dataset: str | None = None) -> Path:
    base = PROJECT_ROOT / "data"
    if dataset:
        return base / dataset.strip("/")
    return base


def _remote_data_root(worker, dataset: str | None = None) -> str:
    if dataset:
        return f"{worker.project_dir}/data/{dataset.strip('/')}"
    return f"{worker.project_dir}/data"


def local_data_sources(
    *,
    dataset: str | None = None,
    include_raw: bool = False,
    only_raw: bool = False,
    only_normalized: bool = False,
    only_latents: bool = False,
    only_ram: bool = False,
    only_latents_ram: bool = False,
    only_ram_tokens: bool = False,
) -> list[Path]:
    """Return existing local data directories to sync."""
    root = _data_root(dataset)
    if only_raw:
        candidates = [root / "raw"]
    elif only_normalized:
        candidates = [root / "normalized"]
    elif only_latents:
        candidates = [root / "latents"]
    elif only_ram:
        candidates = [root / "ram"]
    elif only_latents_ram:
        candidates = [root / "latents", root / "ram"]
    elif only_ram_tokens:
        candidates = [root / "ram_tokens"]
    else:
        candidates = [
            root / "normalized",
            root / "latents",
        ]
        if include_raw:
            candidates.append(root / "raw")
    return [path for path in candidates if path.exists()]


def rsync_extra_args_for_source(source: Path) -> list[str]:
    """Return rsync flags tailored to a specific data directory."""
    extra_args = ["--progress"]
    if source.name == "raw":
        extra_args.append("--exclude=*.mss")
    elif source.name == "normalized" and any(source.glob("*.sprite_mask.bmz")):
        # Prefer compact bit-packed .sprite_mask.bmz (~100 MB) over 191 GB raw .sprite_mask.npy.
        extra_args.append("--exclude=*.sprite_mask.npy")
    return extra_args


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Send data to remotes")
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Optional dataset subfolder under data/ (e.g. 'smb1' -> data/smb1/).",
    )
    data_group = parser.add_mutually_exclusive_group()
    data_group.add_argument(
        "--raw",
        action="store_true",
        help="Also sync data/raw in addition to normalized data and latents.",
    )
    data_group.add_argument(
        "--only-raw",
        action="store_true",
        help="Sync only data/raw.",
    )
    data_group.add_argument(
        "--only-normalized",
        action="store_true",
        help="Sync only normalized frames, palette, index, and sprite masks (everything needed for VAE training).",
    )
    data_group.add_argument(
        "--only-latents",
        action="store_true",
        help="Sync the entire latents directory, including JSON metadata files.",
    )
    data_group.add_argument(
        "--only-ram",
        action="store_true",
        help="Sync only the compact ram directory (RAM + actions + metadata).",
    )
    data_group.add_argument(
        "--only-latents-ram",
        action="store_true",
        help="Sync both latents and ram directories (everything needed for video_ram_joint).",
    )
    data_group.add_argument(
        "--only-ram-tokens",
        action="store_true",
        help="Sync only ram_tokens (pre-encoded RAMWorldModel state_tokens).",
    )
    parser.add_argument("workers", nargs="*", help="Worker names, or 'all' (omit to list available)")
    return parser.parse_args()


def send_data(
    worker,
    *,
    dataset: str | None = None,
    include_raw: bool = False,
    only_raw: bool = False,
    only_normalized: bool = False,
    only_latents: bool = False,
    only_ram: bool = False,
    only_latents_ram: bool = False,
    only_ram_tokens: bool = False,
):
    remote_root = _remote_data_root(worker, dataset)
    sources = local_data_sources(
        dataset=dataset,
        include_raw=include_raw,
        only_raw=only_raw,
        only_normalized=only_normalized,
        only_latents=only_latents,
        only_ram=only_ram,
        only_latents_ram=only_latents_ram,
        only_ram_tokens=only_ram_tokens,
    )
    if not sources:
        if only_raw:
            selected = "raw"
        elif only_normalized:
            selected = "normalized"
        elif only_latents:
            selected = "latents"
        elif only_ram:
            selected = "ram"
        elif only_latents_ram:
            selected = "latents, ram"
        elif only_ram_tokens:
            selected = "ram_tokens"
        else:
            selected = "normalized, latents, raw" if include_raw else "normalized, latents"
        return f"skipped (no local data directories found: {selected})"

    ssh(worker, f"mkdir -p {remote_root}", capture=True)
    for source in sources:
        rsync_to(
            worker,
            str(source),
            f"{remote_root}/",
            extra_args=rsync_extra_args_for_source(source),
        )
    return ", ".join(s.name for s in sources)


def main():
    args = parse_args()

    if not args.workers:
        show_workers()
        sys.exit(0)

    workers = load_workers(None if "all" in args.workers else args.workers)
    if args.only_raw:
        raw_suffix = " (raw only)"
    elif args.only_normalized:
        raw_suffix = " (normalized only)"
    elif args.only_latents:
        raw_suffix = " (latents only)"
    elif args.only_ram:
        raw_suffix = " (ram only)"
    elif args.only_latents_ram:
        raw_suffix = " (latents + ram only)"
    elif args.only_ram_tokens:
        raw_suffix = " (ram_tokens only)"
    elif args.raw:
        raw_suffix = " (+ raw)"
    else:
        raw_suffix = ""
    ds_suffix = f" [data/{args.dataset.strip('/')}]" if args.dataset else ""
    print(f"Sending data to {len(workers)} worker(s){ds_suffix}{raw_suffix}: {[w.name for w in workers]}")

    def send_selected_data(worker):
        return send_data(
            worker,
            dataset=args.dataset,
            include_raw=args.raw,
            only_raw=args.only_raw,
            only_normalized=args.only_normalized,
            only_latents=args.only_latents,
            only_ram=args.only_ram,
            only_latents_ram=args.only_latents_ram,
            only_ram_tokens=args.only_ram_tokens,
        )

    results = run_on_all(workers, send_selected_data, desc="send data")
    sys.exit(0 if report_results(results) else 1)


if __name__ == "__main__":
    main()
