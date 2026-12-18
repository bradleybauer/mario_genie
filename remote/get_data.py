#!/usr/bin/env python3
"""Fetch normalized and latent datasets from remote machines."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
project_root_str = str(PROJECT_ROOT)
if project_root_str not in sys.path:
    sys.path.insert(0, project_root_str)

from remote.helpers import load_workers, report_results, rsync_from, run_on_all, show_workers, ssh


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fetch data from remotes")
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Optional dataset subfolder under data/ (e.g. 'smb1' -> data/smb1/).",
    )
    data_group = parser.add_mutually_exclusive_group()
    data_group.add_argument(
        "--only-normalized",
        action="store_true",
        help="Fetch only normalized.",
    )
    data_group.add_argument(
        "--only-latents",
        action="store_true",
        help="Fetch only latents.",
    )
    data_group.add_argument(
        "--subdir",
        type=str,
        default=None,
        help="Fetch a specific data subdirectory (e.g. 'latents_v2_7x7x16').",
    )
    parser.add_argument("workers", nargs="*", help="Worker names, or 'all' (omit to list available)")
    return parser.parse_args()


def _data_rel_prefix(dataset: str | None) -> str:
    return f"data/{dataset.strip('/')}" if dataset else "data"


def selected_data_names(
    *,
    only_normalized: bool = False,
    only_latents: bool = False,
    subdir: str | None = None,
) -> list[str]:
    if subdir:
        return [subdir.strip("/")]
    if only_normalized:
        return ["normalized"]
    if only_latents:
        return ["latents"]
    return ["normalized", "latents"]


def remote_data_sources(
    worker,
    *,
    dataset: str | None = None,
    only_normalized: bool = False,
    only_latents: bool = False,
    subdir: str | None = None,
) -> list[str]:
    """Return remote data directories that exist for a worker."""
    prefix = _data_rel_prefix(dataset)
    sources: list[str] = []
    for name in selected_data_names(
        only_normalized=only_normalized,
        only_latents=only_latents,
        subdir=subdir,
    ):
        remote_path = f"{worker.project_dir}/{prefix}/{name}"
        result = ssh(worker, f"test -d {remote_path} && echo OK || true", check=False, capture=True)
        if "OK" in (result.stdout or ""):
            sources.append(name)
    return sources


def fetch_data(
    worker,
    *,
    dataset: str | None = None,
    only_normalized: bool = False,
    only_latents: bool = False,
    subdir: str | None = None,
):
    prefix = _data_rel_prefix(dataset)
    sources = remote_data_sources(
        worker,
        dataset=dataset,
        only_normalized=only_normalized,
        only_latents=only_latents,
        subdir=subdir,
    )
    if not sources:
        selected = ", ".join(
            selected_data_names(
                only_normalized=only_normalized,
                only_latents=only_latents,
                subdir=subdir,
            )
        )
        return f"skipped (no remote data directories found under {prefix}: {selected})"

    for name in sources:
        local_dst = PROJECT_ROOT / prefix / name
        local_dst.mkdir(parents=True, exist_ok=True)
        rsync_from(
            worker,
            f"{worker.project_dir}/{prefix}/{name}/",
            f"{local_dst}/",
            extra_args=["--progress"],
        )

    return ", ".join(sources)


def main() -> None:
    args = parse_args()

    if not args.workers:
        show_workers()
        sys.exit(0)

    workers = load_workers(None if "all" in args.workers else args.workers)
    if args.subdir:
        data_suffix = f" ({args.subdir.strip('/')} only)"
    elif args.only_normalized:
        data_suffix = " (normalized only)"
    elif args.only_latents:
        data_suffix = " (latents only)"
    else:
        data_suffix = ""
    ds_suffix = f" [data/{args.dataset.strip('/')}]" if args.dataset else ""
    print(f"Fetching data from {len(workers)} worker(s){ds_suffix}{data_suffix}: {[w.name for w in workers]}")

    def fetch_selected_data(worker):
        return fetch_data(
            worker,
            dataset=args.dataset,
            only_normalized=args.only_normalized,
            only_latents=args.only_latents,
            subdir=args.subdir,
        )

    results = run_on_all(workers, fetch_selected_data, desc="get data")
    sys.exit(0 if report_results(results) else 1)


if __name__ == "__main__":
    main()