#!/usr/bin/env python3
"""Stage a random SMB1 reskin patch for Mesen auto-loading.

The script picks a random patch from ``roms/reskins`` and copies it into
``roms/`` using the same base name as ``Super Mario Bros. (Japan, USA).nes``.
Any previously staged ``.ips``, ``.ups``, or ``.bps`` patch for that ROM is
removed first so Mesen loads the chosen patch unambiguously.
"""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ROMS_DIR = PROJECT_ROOT / "roms"
RESKINS_DIR = ROMS_DIR / "reskins"
TARGET_ROM = ROMS_DIR / "Super Mario Bros. (Japan, USA).nes"
PATCH_SUFFIXES = (".ips", ".ups", ".bps")


def find_patch_candidates(reskins_dir: Path) -> list[Path]:
    candidates = [
        path
        for path in reskins_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in PATCH_SUFFIXES
    ]
    return sorted(candidates)


def stage_patch(source_patch: Path, target_rom: Path, dry_run: bool) -> Path:
    target_base_name = target_rom.name[: -len(target_rom.suffix)]
    target_patch = target_rom.with_name(target_base_name + source_patch.suffix.lower())

    for suffix in PATCH_SUFFIXES:
        existing_patch = target_rom.with_name(target_base_name + suffix)
        if existing_patch == target_patch or not existing_patch.exists():
            continue
        if not dry_run:
            existing_patch.unlink()

    if not dry_run:
        shutil.copy2(source_patch, target_patch)

    return target_patch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Copy a random reskin patch from roms/reskins into roms/ using "
            "the Super Mario Bros. (Japan, USA) auto-load patch filename."
        )
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional RNG seed for reproducible patch selection.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the selected patch and destination without modifying files.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if not TARGET_ROM.exists():
        raise FileNotFoundError(f"Target ROM not found: {TARGET_ROM}")
    if not RESKINS_DIR.exists():
        raise FileNotFoundError(f"Reskins directory not found: {RESKINS_DIR}")

    candidates = find_patch_candidates(RESKINS_DIR)
    if not candidates:
        raise FileNotFoundError(f"No .ips/.ups/.bps patches found in {RESKINS_DIR}")

    rng = random.Random(args.seed)
    selected_patch = rng.choice(candidates)
    staged_patch = stage_patch(selected_patch, TARGET_ROM, dry_run=args.dry_run)

    action = "Would copy" if args.dry_run else "Copied"
    print(f"{action}: {selected_patch}")
    print(f"Destination: {staged_patch}")
    print(f"Target ROM: {TARGET_ROM}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())