#!/usr/bin/env python3
"""Headless savestate forking + counterfactual RAM fuzzing + live BC policy viewer.

Uses existing Mesen ``.mss`` savestates (e.g. the 49,714 savestates in ``data/raw/``)
to automatically generate diverse counterfactual gameplay recordings at high speed
using ``Mesen --testRunner`` (zero human playing time), OR launches the Mesen GUI
with a live HUD overlay (``--watch``) so you can visually verify your BC policy.

Features:
  1. **Noisy-BC multi-branch savestate forking** (100% game-agnostic):
     Forks ``--branches-per-state`` counterfactual rollouts from the same ``.mss``
     savestate using your trained ``RAMBCPolicy`` + ``StickyNoiseController``.
  2. **Emulator-verified counterfactual RAM fuzzing** (``--fuzz-preset smb1_mechanics``):
     Mutates select RAM bytes right after loading a savestate and lets the real
     6502 emulator simulate the consequences (100% ground-truth Video + RAM):
       - Paired ``Lives in {0, 1, 2}`` forks near deaths/enemies/pits (Game Over vs Next Screen)
       - ``Timer in {002..005}`` forks across random mid-level states (Timeout deaths)
       - Score/coins randomization to break scene-fingerprint memorization
       - High-noise sticky-action forks for enemy hits, pit scroll-lock, and wall bounces
  3. **Live visualization & preview GIFs**:
     - ``--watch`` opens Mesen at 60 FPS with a live policy HUD overlay.
     - ``--render-gif preview.gif`` renders a recorded fork (with NES controller overlay) to GIF.

Usage:
    # 1) Watch your BC policy play live in Mesen GUI (verify intelligence first!)
    uv run python scripts/collect/fork_savestates.py \
      --bc-checkpoint checkpoints/bc_policy_smb1/best.pt \
      --watch --num-states 5 --fork-frames 600 --noise-prob 0.15

    # 2) Bulk headless data generation into data/smb1/raw/forked_bc/ (6 parallel workers)
    uv run python scripts/collect/fork_savestates.py \
      --bc-checkpoint checkpoints/bc_policy_smb1/best.pt \
      --output-dir data/smb1/raw/forked_bc \
      --fuzz-preset smb1_mechanics \
      --num-states 200 --branches-per-state 3 --fork-frames 480 \
      --workers 6 --noise-prob 0.20
"""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
from datetime import datetime
import json
import os
from pathlib import Path
import queue
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from rich.console import Console
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.bc_policy import (
    LoadedBCPolicy,
    StickyNoiseController,
    format_mesen_action_byte,
    load_bc_policy,
)

console = Console()

DEFAULT_MESEN_BIN = PROJECT_ROOT / "mesen" / "bin" / "linux-x64" / "Release" / "Mesen"
DEFAULT_ROM_PATH = PROJECT_ROOT / "roms" / "Super Mario Bros. (Japan, USA).nes"
DEFAULT_SOURCE_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "smb1" / "raw" / "forked_bc"
LUA_BRIDGE_TEMPLATE = PROJECT_ROOT / "scripts" / "collect" / "mesen_policy_bridge.lua"


# Memory patch tuple: (space, address, value) where space is "R" (NES RAM) or "P" (NES PPU).
MemPatch = tuple[str, int, int]


@dataclass(frozen=True)
class ForkJob:
    job_id: str
    savestate_path: Path
    output_base: Path | None
    num_frames: int
    warmup_frames: int
    mem_patches: tuple[MemPatch, ...]
    noise_prob: float
    sticky_min: int
    sticky_max: int
    temperature: float
    greedy: bool
    seed: int
    tag: str


# ---------------------------------------------------------------------------
# Savestate discovery, game-agnostic surprise scoring & PPU-synced fuzzing
# ---------------------------------------------------------------------------


def discover_savestates(raw_dir: Path) -> list[tuple[Path, Path | None, int | None]]:
    """Return ``(mss_path, recording_ram_npy_or_None, frame_number_or_None)`` across ``raw_dir``."""
    results: list[tuple[Path, Path | None, int | None]] = []
    for states_dir in sorted(raw_dir.glob("*_states")):
        if not states_dir.is_dir():
            continue
        rec_base = states_dir.name[: -len("_states")]
        ram_npy = raw_dir / f"{rec_base}.ram.npy"
        ram_path = ram_npy if ram_npy.is_file() else None
        for mss in sorted(states_dir.glob("frame_*.mss")):
            stem = mss.stem
            frame_num: int | None = None
            if stem.startswith("frame_"):
                try:
                    frame_num = int(stem[len("frame_") :])
                except ValueError:
                    frame_num = None
            results.append((mss, ram_path, frame_num))
    if not results:
        for mss in sorted(raw_dir.glob("*.mss")):
            results.append((mss, None, None))
    return results


def parse_ram_patch_arg(raw_patches: list[str]) -> list[MemPatch]:
    """Parse ``ADDR=VAL``, ``R:ADDR=VAL``, or ``P:ADDR=VAL`` (PPU) patch specs."""
    parsed: list[MemPatch] = []
    for item in raw_patches:
        for part in item.split(","):
            part = part.strip()
            if not part:
                continue
            space = "R"
            body = part
            if len(body) >= 2 and body[0].upper() in ("R", "P") and body[1] == ":":
                space = body[0].upper()
                body = body[2:]
            sep = "=" if "=" in body else ":"
            if sep not in body:
                raise ValueError(f"Invalid --ram-patch {part!r}; expected [R:|P:]ADDR=VAL (e.g. 0x075A=0)")
            a_s, v_s = body.split(sep, 1)
            addr = int(a_s.strip(), 0)
            val = int(v_s.strip(), 0)
            max_addr = 0x4000 if space == "P" else 0x800
            if not (0 <= addr < max_addr) or not (0 <= val <= 0xFF):
                raise ValueError(f"Memory patch out of range: space={space}, addr={hex(addr)}, val={val}")
            parsed.append((space, addr, val))
    return parsed


def build_smb1_score_coin_fuzz(rng: np.random.Generator) -> list[MemPatch]:
    """Randomize SMB1 score & coins in BOTH RAM (including binary 0x075E) and PPU HUD nametable."""
    patches: list[MemPatch] = []
    # Score: 0x07DD=0 (millions), 0x07DE..0x07E2 = 5 BCD digits (100k..10s) -> PPU 0x2063..0x2067 + trailing 0 at 0x2068
    patches.append(("R", 0x07DD, 0))
    d0 = int(rng.integers(0, 5))
    score_digits = [d0] + [int(rng.integers(0, 10)) for _ in range(4)]
    for i, digit in enumerate(score_digits):
        patches.append(("R", 0x07DE + i, digit))
        patches.append(("P", 0x2063 + i, digit))
    patches.append(("P", 0x2068, 0))

    # Coins: BCD 0x07ED (tens), 0x07EE (ones), binary CoinTally 0x075E -> PPU 0x206D..0x206E
    c_tens = int(rng.integers(0, 10))
    c_ones = int(rng.integers(0, 10))
    patches.append(("R", 0x07ED, c_tens))
    patches.append(("R", 0x07EE, c_ones))
    patches.append(("R", 0x075E, c_tens * 10 + c_ones))
    patches.append(("P", 0x206D, c_tens))
    patches.append(("P", 0x206E, c_ones))
    return patches


def build_smb1_timer_fuzz(timer_value: int) -> list[MemPatch]:
    """Set SMB1 countdown timer in BOTH RAM (0x07F8..0x07FA, clear 0x0759) and PPU HUD (0x207A..0x207C)."""
    v = int(np.clip(timer_value, 0, 999))
    h, t, o = v // 100, (v // 10) % 10, v % 10
    return [
        ("R", 0x07F8, h),
        ("R", 0x07F9, t),
        ("R", 0x07FA, o),
        ("R", 0x0759, 0),
        ("P", 0x207A, h),
        ("P", 0x207B, t),
        ("P", 0x207C, o),
    ]


def score_savestates_by_upcoming_surprise(
    all_states: list[tuple[Path, Path | None, int | None]],
    *,
    lookahead_frames: int = 300,
    cache_path: Path | None = None,
    min_bucket_count: int | None = None,
) -> tuple[list[Path], np.ndarray]:
    """100% game-agnostic balanced rare-transition scoring across ``.mss`` savestates.

    Instead of summing rare byte flips (which gets hijacked by 100-byte
    screen-clear/area-load bursts), this filters out bulk screen-clear frames
    (>15 rare bytes flipping simultaneously) and gives every distinct rare
    ``(address, new_value)`` transition bucket an equal 1.0 vote distributed
    across the savestates preceding it. Sampling proportionally to the returned
    weights is equivalent to sampling uniformly across rare transition types.
    """
    by_rec: dict[Path, list[tuple[Path, int]]] = {}
    ordered_paths: list[Path] = []
    for mss, ram_path, fnum in all_states:
        ordered_paths.append(mss)
        if ram_path is not None and fnum is not None:
            by_rec.setdefault(ram_path, []).append((mss, fnum))

    if not by_rec:
        return ordered_paths, np.ones(len(ordered_paths), dtype=np.float64)

    eff_min_bucket = (
        int(min_bucket_count)
        if min_bucket_count is not None
        else (5 if len(ordered_paths) >= 100 else 1)
    )
    cache_sig = {
        "version": 2,
        "num_states": len(all_states),
        "num_recordings": len(by_rec),
        "lookahead_frames": int(lookahead_frames),
        "min_bucket_count": eff_min_bucket,
    }
    if cache_path is not None and cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text())
            if cached.get("sig") == cache_sig and isinstance(cached.get("scores"), dict):
                score_map: dict[str, float] = cached["scores"]
                scores = np.array([float(score_map.get(str(p), 1e-4)) for p in ordered_paths], dtype=np.float64)
                return ordered_paths, scores
        except Exception:
            pass

    t0 = time.perf_counter()
    # Pass 1: empirical per-address change probability p_i across all recordings
    change_counts: np.ndarray | None = None
    total_trans = 0
    valid_recs: list[tuple[Path, Path, list[tuple[Path, int]]]] = []
    for ram_path, entries in sorted(by_rec.items()):
        frames_path = Path(str(ram_path)[: -len(".ram.npy")] + ".frames.npy")
        if not frames_path.is_file():
            continue
        ram = np.load(ram_path, mmap_mode="r")
        if ram.ndim != 2 or ram.shape[0] < 2:
            continue
        if change_counts is None:
            change_counts = np.zeros(ram.shape[1], dtype=np.int64)
        n_f = int(ram.shape[0])
        for start in range(0, n_f - 1, 16384):
            end = min(n_f, start + 16385)
            chunk = np.asarray(ram[start:end])
            change_counts += (chunk[1:] != chunk[:-1]).sum(axis=0, dtype=np.int64)
        total_trans += n_f - 1
        valid_recs.append((ram_path, frames_path, entries))

    if change_counts is None or total_trans <= 0:
        return ordered_paths, np.ones(len(ordered_paths), dtype=np.float64)

    p_chg = change_counts / float(total_trans)
    min_chg = 10 if total_trans >= 50000 else 1
    rare_cols = np.where((change_counts >= min_chg) & (p_chg < 0.002))[0]

    # Pass 2: group preceding savestates by rare (col, new_val) transition on non-screen-clear frames
    buckets: dict[tuple[int, int], set[str]] = {}
    lead_min = min(60, max(1, int(lookahead_frames) // 5))
    lead_max = max(lead_min + 1, int(lookahead_frames))

    if len(rare_cols) > 0:
        for ram_path, frames_path, entries in valid_recs:
            ram = np.load(ram_path, mmap_mode="r")
            frames = np.load(frames_path, mmap_mode="r")
            if len(ram) != len(frames) or len(ram) < 2:
                continue
            ram_sub = np.asarray(ram[:, rare_cols], dtype=np.uint8)
            diff = ram_sub[1:] != ram_sub[:-1]
            n_flips = diff.sum(axis=1)
            # Exclude bulk screen-clear / area-load bursts (>15 rare bytes flipping at once)
            clean_ev = diff & (n_flips[:, None] <= 15)
            t_idxs, r_idxs = np.where(clean_ev)
            if len(t_idxs) == 0:
                continue
            mss_frames = np.array([f for _, f in entries], dtype=np.int64)
            for ti, ri in zip(t_idxs.tolist(), r_idxs.tolist()):
                ev_frame = int(frames[ti + 1])
                pos = int(np.searchsorted(mss_frames, ev_frame - lead_min, side="right")) - 1
                if pos >= 0 and (ev_frame - int(mss_frames[pos])) <= lead_max:
                    key = (int(rare_cols[ri]), int(ram_sub[ti + 1, ri]))
                    buckets.setdefault(key, set()).add(str(entries[pos][0]))

    # Distribute 1.0 equal vote per valid rare-transition bucket across its savestates
    score_by_path: dict[str, float] = {str(p): 1e-4 for p in ordered_paths}
    n_valid_buckets = 0
    for state_set in buckets.values():
        if len(state_set) < eff_min_bucket:
            continue
        n_valid_buckets += 1
        vote = 1.0 / float(len(state_set))
        for sp in state_set:
            score_by_path[sp] = score_by_path.get(sp, 1e-4) + vote

    scores = np.array([float(score_by_path.get(str(p), 1e-4)) for p in ordered_paths], dtype=np.float64)
    console.print(
        f"[surprise] Built {n_valid_buckets:,} balanced rare-transition buckets across "
        f"{len(ordered_paths):,} savestates ({len(rare_cols)} rare bytes) in {time.perf_counter() - t0:.1f}s."
    )
    if cache_path is not None:
        try:
            cache_path.write_text(json.dumps({"sig": cache_sig, "scores": score_by_path}))
        except OSError:
            pass
    return ordered_paths, scores


def find_smb1_rare_event_pools(
    all_states: list[tuple[Path, Path | None, int | None]],
    *,
    cache_path: Path | None = None,
) -> dict[str, list[Path]]:
    """Index SMB1 savestates preceding each key mechanic (Star, Powerup, Vine, Flagpole, Pipe, 1-UP, Damage, Death/Pit)."""
    by_rec: dict[Path, list[tuple[Path, int]]] = {}
    for mss, ram_path, fnum in all_states:
        if ram_path is not None and fnum is not None:
            by_rec.setdefault(ram_path, []).append((mss, fnum))

    pool_names = ("star", "powerup_collect", "powerup_spawn", "vine", "flagpole", "pipe", "1up", "damage", "death_pit")
    if not by_rec:
        return {k: [] for k in pool_names}

    cache_sig = {"version": 1, "num_states": len(all_states), "num_recordings": len(by_rec)}
    if cache_path is not None and cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text())
            if cached.get("sig") == cache_sig and isinstance(cached.get("pools"), dict):
                return {k: [Path(p) for p in cached["pools"].get(k, [])] for k in pool_names}
        except Exception:
            pass

    pools: dict[str, set[str]] = {k: set() for k in pool_names}
    for ram_path, entries in sorted(by_rec.items()):
        frames_path = Path(str(ram_path)[: -len(".ram.npy")] + ".frames.npy")
        if not frames_path.is_file():
            continue
        ram = np.load(ram_path, mmap_mode="r")
        frames = np.load(frames_path, mmap_mode="r")
        if len(ram) != len(frames) or len(ram) < 2 or ram.shape[1] < 0x07A0:
            continue
        sub = ram[:, 0x000E]
        om = ram[:, 0x0770]
        pyh = ram[:, 0x00B5]
        star = ram[:, 0x079F]
        pstat = ram[:, 0x0756]
        pu_on = ram[:, 0x001B]
        inj = ram[:, 0x079E]
        lives = ram[:, 0x075A]

        event_masks = {
            "star": (star[:-1] == 0) & (star[1:] > 0) & (om[1:] == 1),
            "powerup_collect": (pstat[1:] > pstat[:-1]) & (om[1:] == 1),
            "powerup_spawn": (pu_on[:-1] == 0) & (pu_on[1:] > 0) & (om[1:] == 1),
            "vine": (sub[:-1] == 8) & (sub[1:] == 1) & (om[1:] == 1),
            "flagpole": (sub[:-1] == 8) & (sub[1:] == 4) & (om[1:] == 1),
            "pipe": (sub[:-1] == 8) & np.isin(sub[1:], [2, 3, 7]) & (om[1:] == 1),
            "1up": (lives[1:] > lives[:-1]) & (lives[:-1] != 255) & (om[:-1] == 1) & (om[1:] == 1),
            "damage": (inj[:-1] == 0) & (inj[1:] > 0) & (om[1:] == 1) & (sub[:-1] == 8),
            "death_pit": (((sub[:-1] == 8) & (sub[1:] == 11)) | ((pyh[:-1] < 2) & (pyh[1:] >= 2) & (sub[:-1] == 8))) & (om[1:] == 1),
        }
        mss_frames = np.array([f for _, f in entries], dtype=np.int64)
        for name, mask in event_masks.items():
            for ti in np.where(mask)[0].tolist():
                ev_f = int(frames[ti + 1])
                pos = int(np.searchsorted(mss_frames, ev_f - 45, side="right")) - 1
                if pos >= 0 and (ev_f - int(mss_frames[pos])) <= 240:
                    pools[name].add(str(entries[pos][0]))

    out = {k: sorted(Path(p) for p in pools[k]) for k in pool_names}
    if cache_path is not None:
        try:
            cache_path.write_text(json.dumps({"sig": cache_sig, "pools": {k: [str(p) for p in v] for k, v in out.items()}}))
        except OSError:
            pass
    return out


def build_fork_jobs(
    *,
    all_states: list[tuple[Path, Path | None, int | None]],
    output_dir: Path | None,
    num_states: int,
    branches_per_state: int,
    fork_frames: int,
    warmup_frames: int,
    fuzz_preset: str,
    surprise_ratio: float,
    surprise_lookahead: int,
    surprise_cache_path: Path | None,
    extra_patches: list[MemPatch],
    noise_prob: float,
    sticky_min: int,
    sticky_max: int,
    temperature: float,
    greedy: bool,
    seed: int,
) -> list[ForkJob]:
    rng = np.random.default_rng(seed)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    jobs: list[ForkJob] = []

    state_paths, raw_scores = score_savestates_by_upcoming_surprise(
        all_states,
        lookahead_frames=surprise_lookahead,
        cache_path=surprise_cache_path,
    )
    if not state_paths:
        raise FileNotFoundError("No .mss savestates found!")

    surp_p = raw_scores / raw_scores.sum()

    smb1_pools: dict[str, list[Path]] = {}
    showcase_keys: list[str] = []
    if fuzz_preset == "smb1_mechanics":
        pool_cache = (
            surprise_cache_path.parent / ".savestate_smb1_pools_cache.json"
            if surprise_cache_path is not None
            else None
        )
        smb1_pools = find_smb1_rare_event_pools(all_states, cache_path=pool_cache)
        showcase_keys = [
            k for k in ("star", "powerup_collect", "powerup_spawn", "vine", "flagpole", "pipe", "1up", "damage")
            if smb1_pools.get(k)
        ]
        if showcase_keys:
            counts_str = ", ".join(f"{k}={len(smb1_pools[k])}" for k in showcase_keys + ["death_pit"])
            console.print(f"[smb1-pools] {counts_str}")

    def _pick_balanced_state() -> Path:
        if float(rng.random()) < float(np.clip(surprise_ratio, 0.0, 1.0)):
            return state_paths[int(rng.choice(len(state_paths), p=surp_p))]
        return state_paths[int(rng.integers(0, len(state_paths)))]

    for s_idx in range(num_states):
        showcase_name: str | None = None
        if fuzz_preset == "smb1_mechanics":
            roll = float(rng.random())
            if roll < 0.30 and showcase_keys:
                mode = "rare_showcase"
                showcase_name = showcase_keys[int(rng.integers(0, len(showcase_keys)))]
                pool = smb1_pools[showcase_name]
                mss = pool[int(rng.integers(0, len(pool)))]
            elif roll < 0.55:
                mode = "surprise_cf"
                mss = _pick_balanced_state()
            elif roll < 0.75:
                mode = "lives_cf"
                dp = smb1_pools.get("death_pit") or state_paths
                mss = dp[int(rng.integers(0, len(dp)))]
            elif roll < 0.90:
                mode = "timeout_cf"
                mss = state_paths[int(rng.integers(0, len(state_paths)))]
            else:
                mode = "high_noise_cf"
                dp = smb1_pools.get("death_pit") or state_paths
                mss = dp[int(rng.integers(0, len(dp)))]
        else:
            mode = "surprise_bc"
            mss = _pick_balanced_state()

        for b_idx in range(branches_per_state):
            patches: list[MemPatch] = list(extra_patches)
            cur_noise = noise_prob
            cur_frames = fork_frames
            tag = mode

            if mode == "rare_showcase":
                # Keep noise low on branch 0 so BC reliably grabs Star/Powerup/Vine/Flagpole!
                cur_noise = min(noise_prob, 0.05 if b_idx == 0 else 0.12)
                if b_idx > 0 or rng.random() < 0.5:
                    patches.extend(build_smb1_score_coin_fuzz(rng))
                tag = f"rare:{showcase_name}"
            elif mode == "surprise_cf":
                cur_noise = min(noise_prob, 0.12) if b_idx == 0 else noise_prob
                if b_idx > 0 or rng.random() < 0.5:
                    patches.extend(build_smb1_score_coin_fuzz(rng))
                    tag = "surprise+hudfuzz"
            elif mode == "lives_cf":
                # Explicitly pair Lives=0 (Game Over) with Lives=1/2 (Next Screen) across branches!
                lives_val = 0 if (b_idx == 0 or (branches_per_state == 1 and rng.random() < 0.6)) else int(rng.choice([1, 2]))
                patches.append(("R", 0x075A, lives_val))
                patches.extend(build_smb1_score_coin_fuzz(rng))
                tag = f"lives={lives_val}"
            elif mode == "timeout_cf":
                # Start at 004..006 so 30f warmup lets real 6502 timer tick and sync HUD before frame 0!
                t_start = int(rng.integers(4, 7))
                patches.extend(build_smb1_timer_fuzz(t_start))
                patches.extend(build_smb1_score_coin_fuzz(rng))
                tag = f"timer=00{t_start}"
            elif mode == "high_noise_cf":
                cur_noise = max(noise_prob, 0.35)
                if rng.random() < 0.5:
                    patches.append(("R", 0x075A, int(rng.choice([0, 1]))))
                patches.extend(build_smb1_score_coin_fuzz(rng))
                tag = f"highnoise({cur_noise:.2f})"

            eff_warmup = int(warmup_frames) if patches else 0
            job_id = f"fork_{stamp}_s{s_idx:04d}_b{b_idx}_{mode}"
            out_base = (output_dir / job_id) if output_dir is not None else None
            jobs.append(
                ForkJob(
                    job_id=job_id,
                    savestate_path=mss,
                    output_base=out_base,
                    num_frames=cur_frames,
                    warmup_frames=eff_warmup,
                    mem_patches=tuple(patches),
                    noise_prob=cur_noise,
                    sticky_min=sticky_min,
                    sticky_max=sticky_max,
                    temperature=temperature,
                    greedy=greedy,
                    seed=int(rng.integers(0, 2**31 - 1)),
                    tag=tag,
                )
            )
    return jobs


# ---------------------------------------------------------------------------
# Preview GIF renderer (with visual NES controller overlay)
# ---------------------------------------------------------------------------


def render_recording_gif(
    base_path: Path,
    gif_path: Path,
    *,
    fps: int = 30,
    stride: int = 2,
    max_frames: int = 300,
) -> Path:
    """Render a recorded ``<base>.avi`` + ``<base>.input.npy`` into a visual GIF with controller HUD."""
    avi_path = Path(str(base_path) + ".avi")
    inp_path = Path(str(base_path) + ".input.npy")
    if not avi_path.is_file():
        raise FileNotFoundError(f"AVI not found: {avi_path}")
    inputs = np.load(inp_path) if inp_path.is_file() else None

    # Decode lossless ZMBV AVI via ffmpeg raw RGB24 pipe (matches normalize_raw_dataset.py).
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(avi_path),
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    raw = np.frombuffer(proc.stdout, dtype=np.uint8)
    frame_bytes = 256 * 240 * 3
    n_frames = len(raw) // frame_bytes
    frames = raw[: n_frames * frame_bytes].reshape(n_frames, 240, 256, 3)

    pil_frames: list[Image.Image] = []
    for f_idx in range(0, min(n_frames, max_frames * stride), max(1, stride)):
        img = Image.fromarray(frames[f_idx])
        draw = ImageDraw.Draw(img)
        act_byte = int(inputs[f_idx]) if (inputs is not None and f_idx < len(inputs)) else 0
        label = f"f={f_idx:04d}  {format_mesen_action_byte(act_byte)}"
        draw.rectangle([2, 224, 254, 238], fill=(0, 0, 0))
        draw.text((6, 226), label, fill=(255, 255, 0))
        pil_frames.append(img)

    if not pil_frames:
        raise RuntimeError(f"No frames decoded from {avi_path}")
    gif_path.parent.mkdir(parents=True, exist_ok=True)
    pil_frames[0].save(
        gif_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=max(10, int(round(1000.0 / fps))),
        loop=0,
    )
    return gif_path


# ---------------------------------------------------------------------------
# Mesen TCP bridge worker
# ---------------------------------------------------------------------------


def _recv_exact(conn: socket.socket, n: int) -> bytes | None:
    chunks: list[bytes] = []
    remaining = n
    while remaining > 0:
        data = conn.recv(remaining)
        if not data:
            return None
        chunks.append(data)
        remaining -= len(data)
    return b"".join(chunks)


def _recv_line(conn: socket.socket, buf: bytearray) -> str | None:
    while True:
        nl = buf.find(b"\n")
        if nl != -1:
            line = bytes(buf[:nl]).decode("utf-8", errors="replace")
            del buf[: nl + 1]
            return line
        data = conn.recv(4096)
        if not data:
            return None
        buf.extend(data)


def _recv_n_from_buf(conn: socket.socket, buf: bytearray, n: int) -> bytes | None:
    while len(buf) < n:
        data = conn.recv(max(4096, n - len(buf)))
        if not data:
            return None
        buf.extend(data)
    out = bytes(buf[:n])
    del buf[:n]
    return out


def _prepare_temp_lua_script(tmp_dir: Path, worker_id: int, port: int, show_hud: bool) -> Path:
    text = LUA_BRIDGE_TEMPLATE.read_text()
    text = text.replace("__BRIDGE_PORT__", str(port))
    text = text.replace("__SHOW_HUD__", "true" if show_hud else "false")
    lua_path = tmp_dir / f"bridge_w{worker_id}.lua"
    lua_path.write_text(text)
    return lua_path


MESEN_START_BIT = 0x10   # bit 4 = START
MESEN_SELECT_BIT = 0x20  # bit 5 = SELECT


def build_noise_action_probs(
    action_values: list[int],
    action_histogram: np.ndarray | None = None,
) -> np.ndarray:
    """Build sticky-noise sampling weights that NEVER press START or SELECT."""
    if action_histogram is not None and len(action_histogram) == len(action_values):
        weights = np.sqrt(np.maximum(np.asarray(action_histogram, dtype=np.float64), 1.0))
    else:
        weights = np.ones(len(action_values), dtype=np.float64)
    allowed = np.array(
        [(int(v) & (MESEN_START_BIT | MESEN_SELECT_BIT)) == 0 for v in action_values],
        dtype=np.bool_,
    )
    if np.any(allowed):
        weights = np.where(allowed, weights, 0.0)
    total = float(weights.sum())
    return weights / total if total > 0.0 else np.ones(len(action_values), dtype=np.float64) / len(action_values)


def mask_non_start_screen_start_button(
    action_byte: int,
    ram_full: np.ndarray,
    *,
    is_smb1: bool = True,
) -> int:
    """Strip START button unless on the title/start screen (or unpausing an already-paused game)."""
    if (action_byte & MESEN_START_BIT) == 0:
        return action_byte
    if is_smb1 and len(ram_full) > 0x0776:
        on_title_screen = int(ram_full[0x0770]) == 0
        is_paused = int(ram_full[0x0776]) != 0
        if on_title_screen or is_paused:
            return action_byte
    return int(action_byte & ~MESEN_START_BIT)


class TitleScreenStartTapper:
    """Emits at most ONE clean 3-frame START tap per visit to the SMB1 Title/Start screen."""

    def __init__(
        self,
        *,
        dwell_min: int = 60,
        dwell_max: int = 180,
        tap_frames: int = 3,
        seed: int = 42,
    ) -> None:
        self.dwell_min = max(1, int(dwell_min))
        self.dwell_max = max(self.dwell_min, int(dwell_max))
        self.tap_frames = max(1, int(tap_frames))
        self.rng = np.random.default_rng(seed)
        self._frames_on_title = 0
        self._target_dwell = int(self.rng.integers(self.dwell_min, self.dwell_max + 1))
        self._tap_remaining = 0
        self._tapped_this_visit = False

    def step(self, action_byte: int, ram_full: np.ndarray, *, is_smb1: bool = True) -> tuple[int, bool]:
        """Return ``(possibly_updated_action_byte, injected_title_start)``."""
        if not is_smb1 or len(ram_full) <= 0x0772:
            return action_byte, False
        on_title = int(ram_full[0x0770]) == 0
        if not on_title:
            self._frames_on_title = 0
            self._tap_remaining = 0
            self._tapped_this_visit = False
            return action_byte, False

        # Wait until SMB1 finishes initializing the title screen (OperMode_Task >= 1)
        # before counting dwell or firing START so the tap is never swallowed during load.
        title_ready = int(ram_full[0x0772]) >= 1
        if not title_ready:
            return action_byte, False

        if self._tap_remaining > 0:
            self._tap_remaining -= 1
            return MESEN_START_BIT, True

        if (action_byte & MESEN_START_BIT) != 0:
            # Policy itself already pressed START on an interactive title screen; don't double-tap.
            self._tapped_this_visit = True
            return action_byte, False

        self._frames_on_title += 1
        if not self._tapped_this_visit and self._frames_on_title >= self._target_dwell:
            self._tapped_this_visit = True
            self._tap_remaining = self.tap_frames - 1
            self._target_dwell = int(self.rng.integers(self.dwell_min, self.dwell_max + 1))
            return MESEN_START_BIT, True

        return action_byte, False


def _worker_loop(
    worker_id: int,
    *,
    job_queue: queue.Queue[ForkJob | None],
    results: list[dict[str, Any]],
    results_lock: threading.Lock,
    policy: LoadedBCPolicy,
    policy_lock: threading.Lock,
    use_prev_actions: bool,
    action_probs: np.ndarray | None,
    allow_midgame_start: bool,
    is_smb1: bool,
    device: torch.device,
    mesen_bin: Path,
    rom_path: Path,
    watch: bool,
    timeout_s: int,
    tmp_dir: Path,
) -> None:
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("127.0.0.1", 0))
    port = int(server.getsockname()[1])
    server.listen(1)
    server.settimeout(30.0)

    lua_path = _prepare_temp_lua_script(tmp_dir, worker_id, port, show_hud=watch)

    cmd = [str(mesen_bin)]
    if not watch:
        cmd.extend(["--testRunner", f"--timeout={timeout_s}"])
    cmd.extend(
        [
            "--Debug.ScriptWindow.AllowIoOsAccess=true",
            "--Debug.ScriptWindow.AllowNetworkAccess=true",
            "--Debug.ScriptWindow.ScriptTimeout=30",
            str(rom_path),
            str(lua_path),
        ]
    )

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL if not watch else None,
        stderr=subprocess.DEVNULL if not watch else None,
    )

    kept_idx = np.asarray(policy.kept_addresses, dtype=np.int64)
    K = policy.context_frames
    noop_idx = policy.action_values.index(0) if 0 in policy.action_values else 0
    byte_to_idx = {int(v): i for i, v in enumerate(policy.action_values)}

    try:
        conn, _ = server.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        conn.settimeout(60.0)
        buf = bytearray()

        hello = _recv_line(conn, buf)
        if hello != "HELLO":
            raise RuntimeError(f"Worker {worker_id}: unexpected handshake {hello!r}")

        while True:
            job = job_queue.get()
            if job is None:
                try:
                    conn.sendall(b"QUIT\n")
                except OSError:
                    pass
                break

            t_job0 = time.perf_counter()
            out_str = str(job.output_base) if job.output_base is not None else "NONE"
            patch_str = (
                ",".join(f"{sp}:{a}:{v}" for sp, a, v in job.mem_patches)
                if job.mem_patches
                else "NONE"
            )
            hud_hdr = f"{job.tag} | {job.savestate_path.stem}"
            cmd_line = (
                f"JOB\t{job.savestate_path}\t{out_str}\t{job.num_frames}\t"
                f"{patch_str}\t{job.warmup_frames}\t{hud_hdr}\n"
            )
            conn.sendall(cmd_line.encode("utf-8"))

            ram_hist: deque[np.ndarray] = deque(maxlen=K)
            act_hist: deque[int] = deque(maxlen=max(1, K - 1))
            noise_ctrl = StickyNoiseController(
                policy.action_values,
                noise_prob=job.noise_prob,
                sticky_min=job.sticky_min,
                sticky_max=job.sticky_max,
                seed=job.seed,
                action_probs=action_probs,
            )
            title_tapper = TitleScreenStartTapper(seed=job.seed ^ 0x5A5A)

            frames_seen = 0
            noise_frames = 0
            ok = False
            err_msg = ""

            while True:
                msg = _recv_line(conn, buf)
                if msg is None:
                    err_msg = "disconnected"
                    break
                if msg == "DONE":
                    ok = True
                    break
                if msg.startswith("ERR\t"):
                    err_msg = msg
                    break
                if msg != "RAM":
                    err_msg = f"unexpected:{msg}"
                    break

                raw_ram = _recv_n_from_buf(conn, buf, 2048)
                if raw_ram is None:
                    err_msg = "truncated_ram"
                    break

                ram_full = np.frombuffer(raw_ram, dtype=np.uint8)
                ram_kept = ram_full[kept_idx]
                if not ram_hist:
                    for _ in range(K):
                        ram_hist.append(ram_kept)
                    for _ in range(max(0, K - 1)):
                        act_hist.append(noop_idx)
                else:
                    ram_hist.append(ram_kept)

                ram_win = np.stack(list(ram_hist), axis=0)[None, :, :]  # (1, K, N_addr)
                prev_a = (
                    np.asarray(list(act_hist), dtype=np.int64)[None, :]
                    if (use_prev_actions and K > 1)
                    else None
                )

                with policy_lock:
                    ram_t = torch.from_numpy(ram_win).to(device)
                    prev_t = torch.from_numpy(prev_a).to(device) if prev_a is not None else None
                    act_idx_t, _, prob_t = policy.model.sample_action(
                        ram_t,
                        prev_t,
                        temperature=job.temperature,
                        greedy=job.greedy,
                    )
                    pol_idx = int(act_idx_t.item())
                    pol_prob = float(prob_t.item())

                chosen_idx, chosen_byte, is_noise = noise_ctrl.step(pol_idx)
                if not allow_midgame_start:
                    chosen_byte = mask_non_start_screen_start_button(
                        chosen_byte, ram_full, is_smb1=is_smb1
                    )
                chosen_byte, is_title_start = title_tapper.step(
                    chosen_byte, ram_full, is_smb1=is_smb1
                )
                if chosen_byte != policy.action_values[chosen_idx] and chosen_byte in byte_to_idx:
                    chosen_idx = byte_to_idx[chosen_byte]
                if K > 1:
                    act_hist.append(chosen_idx)
                frames_seen += 1
                if is_noise:
                    noise_frames += 1

                mode_lbl = "TITLE_START" if is_title_start else ("NOISE" if is_noise else f"BC({pol_prob*100:.0f}%)")
                hud_txt = f"{mode_lbl}: {format_mesen_action_byte(chosen_byte)}"
                conn.sendall(f"{chosen_byte}\t{hud_txt}\n".encode("utf-8"))

            dt = time.perf_counter() - t_job0
            with results_lock:
                results.append(
                    {
                        "job_id": job.job_id,
                        "tag": job.tag,
                        "ok": ok,
                        "error": err_msg,
                        "frames": frames_seen,
                        "noise_frac": noise_frames / max(frames_seen, 1),
                        "elapsed_s": round(dt, 2),
                        "fps": round(frames_seen / max(dt, 1e-6), 1),
                        "output_base": str(job.output_base) if job.output_base else None,
                    }
                )
            if not ok and err_msg == "disconnected":
                break
        conn.close()
    except Exception as exc:
        console.print(f"[red]Worker {worker_id} error: {exc}[/red]")
    finally:
        server.close()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.terminate()
            proc.wait(timeout=5)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Headless savestate forking + counterfactual RAM fuzzing + live BC policy viewer."
    )
    parser.add_argument("--bc-checkpoint", type=str, required=True, help="Trained RAMBCPolicy checkpoint dir or .pt.")
    parser.add_argument("--source-raw-dir", type=str, default=str(DEFAULT_SOURCE_RAW_DIR),
                        help="Directory containing *_states/frame_*.mss savestates (default: data/raw).")
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_OUTPUT_DIR),
                        help="Output directory for new raw recordings (default: data/smb1/raw/forked_bc).")
    parser.add_argument("--rom", type=str, default=str(DEFAULT_ROM_PATH))
    parser.add_argument("--mesen-bin", type=str, default=str(DEFAULT_MESEN_BIN))
    parser.add_argument("--watch", action="store_true",
                        help="Launch Mesen GUI at 60 FPS with live HUD overlay (disables recording unless --record-in-watch).")
    parser.add_argument("--record-in-watch", action="store_true",
                        help="Also record raw files while running in --watch mode.")
    parser.add_argument("--fuzz-preset", type=str, choices=("none", "smb1_mechanics"), default="smb1_mechanics",
                        help="Counterfactual RAM fuzzing profile (default: smb1_mechanics).")
    parser.add_argument("--ram-patch", action="append", default=[],
                        help="Extra manual RAM patch(es) ADDR=VAL (e.g. --ram-patch 0x075A=0).")
    parser.add_argument("--num-states", type=int, default=20, help="Number of savestates to sample (default: 20).")
    parser.add_argument("--branches-per-state", type=int, default=2,
                        help="Counterfactual branches per savestate (default: 2).")
    parser.add_argument("--fork-frames", type=int, default=1000,
                        help="Recorded rollout length in frames per fork (default: 1000 = 16.7s).")
    parser.add_argument("--warmup-frames", type=int, default=30,
                        help="Unrecorded warmup frames after applying RAM/PPU patches so HUD & timers sync cleanly (default: 30).")
    parser.add_argument("--surprise-ratio", type=float, default=0.65,
                        help="Fraction of savestates drawn proportional to game-agnostic upcoming rare-byte surprise (default: 0.65).")
    parser.add_argument("--surprise-lookahead", type=int, default=300,
                        help="Upcoming window (frames) used to score savestate rare-event surprise (default: 300 = 5s).")
    parser.add_argument("--noise-prob", type=float, default=0.20,
                        help="Target fraction of sticky-noise frames (default: 0.20; use 0.0 in --watch to see pure BC).")
    parser.add_argument("--sticky-min", type=int, default=6)
    parser.add_argument("--sticky-max", type=int, default=28)
    parser.add_argument("--allow-midgame-start", action="store_true",
                        help="Allow START button presses outside the title/start screen (default: False).")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--greedy", action="store_true", help="Use argmax BC actions instead of sampling.")
    parser.add_argument("--workers", type=int, default=4, help="Parallel headless Mesen workers (default: 4).")
    parser.add_argument("--timeout", type=int, default=3600, help="Per-worker Mesen --testRunner timeout in seconds.")
    parser.add_argument("--render-gif", type=str, default=None,
                        help="Optional path to save an animated preview GIF of the first recorded fork.")
    parser.add_argument("--device", type=str, choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) or args.device == "cuda" else "cpu")

    mesen_bin = Path(args.mesen_bin).resolve()
    rom_path = Path(args.rom).resolve()
    src_raw = Path(args.source_raw_dir).resolve()
    if not mesen_bin.is_file():
        raise FileNotFoundError(f"Mesen binary not found: {mesen_bin}")
    if not rom_path.is_file():
        raise FileNotFoundError(f"ROM file not found: {rom_path}")

    policy = load_bc_policy(args.bc_checkpoint, device=device)
    ckpt_meta = torch.load(policy.checkpoint_path, map_location="cpu", weights_only=False)
    hist_raw = ckpt_meta.get("action_histogram")
    action_probs = build_noise_action_probs(
        policy.action_values,
        np.asarray(hist_raw, dtype=np.float64) if hist_raw is not None else None,
    )

    console.print(
        f"Loaded BC policy from {policy.checkpoint_path} (step={policy.step}, "
        f"ctx={policy.context_frames}, actions={len(policy.action_values)}, device={device})"
    )

    all_states = discover_savestates(src_raw)
    if not all_states:
        raise FileNotFoundError(f"No .mss savestates found under {src_raw}")
    console.print(f"Discovered {len(all_states):,} savestates under {src_raw}")

    record_output = (not args.watch) or args.record_in_watch
    out_dir = Path(args.output_dir).resolve() if record_output else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        # Copy palette file if present in source raw dir so normalize_raw_dataset.py is self-contained
        pal_src = src_raw / "smb1_palette.pal"
        pal_dst = out_dir / "smb1_palette.pal"
        if pal_src.is_file() and not pal_dst.is_file():
            shutil.copy2(pal_src, pal_dst)

    extra_patches = parse_ram_patch_arg(args.ram_patch)
    jobs = build_fork_jobs(
        all_states=all_states,
        output_dir=out_dir,
        num_states=args.num_states,
        branches_per_state=1 if args.watch and args.branches_per_state == 2 else args.branches_per_state,
        fork_frames=args.fork_frames,
        warmup_frames=args.warmup_frames,
        fuzz_preset=args.fuzz_preset,
        surprise_ratio=args.surprise_ratio,
        surprise_lookahead=args.surprise_lookahead,
        surprise_cache_path=src_raw / ".savestate_surprise_cache.json",
        extra_patches=extra_patches,
        noise_prob=args.noise_prob,
        sticky_min=args.sticky_min,
        sticky_max=args.sticky_max,
        temperature=args.temperature,
        greedy=args.greedy,
        seed=args.seed,
    )

    n_workers = 1 if args.watch else max(1, min(int(args.workers), len(jobs)))
    console.print(
        f"Launching {n_workers} Mesen {'GUI (--watch)' if args.watch else 'headless (--testRunner)'} worker(s) "
        f"for {len(jobs)} fork(s) -> {out_dir or '(no recording)'}"
    )

    job_q: queue.Queue[ForkJob | None] = queue.Queue()
    for j in jobs:
        job_q.put(j)
    for _ in range(n_workers):
        job_q.put(None)

    results: list[dict[str, Any]] = []
    results_lock = threading.Lock()
    use_prev_actions = bool(ckpt_meta.get("use_prev_actions", False))
    policy_lock = threading.Lock()

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="mesen_bc_bridge_") as tmp_s:
        tmp_dir = Path(tmp_s)
        threads: list[threading.Thread] = []
        for wid in range(n_workers):
            th = threading.Thread(
                target=_worker_loop,
                args=(wid,),
                kwargs={
                    "job_queue": job_q,
                    "results": results,
                    "results_lock": results_lock,
                    "policy": policy,
                    "policy_lock": policy_lock,
                    "use_prev_actions": use_prev_actions,
                    "action_probs": action_probs,
                    "allow_midgame_start": bool(args.allow_midgame_start),
                    "is_smb1": args.fuzz_preset == "smb1_mechanics" or "mario" in rom_path.name.lower(),
                    "device": device,
                    "mesen_bin": mesen_bin,
                    "rom_path": rom_path,
                    "watch": args.watch,
                    "timeout_s": args.timeout,
                    "tmp_dir": tmp_dir,
                },
                daemon=True,
            )
            th.start()
            threads.append(th)
        for th in threads:
            th.join()

    elapsed = time.perf_counter() - t0
    ok_res = [r for r in results if r["ok"]]
    total_frames = sum(r["frames"] for r in ok_res)
    agg_fps = total_frames / max(elapsed, 1e-6)
    console.print(
        f"\n[bold green]Completed {len(ok_res)}/{len(jobs)} forks[/bold green] "
        f"({total_frames:,} frames in {elapsed:.1f}s -> [bold]{agg_fps:.1f} aggregate FPS[/bold])"
    )
    if out_dir is not None:
        manifest_path = out_dir / f"fork_manifest_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        manifest_path.write_text(json.dumps({"args": vars(args), "results": results}, indent=2))
        console.print(f"Saved manifest -> {manifest_path}")

    if args.render_gif and ok_res:
        first_base = next((r["output_base"] for r in ok_res if r["output_base"]), None)
        if first_base is not None:
            gif_out = render_recording_gif(Path(first_base), Path(args.render_gif).resolve())
            console.print(f"Rendered preview GIF -> {gif_out}")


if __name__ == "__main__":
    main()
