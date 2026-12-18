#!/usr/bin/env python3
"""Pre-encode causal RAMWorldModel state_tokens for every episode into data/ram_tokens.

For each episode of length ``T`` in ``data/ram/`` (or ``data/normalized/``),
computes ``state_tokens`` with shape ``(T, num_state_tokens, state_dim)`` in
float16 where ``state_tokens[t]`` (for ``t >= 1``) is the causal RAMWorldModel
belief state for frame ``t`` produced by transition ``(ram[t-1], action[t])``
with a sliding causal history window matching training (``context_frames``).
``state_tokens[0]`` is zero-filled.

This aligns 1-to-1 with ``data/latents/*.npz`` frame indices for training
RAM-conditioned ``VideoLatentDiTDecoderOnly`` without keeping the RAM model on
GPU during video training.

Usage:
    uv run python scripts/collect/encode_ram_tokens.py \
        --ram-checkpoint checkpoints/ram_world_model_20261215_035914/best.pt
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.eval.eval_ram_world_model import load_ram_world_model
from src.eval.world_model_rollout import resolve_world_model_checkpoint
from src.path_utils import serialize_project_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pre-encode RAMWorldModel state_tokens per episode.")
    parser.add_argument(
        "--ram-checkpoint",
        type=str,
        required=True,
        help="Path to RAMWorldModel checkpoint directory or .pt file.",
    )
    parser.add_argument("--best", action="store_true", help="Prefer best.pt if checkpoint is a directory.")
    parser.add_argument("--data-dir", type=str, default=None, help="Source RAM dir (default: data/ram if present else data/normalized).")
    parser.add_argument("--output-dir", type=str, default="data/ram_tokens")
    parser.add_argument("--batch-windows", type=int, default=128, help="Number of sliding windows per GPU batch.")
    parser.add_argument("--device", type=str, choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def _default_source_dir() -> Path:
    ram_dir = PROJECT_ROOT / "data" / "ram"
    if ram_dir.is_dir() and (ram_dir / "ram_addresses.json").is_file():
        return ram_dir
    return PROJECT_ROOT / "data" / "normalized"


@torch.inference_mode()
def encode_episode_ram_tokens(
    model: torch.nn.Module,
    *,
    ram: np.ndarray,
    actions: np.ndarray,
    context_frames: int,
    batch_windows: int,
    device: torch.device,
    autocast_ctx,
) -> np.ndarray:
    """Encode one episode ``ram: (T, N_addr), actions: (T,)`` -> ``(T, S, D)`` float16."""
    total_frames = int(ram.shape[0])
    num_tokens = int(model.num_state_tokens)  # type: ignore[union-attr]
    state_dim = int(model.state_dim)  # type: ignore[union-attr]
    out = np.zeros((total_frames, num_tokens, state_dim), dtype=np.float16)
    n_trans = total_frames - 1
    if n_trans <= 0:
        return out

    ctx = max(2, int(context_frames))
    stride = max(1, ctx // 2)

    # First window covers transitions [0 : min(ctx, n_trans)]
    first_end = min(ctx, n_trans)
    ram_t = torch.from_numpy(ram[:first_end]).unsqueeze(0).to(device)
    act_t = torch.from_numpy(actions[1 : first_end + 1].astype(np.int64)).unsqueeze(0).to(device)
    with autocast_ctx():
        first_out = model(ram_t, act_t).state_tokens[0]
    out[1 : first_end + 1] = first_out.to(dtype=torch.float16).cpu().numpy()

    if first_end >= n_trans:
        return out

    # Collect remaining fixed-length (ctx) sliding windows so we can batch them on GPU.
    windows: list[tuple[int, int, int]] = []  # (win_start, win_end, write_from)
    written = first_end
    while written < n_trans:
        win_end = min(n_trans, written + stride)
        win_start = max(0, win_end - ctx)
        windows.append((win_start, win_end, written))
        written = win_end

    # Group by window length (all full windows have length == ctx; only rare tiny files differ)
    full_windows = [w for w in windows if (w[1] - w[0]) == ctx]
    short_windows = [w for w in windows if (w[1] - w[0]) != ctx]

    for b_start in range(0, len(full_windows), max(1, batch_windows)):
        batch_specs = full_windows[b_start : b_start + batch_windows]
        ram_batch = np.stack([ram[ws:we] for ws, we, _ in batch_specs], axis=0)
        act_batch = np.stack([actions[ws + 1 : we + 1] for ws, we, _ in batch_specs], axis=0)
        ram_b = torch.from_numpy(ram_batch).to(device, non_blocking=True)
        act_b = torch.from_numpy(act_batch.astype(np.int64)).to(device, non_blocking=True)
        with autocast_ctx():
            st_b = model(ram_b, act_b).state_tokens.to(dtype=torch.float16).cpu().numpy()
        for idx, (ws, we, wf) in enumerate(batch_specs):
            out[wf + 1 : we + 1] = st_b[idx, wf - ws :]

    for ws, we, wf in short_windows:
        ram_s = torch.from_numpy(ram[ws:we]).unsqueeze(0).to(device)
        act_s = torch.from_numpy(actions[ws + 1 : we + 1].astype(np.int64)).unsqueeze(0).to(device)
        with autocast_ctx():
            st_s = model(ram_s, act_s).state_tokens[0].to(dtype=torch.float16).cpu().numpy()
        out[wf + 1 : we + 1] = st_s[wf - ws :]

    return out


def main() -> None:
    args = parse_args()
    device = torch.device(
        "cuda" if (args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())) else "cpu"
    )
    if device.type == "cuda":
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        autocast_ctx = lambda: torch.autocast(device_type="cuda", dtype=amp_dtype)
    else:
        from contextlib import nullcontext
        autocast_ctx = nullcontext

    src_dir = Path(args.data_dir).resolve() if args.data_dir else _default_source_dir().resolve()
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = resolve_world_model_checkpoint(args.ram_checkpoint, prefer_best=args.best)
    model, mc, step, _ = load_ram_world_model(
        ckpt_path,
        norm_dir=src_dir,
        device=device,
        prefer_best=args.best,
        compile_model=False,
    )
    ctx = int(mc.get("context_frames", 64))
    npz_files = sorted(src_dir.glob("*.npz"))
    if not npz_files:
        raise SystemExit(f"No .npz files found in {src_dir}")

    print(
        f"Encoding RAM state_tokens for {len(npz_files)} episodes using {ckpt_path.name} "
        f"(step={step}, ctx={ctx}, tokens={model.num_state_tokens}x{model.state_dim}) -> {out_dir}"
    )
    t0 = time.perf_counter()
    total_frames = 0
    total_bytes = 0
    skipped = 0

    for idx, src_path in enumerate(npz_files, start=1):
        dst_path = out_dir / src_path.name
        if dst_path.is_file() and not args.overwrite:
            skipped += 1
            total_bytes += dst_path.stat().st_size
            continue
        with np.load(src_path) as npz:
            ram = np.asarray(npz["ram"], dtype=np.uint8)
            actions = np.asarray(npz["actions"], dtype=np.uint8)
        tokens = encode_episode_ram_tokens(
            model,
            ram=ram,
            actions=actions,
            context_frames=ctx,
            batch_windows=args.batch_windows,
            device=device,
            autocast_ctx=autocast_ctx,
        )
        tmp_dst = dst_path.with_name(f".{dst_path.stem}.tmp.npz")
        np.savez(tmp_dst, state_tokens=tokens)
        tmp_dst.replace(dst_path)
        total_frames += int(tokens.shape[0])
        total_bytes += dst_path.stat().st_size
        if idx == len(npz_files) or idx % 20 == 0:
            elapsed = time.perf_counter() - t0
            print(
                f"  [{idx}/{len(npz_files)}] {total_frames:,} frames encoded "
                f"({total_bytes / 1e9:.2f} GB, {elapsed:.1f}s)",
                flush=True,
            )

    meta = {
        "ram_world_model_checkpoint": serialize_project_path(ckpt_path, project_root=PROJECT_ROOT),
        "ram_world_model_step": step,
        "source_ram_dir": serialize_project_path(src_dir, project_root=PROJECT_ROOT),
        "context_frames": ctx,
        "num_ram_tokens": int(model.num_state_tokens),
        "ram_state_dim": int(model.state_dim),
        "dtype": "float16",
        "num_episodes": len(npz_files),
    }
    (out_dir / "ram_tokens_config.json").write_text(json.dumps(meta, indent=2))
    print(
        f"Done in {time.perf_counter() - t0:.1f}s ({skipped} skipped) | "
        f"total size={total_bytes / 1e9:.2f} GB | wrote ram_tokens_config.json"
    )


if __name__ == "__main__":
    main()
