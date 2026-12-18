#!/usr/bin/env python3
"""Train a fast, game-agnostic NES RAM Behavioral Cloning (BC) policy.

Reads compact ``data/ram/*.npz`` (43 MB, loads in ~5s) and trains ``RAMBCPolicy``
to imitate human actions ``(ram[t-K+1 .. t], a[t-K+1 .. t-1]) -> a[t]`` for
noisy-BC savestate forking in headless Mesen.

Usage:
    uv run python scripts/train/bc_policy.py --run-name bc_policy_smb1 --max-steps 15000
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from rich.console import Console
import torch
from torch.nn import functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.bc_policy import RAMBCPolicy
from src.training.trainer_common import (
    build_warmup_cosine_scheduler,
    configure_cuda_runtime,
    make_output_dir,
)
from src.training.training_utils import save_json

console = Console()


def _default_ram_dir() -> str:
    cand = PROJECT_ROOT / "data" / "ram"
    if cand.is_dir() and (cand / "ram_addresses.json").is_file():
        return "data/ram"
    return "data/normalized"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a fast NES RAM Behavioral Cloning policy.")
    parser.add_argument("--data-dir", type=str, default=None, help="RAM dir (default: data/ram).")
    parser.add_argument("--run-name", type=str, default="bc_policy_smb1")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--context-frames", type=int, default=4)
    parser.add_argument("--embed-dim", type=int, default=4)
    parser.add_argument("--frame-dim", type=int, default=256)
    parser.add_argument("--d-hidden", type=int, default=512)
    parser.add_argument("--num-blocks", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--use-prev-actions", action="store_true",
                        help="Condition on previous actions (default: False to prevent copy-a_{t-1} lockup).")
    parser.add_argument("--change-boost", type=float, default=3.0,
                        help="Extra loss weight on frames where the player changes buttons (default: 3.0).")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-steps", type=int, default=15000)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--val-episodes", type=int, default=8, help="Number of whole episodes held out for validation.")
    parser.add_argument("--eval-interval", type=int, default=1500)
    parser.add_argument("--log-interval", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, choices=["auto", "cpu", "cuda"], default="auto")
    return parser.parse_args()


def _resolve_device(choice: str) -> torch.device:
    if choice == "cpu":
        return torch.device("cpu")
    if choice == "cuda":
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class _InMemoryRamPool:
    """Fast vectorized sampler over in-RAM episodes for BC training/eval."""

    def __init__(self, rams: list[np.ndarray], actions: list[np.ndarray], context_frames: int) -> None:
        self.rams = rams
        self.actions = actions
        self.K = int(context_frames)
        self.valid_counts = np.array([max(0, r.shape[0] - self.K) for r in rams], dtype=np.int64)
        self.total = int(self.valid_counts.sum())
        if self.total <= 0:
            raise ValueError("No valid BC samples available")
        self.ep_probs = self.valid_counts / float(self.total)

    def sample_batch(
        self,
        batch_size: int,
        rng: np.random.Generator,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ep_ids = rng.choice(len(self.rams), size=batch_size, p=self.ep_probs)
        K = self.K
        n_addr = self.rams[0].shape[1]
        ram_buf = np.empty((batch_size, K, n_addr), dtype=np.uint8)
        prev_buf = np.empty((batch_size, max(0, K - 1)), dtype=np.int64)
        tgt_buf = np.empty((batch_size,), dtype=np.int64)
        for i, eid in enumerate(ep_ids):
            r = self.rams[eid]
            a = self.actions[eid]
            # Predict a[t] from ram[t-K .. t-1] and a[t-K+1 .. t-1]
            # Reminder: a[t] is the controller byte that produced ram[t] from ram[t-1].
            t = int(rng.integers(K, r.shape[0]))
            ram_buf[i] = r[t - K : t]
            if K > 1:
                prev_buf[i] = a[t - K + 1 : t]
            tgt_buf[i] = int(a[t])
        return (
            torch.from_numpy(ram_buf).to(device, non_blocking=True),
            torch.from_numpy(prev_buf).to(device, non_blocking=True),
            torch.from_numpy(tgt_buf).to(device, non_blocking=True),
        )


@torch.inference_mode()
def evaluate_policy(
    model: RAMBCPolicy,
    pool: _InMemoryRamPool,
    *,
    device: torch.device,
    autocast_ctx,
    use_prev_actions: bool = False,
    num_batches: int = 32,
    batch_size: int = 256,
    seed: int = 1234,
) -> dict[str, float]:
    model.eval()
    rng = np.random.default_rng(seed)
    losses: list[float] = []
    top1_hits = 0
    top3_hits = 0
    chg_hits = 0
    chg_total = 0
    total = 0

    for _ in range(num_batches):
        ram_w, prev_a, tgt_a = pool.sample_batch(batch_size, rng, device)
        with autocast_ctx():
            logits = model(ram_w, prev_a if (use_prev_actions and model.context_frames > 1) else None)
            loss = F.cross_entropy(logits.float(), tgt_a)
        losses.append(float(loss.item()))
        pred1 = logits.argmax(dim=-1)
        top1_hits += int((pred1 == tgt_a).sum().item())
        k_top = min(3, logits.shape[-1])
        top3 = logits.topk(k_top, dim=-1).indices
        top3_hits += int((top3 == tgt_a.unsqueeze(1)).any(dim=1).sum().item())
        if prev_a.shape[1] > 0:
            changed = tgt_a != prev_a[:, -1]
            chg_hits += int(((pred1 == tgt_a) & changed).sum().item())
            chg_total += int(changed.sum().item())
        total += int(tgt_a.shape[0])

    model.train()
    return {
        "val_loss": float(np.mean(losses)),
        "val_top1": top1_hits / max(total, 1),
        "val_top3": top3_hits / max(total, 1),
        "val_change_top1": chg_hits / max(chg_total, 1),
    }


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = _resolve_device(args.device)
    if device.type == "cuda":
        configure_cuda_runtime()
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        autocast_ctx = lambda: torch.autocast(device_type="cuda", dtype=amp_dtype)
    else:
        from contextlib import nullcontext
        autocast_ctx = nullcontext

    data_dir = Path(args.data_dir or _default_ram_dir()).resolve()
    ram_meta = json.loads((data_dir / "ram_addresses.json").read_text())
    actions_meta = json.loads((data_dir / "actions.json").read_text())
    values_per_address: list[list[int]] = ram_meta["values_per_address"]
    kept_addresses: list[int] = [int(a) for a in ram_meta["kept_addresses"]]
    num_actions = int(actions_meta["num_actions"])
    action_values_raw = actions_meta.get("reduced_to_original_value")
    action_values = (
        [int(v) for v in action_values_raw]
        if isinstance(action_values_raw, list) and len(action_values_raw) == num_actions
        else list(range(num_actions))
    )

    ep_files = sorted(data_dir.glob("*.npz"))
    if not ep_files:
        raise FileNotFoundError(f"No .npz files found in {data_dir}")

    t_load0 = time.perf_counter()
    rams_all: list[np.ndarray] = []
    acts_all: list[np.ndarray] = []
    for p in ep_files:
        with np.load(p) as z:
            rams_all.append(np.asarray(z["ram"], dtype=np.uint8))
            a = np.asarray(z["actions"], dtype=np.int64)
            acts_all.append(a[:, 0] if a.ndim == 2 else a)
    console.print(
        f"Loaded {len(ep_files)} episodes ({sum(r.shape[0] for r in rams_all):,} frames) "
        f"in {time.perf_counter() - t_load0:.1f}s from {data_dir}"
    )

    # Hold out WHOLE episodes for honest generalization eval!
    rng_split = np.random.default_rng(args.seed)
    order = rng_split.permutation(len(ep_files))
    n_val = min(max(1, int(args.val_episodes)), max(1, len(ep_files) // 5))
    val_ids = set(order[:n_val].tolist())
    train_rams = [rams_all[i] for i in range(len(ep_files)) if i not in val_ids]
    train_acts = [acts_all[i] for i in range(len(ep_files)) if i not in val_ids]
    val_rams = [rams_all[i] for i in range(len(ep_files)) if i in val_ids]
    val_acts = [acts_all[i] for i in range(len(ep_files)) if i in val_ids]

    train_pool = _InMemoryRamPool(train_rams, train_acts, args.context_frames)
    val_pool = _InMemoryRamPool(val_rams, val_acts, args.context_frames)

    # Record empirical action histogram for realistic noise sampling later.
    action_hist = np.zeros(num_actions, dtype=np.int64)
    for a in train_acts:
        action_hist += np.bincount(a, minlength=num_actions)[:num_actions]

    model = RAMBCPolicy(
        values_per_address=values_per_address,
        num_actions=num_actions,
        action_values=action_values,
        context_frames=args.context_frames,
        embed_dim=args.embed_dim,
        frame_dim=args.frame_dim,
        d_hidden=args.d_hidden,
        num_blocks=args.num_blocks,
        dropout=args.dropout,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    console.print(
        f"RAMBCPolicy | {n_params:,} params | ctx={args.context_frames} | "
        f"train={len(train_rams)} eps ({train_pool.total:,} samples) | val={len(val_rams)} eps (whole-episode holdout)"
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = build_warmup_cosine_scheduler(
        optimizer, max_steps=args.max_steps, warmup_steps=args.warmup_steps
    )

    output_dir = make_output_dir(
        project_root=PROJECT_ROOT,
        output_dir=args.output_dir,
        resume_from=None,
        run_name=args.run_name,
        default_prefix="bc_policy",
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    save_json(
        output_dir / "config.json",
        {
            "model_name": "ram_bc_policy",
            "model_config": model.export_config(),
            "training": vars(args),
            "val_episodes": [ep_files[i].name for i in sorted(val_ids)],
        },
        indent=2,
    )

    rng_train = np.random.default_rng(args.seed + 1)
    best_val_loss = float("inf")
    metrics: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    model.train()

    for step in range(args.max_steps):
        ram_w, prev_a, tgt_a = train_pool.sample_batch(args.batch_size, rng_train, device)
        use_prev = prev_a if (args.use_prev_actions and args.context_frames > 1) else None
        with autocast_ctx():
            logits = model(ram_w, use_prev)
            per_ex = F.cross_entropy(logits.float(), tgt_a, reduction="none")
            if args.change_boost > 0.0 and prev_a.shape[1] > 0:
                changed = (tgt_a != prev_a[:, -1]).float()
                w = 1.0 + float(args.change_boost) * changed
                loss = (per_ex * (w / w.mean().clamp_min(1e-6))).mean()
            else:
                loss = per_ex.mean()

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        optimizer.step()
        scheduler.step()

        if step == 0 or (step + 1) % args.log_interval == 0 or step == args.max_steps - 1:
            sps = (step + 1) / max(time.perf_counter() - t0, 1e-6)
            console.print(
                f"step {step+1:05d}/{args.max_steps} | loss={loss.item():.4f} | "
                f"lr={scheduler.get_last_lr()[0]:.2e} | {sps:.1f} steps/s"
            )

        if (step + 1) % args.eval_interval == 0 or step == args.max_steps - 1:
            val_m = evaluate_policy(
                model,
                val_pool,
                device=device,
                autocast_ctx=autocast_ctx,
                use_prev_actions=args.use_prev_actions,
            )
            is_best = val_m["val_loss"] < best_val_loss
            if is_best:
                best_val_loss = val_m["val_loss"]
            entry = {"step": step, **val_m, "elapsed_s": round(time.perf_counter() - t0, 1)}
            metrics.append(entry)
            console.print(
                f"[bold]eval step={step+1:05d}[/bold] val_loss={val_m['val_loss']:.4f} "
                f"top1={val_m['val_top1']*100:.2f}% top3={val_m['val_top3']*100:.2f}% "
                f"action_change_top1={val_m['val_change_top1']*100:.2f}%"
                + (" [green]| saved best[/green]" if is_best else "")
            )
            payload = {
                "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "model_config": model.export_config(),
                "values_per_address": values_per_address,
                "kept_addresses": kept_addresses,
                "action_histogram": action_hist.tolist(),
                "use_prev_actions": bool(args.use_prev_actions),
                "step": step,
                "best_val_loss": best_val_loss,
                "metrics": metrics,
            }
            torch.save(payload, output_dir / "latest.pt")
            if is_best:
                torch.save(payload, output_dir / "best.pt")

    save_json(output_dir / "metrics.json", metrics, indent=2)
    console.print(f"Done in {time.perf_counter() - t0:.1f}s. Best val_loss={best_val_loss:.4f} -> {output_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
