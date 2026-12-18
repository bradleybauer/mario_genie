#!/usr/bin/env python3
"""Train the standalone causal autoregressive NES RAM World Model.

Loads only ``ram`` and ``actions`` from ``data/normalized`` (fast, <4 GB RAM),
supervises all ``T`` transitions ``(ram_t, action_{t+1}) -> ram_{t+1}`` in a
single parallel causal FlashAttention pass, and optionally applies scheduled
sampling so the model learns to stay stable during long open-loop rollouts.

Usage:
    # Fast local / single-GPU experiment
    uv run python scripts/train/ram_world_model.py --max-steps 20000 --compile

    # Multi-GPU Vast.ai training
    CUDA_VISIBLE_DEVICES=0,1 uv run accelerate launch --multi_gpu --num_processes 2 \
      --num_machines 1 --mixed_precision bf16 --dynamo_backend inductor \
      scripts/train/ram_world_model.py --max-steps 100000 --batch-size 32
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from accelerate import Accelerator
from accelerate.utils import set_seed
from rich.console import Console
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.normalized_dataset import NormalizedSequenceDataset
from src.models.ram_world_model import RAMWorldModel, build_semantic_column_indices
from src.plot_style import apply_plot_style
from src.system_info import collect_system_info, print_system_info
from src.training.trainer_common import (
    add_optimizer_args,
    build_optimizer,
    build_trainer_config,
    build_warmup_cosine_scheduler,
    configure_cuda_runtime,
    gpu_stats,
    is_periodic_event_due,
    make_output_dir,
    preview_path,
    should_log_step,
)
from src.training.training_utils import (
    ThroughputTracker,
    advance_progress,
    build_eval_loader,
    build_progress,
    build_replacement_train_loader,
    create_accelerator_runtime,
    get_model_state_dict,
    infinite_batches,
    load_model_state_dict,
    save_json,
    save_metrics_json,
    split_train_eval_dataset,
    unwrap_model,
)

apply_plot_style()
console = Console()


def _default_ram_data_dir() -> str:
    ram_dir = PROJECT_ROOT / "data" / "ram"
    if ram_dir.is_dir() and (ram_dir / "ram_addresses.json").is_file():
        return "data/ram"
    return "data/normalized"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a standalone causal NES RAM World Model.")
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="RAM dataset directory (defaults to data/ram if present, else data/normalized).",
    )
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)

    parser.add_argument("--context-frames", type=int, default=64, help="Training clip transition length.")
    parser.add_argument(
        "--train-rollout-frames",
        type=int,
        default=1,
        help=(
            "Closed-loop KV-cached rollout frames per training step (>=1). "
            "Values > 1 run parallel teacher-forced prefix + K-step self-fed rollout in one forward pass."
        ),
    )
    parser.add_argument(
        "--rollout-loss-weight",
        type=float,
        default=1.0,
        help="Weight on the K-step open-loop rollout loss when --train-rollout-frames > 1.",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=min(os.cpu_count() or 1, 12))

    parser.add_argument("--max-steps", type=int, required=True)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    add_optimizer_args(parser)
    parser.add_argument("--warmup-steps", type=int, default=1000)
    parser.add_argument("--grad-clip", type=float, default=1.0)

    parser.add_argument("--d-model", type=int, default=384)
    parser.add_argument("--num-layers", type=int, default=6)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--mlp-ratio", type=float, default=4.0)
    parser.add_argument("--embed-dim", type=int, default=8)
    parser.add_argument("--disable-binary-bits", action="store_true")
    parser.add_argument("--action-dim", type=int, default=40)
    parser.add_argument("--num-state-tokens", type=int, default=4)
    parser.add_argument("--state-dim", type=int, default=128)
    parser.add_argument("--head-dim", type=int, default=192)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--stay-gate-init-bias", type=float, default=3.0)

    parser.add_argument("--focal-gamma", type=float, default=1.0)
    parser.add_argument(
        "--change-boost",
        type=float,
        default=5.0,
        help="Extra loss weight on bytes that change from frame t to t+1 (mean-normalized).",
    )
    parser.add_argument(
        "--scheduled-sampling-prob",
        type=float,
        default=0.25,
        help="Probability of replacing half of input frames with detached model predictions after warmup.",
    )
    parser.add_argument(
        "--scheduled-sampling-start-step",
        type=int,
        default=2000,
        help="Step to begin scheduled sampling for rollout robustness.",
    )

    parser.add_argument("--eval-samples", type=int, default=256)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--eval-rollout-frames", type=int, default=60)
    parser.add_argument("--eval-rollout-samples", type=int, default=16)
    parser.add_argument("--log-interval", type=int, default=50)
    parser.add_argument("--eval-interval", type=int, default=1000)
    parser.add_argument("--checkpoint-interval", type=int, default=1000)

    parser.add_argument("--mixed-precision", type=str, default="bf16", choices=["no", "fp16", "bf16"])
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume-from", type=str, default=None)
    args = parser.parse_args()
    if args.context_frames < 2:
        parser.error("--context-frames must be >= 2")
    if args.train_rollout_frames < 1:
        parser.error("--train-rollout-frames must be >= 1")
    if args.rollout_loss_weight < 0.0:
        parser.error("--rollout-loss-weight must be >= 0")
    return args


def save_training_state(
    path: Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: LambdaLR,
    model_config: dict[str, Any],
    step: int,
    best_eval: float,
    metrics: list[dict[str, Any]],
    accelerator: Accelerator | None = None,
) -> None:
    torch.save(
        {
            "model": get_model_state_dict(model, accelerator=accelerator),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "model_config": model_config,
            "step": step,
            "best_eval": best_eval,
            "metrics": metrics,
        },
        path,
    )


def save_ram_rollout_preview(
    path: Path,
    *,
    gt_ram: np.ndarray,
    pred_ram: np.ndarray,
    title: str = "",
) -> None:
    """Save a 3-panel visual comparison (GT / Pred / Error) over rollout frames."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), constrained_layout=True)
    im0 = axes[0].imshow(gt_ram.T, origin="lower", aspect="auto", cmap="viridis", vmin=0, vmax=255)
    axes[0].set_title(f"{title} Target RAM" if title else "Target RAM")
    axes[0].set_ylabel("Address")
    fig.colorbar(im0, ax=axes[0], fraction=0.02, pad=0.01)

    im1 = axes[1].imshow(pred_ram.T, origin="lower", aspect="auto", cmap="viridis", vmin=0, vmax=255)
    axes[1].set_title("Open-Loop Predicted RAM")
    axes[1].set_ylabel("Address")
    fig.colorbar(im1, ax=axes[1], fraction=0.02, pad=0.01)

    err = (gt_ram != pred_ram).astype(np.float32)
    im2 = axes[2].imshow(err.T, origin="lower", aspect="auto", cmap="hot", vmin=0, vmax=1)
    axes[2].set_title(f"Mismatch mask (mean err={100.0 * err.mean():.2f}%)")
    axes[2].set_xlabel("Rollout Frame")
    axes[2].set_ylabel("Address")
    fig.colorbar(im2, ax=axes[2], fraction=0.02, pad=0.01)

    fig.savefig(path, dpi=120)
    plt.close(fig)


@torch.no_grad()
def rollout_ram_cached(
    raw_model: RAMWorldModel,
    *,
    seed_ram: torch.Tensor,
    all_actions: torch.Tensor,
    rollout_frames: int,
    max_cache_frames: int,
    autocast_ctx,
) -> torch.Tensor:
    """Open-loop KV-cached RAM rollout returning ``(B, rollout_frames, N_addr)`` uint8."""
    seed_len = int(seed_ram.shape[1])
    with autocast_ctx():
        cache = raw_model.init_rolling_cache(
            seed_ram,
            all_actions[:, :seed_len],
            max_cache_frames=max_cache_frames,
        )
    preds: list[torch.Tensor] = []
    for off in range(rollout_frames):
        next_act = all_actions[:, seed_len + off : seed_len + off + 1]
        with autocast_ctx():
            pred, _, cache = raw_model.step_rolling_cache(next_act, cache)
        preds.append(pred)
    return torch.cat(preds, dim=1)


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    *,
    loader: DataLoader,
    device: torch.device,
    context_frames: int,
    eval_rollout_frames: int,
    eval_rollout_samples: int,
    semantic_groups: dict[str, list[int]],
    focal_gamma: float,
    change_boost: float,
    accelerator: Accelerator,
) -> tuple[dict[str, float], tuple[np.ndarray, np.ndarray] | None]:
    raw_model = unwrap_model(model)
    assert isinstance(raw_model, RAMWorldModel)
    raw_model.eval()

    losses: list[float] = []
    tf_all_acc: list[float] = []
    tf_changed_acc: list[float] = []
    tf_copy_acc: list[float] = []

    rollout_seen = 0
    roll_all_acc: list[float] = []
    roll_changed_acc: list[float] = []
    roll_group_acc: dict[str, list[float]] = {k: [] for k in semantic_groups}
    preview_pair: tuple[np.ndarray, np.ndarray] | None = None

    for batch in loader:
        ram = batch["ram"].to(device, non_blocking=True)
        actions = batch["actions"].to(device, non_blocking=True).long()

        # 1) Teacher-forced 1-step over the first `context_frames` transitions
        prev_ram = ram[:, :context_frames]
        target_ram = ram[:, 1 : context_frames + 1]
        next_actions = actions[:, 1 : context_frames + 1]
        with accelerator.autocast():
            out = raw_model(prev_ram, next_actions)
            loss, _ = raw_model.categorical_loss(
                out.logits,
                target_ram,
                prev_ram=prev_ram,
                focal_gamma=focal_gamma,
                change_boost=change_boost,
            )
        losses.append(float(loss.item()))

        pred_ram = raw_model.logits_to_values(out.logits)
        correct = pred_ram == target_ram
        changed = target_ram != prev_ram
        tf_all_acc.append(float(correct.float().mean().item()))
        tf_copy_acc.append(float((prev_ram == target_ram).float().mean().item()))
        if changed.any():
            tf_changed_acc.append(float(correct[changed].float().mean().item()))

        # 2) Multi-step open-loop KV-cached rollout
        avail_roll = max(0, int(ram.shape[1]) - context_frames)
        r_steps = min(int(eval_rollout_frames), avail_roll)
        if eval_rollout_samples > 0 and r_steps > 0 and rollout_seen < eval_rollout_samples:
            take = min(int(ram.shape[0]), eval_rollout_samples - rollout_seen)
            seed = ram[:take, :context_frames]
            gt_roll = ram[:take, context_frames : context_frames + r_steps]
            pred_roll = rollout_ram_cached(
                raw_model,
                seed_ram=seed,
                all_actions=actions[:take, : context_frames + r_steps],
                rollout_frames=r_steps,
                max_cache_frames=context_frames,
                autocast_ctx=accelerator.autocast,
            )
            r_correct = pred_roll == gt_roll
            roll_all_acc.append(float(r_correct.float().mean().item()))
            prev_gt = torch.cat((seed[:, -1:], gt_roll[:, :-1]), dim=1)
            r_changed = gt_roll != prev_gt
            if r_changed.any():
                roll_changed_acc.append(float(r_correct[r_changed].float().mean().item()))
            for gname, cols in semantic_groups.items():
                roll_group_acc[gname].append(float(r_correct[:, :, cols].float().mean().item()))
            if preview_pair is None:
                preview_pair = (
                    gt_roll[0].detach().cpu().numpy(),
                    pred_roll[0].detach().cpu().numpy(),
                )
            rollout_seen += take

    raw_model.train()
    if not losses:
        return {"loss": 0.0}, None

    metrics: dict[str, float] = {
        "loss": float(np.mean(losses)),
        "tf_acc_all": float(np.mean(tf_all_acc)),
        "tf_acc_changed": float(np.mean(tf_changed_acc)) if tf_changed_acc else 0.0,
        "tf_copy_baseline": float(np.mean(tf_copy_acc)),
    }
    if roll_all_acc:
        metrics["rollout_frames"] = float(r_steps)
        metrics["rollout_acc_all"] = float(np.mean(roll_all_acc))
        metrics["rollout_acc_changed"] = float(np.mean(roll_changed_acc)) if roll_changed_acc else 0.0
        for gname, vals in roll_group_acc.items():
            if vals:
                metrics[f"rollout_acc_{gname}"] = float(np.mean(vals))
    return metrics, preview_pair


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    data_dir = Path(args.data_dir if args.data_dir is not None else _default_ram_data_dir()).resolve()
    ram_meta = json.loads((data_dir / "ram_addresses.json").read_text())
    values_per_address: list[list[int]] = ram_meta["values_per_address"]
    kept_addresses: list[int] = [int(a) for a in ram_meta["kept_addresses"]]
    semantic_groups = build_semantic_column_indices(kept_addresses)

    actions_info = json.loads((data_dir / "actions.json").read_text())
    num_actions = int(actions_info["num_actions"])
    action_values = [int(v) for v in actions_info.get("reduced_to_original_value", list(range(num_actions)))]

    output_dir = make_output_dir(
        project_root=PROJECT_ROOT,
        output_dir=args.output_dir,
        resume_from=args.resume_from,
        run_name=args.run_name,
        default_prefix="ram_world_model",
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    runtime = create_accelerator_runtime(
        output_dir=output_dir,
        mixed_precision=args.mixed_precision,
        find_unused_parameters=False,
    )
    accelerator = runtime.accelerator
    device = runtime.device
    configure_cuda_runtime()
    system_info = collect_system_info()
    if accelerator.is_main_process:
        print_system_info(system_info)

    clip_frames = max(
        args.context_frames + args.train_rollout_frames,
        args.context_frames + args.eval_rollout_frames,
    )
    with accelerator.main_process_first():
        dataset = NormalizedSequenceDataset(
            data_dir=data_dir,
            clip_frames=clip_frames,
            include_frames=False,
            include_audio=False,
            include_actions=True,
            include_ram=True,
            num_workers=args.num_workers,
            system_info=system_info,
        )

    train_dataset, eval_dataset = split_train_eval_dataset(
        dataset,
        eval_samples=args.eval_samples,
        seed=args.seed,
    )
    train_loader = build_replacement_train_loader(
        train_dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    eval_loader = build_eval_loader(
        eval_dataset,
        batch_size=args.eval_batch_size,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )

    model_config: dict[str, Any] = {
        "architecture": "ram_world_model",
        "num_addresses": len(values_per_address),
        "num_actions": num_actions,
        "action_values": action_values,
        "embed_dim": args.embed_dim,
        "use_binary_bits": not args.disable_binary_bits,
        "d_model": args.d_model,
        "num_layers": args.num_layers,
        "num_heads": args.num_heads,
        "mlp_ratio": args.mlp_ratio,
        "dropout": args.dropout,
        "action_dim": args.action_dim,
        "num_state_tokens": args.num_state_tokens,
        "state_dim": args.state_dim,
        "head_dim": args.head_dim,
        "stay_gate_init_bias": args.stay_gate_init_bias,
        "context_frames": args.context_frames,
    }
    model: torch.nn.Module = RAMWorldModel(
        values_per_address=values_per_address,
        num_actions=num_actions,
        action_values=action_values,
        embed_dim=args.embed_dim,
        use_binary_bits=not args.disable_binary_bits,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        mlp_ratio=args.mlp_ratio,
        dropout=args.dropout,
        action_dim=args.action_dim,
        num_state_tokens=args.num_state_tokens,
        state_dim=args.state_dim,
        head_dim=args.head_dim,
        stay_gate_init_bias=args.stay_gate_init_bias,
    ).to(device)
    if args.gradient_checkpointing:
        model.set_gradient_checkpointing(True)

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if accelerator.is_main_process:
        console.print(
            f"[model] RAMWorldModel: {num_params:,} params | "
            f"{len(values_per_address)} addrs ({model.total_classes:,} classes) | "
            f"state_tokens={args.num_state_tokens}x{args.state_dim}"
        )

    do_compile = args.compile and accelerator.num_processes == 1
    if do_compile:
        if accelerator.is_main_process:
            console.print("[compile] torch.compile()...")
        model = torch.compile(model)

    optimizer = build_optimizer(
        model.parameters(),
        optimizer_name=args.optimizer,
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.95),
    )
    lr_scheduler = build_warmup_cosine_scheduler(
        optimizer,
        max_steps=args.max_steps,
        warmup_steps=max(args.warmup_steps, 0),
        min_lr_scale=0.1,
    )
    model, optimizer, train_loader = accelerator.prepare(model, optimizer, train_loader)

    start_step = 0
    best_eval = float("inf")
    metrics: list[dict[str, Any]] = []
    if args.resume_from is not None:
        ckpt_path = Path(args.resume_from).resolve()
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        load_model_state_dict(model, ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        lr_scheduler.load_state_dict(ckpt["scheduler"])
        start_step = int(ckpt["step"]) + 1
        best_eval = float(ckpt.get("best_eval", float("inf")))
        metrics = list(ckpt.get("metrics", []))
        if accelerator.is_main_process:
            console.print(f"[resume] Loaded {ckpt_path} (next step={start_step})")

    config = build_trainer_config(
        model_name="ram_world_model",
        args=args,
        device=device,
        mixed_precision=args.mixed_precision,
        num_processes=accelerator.num_processes,
        data={
            "data_dir": str(data_dir),
            "num_addresses": len(values_per_address),
            "total_classes": int(unwrap_model(model).total_classes),
            "num_actions": num_actions,
            "context_frames": int(args.context_frames),
            "clip_frames": int(clip_frames),
        },
        model={
            "num_parameters": int(num_params),
            "config": model_config,
        },
    )
    if accelerator.is_main_process:
        save_json(output_dir / "config.json", config, indent=2)

    train_iter = infinite_batches(train_loader)
    use_live = sys.stdout.isatty() and accelerator.is_main_process
    start_time = time.time()
    throughput = ThroughputTracker(window_steps=20)
    train_log_path = output_dir / "train_log.jsonl"
    raw_ref = unwrap_model(model)
    assert isinstance(raw_ref, RAMWorldModel)

    if accelerator.is_main_process:
        console.print(f"Training on {len(train_dataset):,} samples | output: {output_dir}")

    with build_progress(use_live=use_live) as progress:
        log_console = progress.console
        task = progress.add_task("Training", total=max(args.max_steps - start_step, 0), status="")

        for step in range(start_step, args.max_steps):
            batch = next(train_iter)
            train_len = args.context_frames + args.train_rollout_frames
            ram = batch["ram"][:, :train_len].to(device, non_blocking=True)
            actions = batch["actions"][:, :train_len].to(device, non_blocking=True).long()

            ctx = args.context_frames
            prev_ram = ram[:, :ctx]            # (B, ctx, N)
            tf_target_ram = ram[:, 1 : ctx + 1]  # (B, ctx, N)
            all_next_actions = actions[:, 1:]  # (B, ctx + K - 1)

            # Scheduled sampling on prefix: feed detached 1-step self-predictions
            # back into random positions of the context window.
            input_ram = prev_ram
            if (
                args.scheduled_sampling_prob > 0.0
                and step >= args.scheduled_sampling_start_step
                and random.random() < args.scheduled_sampling_prob
            ):
                with torch.no_grad(), accelerator.autocast():
                    ss_out = raw_ref(prev_ram, all_next_actions[:, :ctx])
                    ss_pred = raw_ref.logits_to_values(ss_out.logits)
                replace_mask = torch.rand(
                    (prev_ram.shape[0], prev_ram.shape[1] - 1, 1),
                    device=device,
                ) < 0.5
                shifted_pred = ss_pred[:, :-1]
                mixed_tail = torch.where(replace_mask, shifted_pred, prev_ram[:, 1:])
                input_ram = torch.cat((prev_ram[:, :1], mixed_tail), dim=1)

            roll_loss_val: float | None = None
            with accelerator.autocast():
                if args.train_rollout_frames > 1:
                    out = model(input_ram, all_next_actions, rollout_frames=args.train_rollout_frames)
                    tf_logits = out.logits[:, :ctx]
                    roll_logits = out.logits[:, ctx - 1 :]
                    roll_target_ram = ram[:, ctx : ctx + args.train_rollout_frames]
                    roll_gt_prev = ram[:, ctx - 1 : ctx + args.train_rollout_frames - 1]
                    roll_in_ram = out.rollout_input_ram
                    assert roll_in_ram is not None

                    tf_loss, _ = raw_ref.categorical_loss(
                        tf_logits,
                        tf_target_ram,
                        prev_ram=input_ram,
                        alt_prev_ram=prev_ram if input_ram is not prev_ram else None,
                        focal_gamma=args.focal_gamma,
                        change_boost=args.change_boost,
                    )
                    roll_loss, _ = raw_ref.categorical_loss(
                        roll_logits,
                        roll_target_ram,
                        prev_ram=roll_in_ram,
                        alt_prev_ram=roll_gt_prev,
                        focal_gamma=args.focal_gamma,
                        change_boost=args.change_boost,
                    )
                    loss = tf_loss + args.rollout_loss_weight * roll_loss
                    roll_loss_val = float(roll_loss.detach().item())
                else:
                    out = model(input_ram, all_next_actions)
                    tf_logits = out.logits
                    roll_logits = None
                    roll_target_ram = None
                    roll_gt_prev = None
                    tf_loss, _ = raw_ref.categorical_loss(
                        tf_logits,
                        tf_target_ram,
                        prev_ram=input_ram,
                        alt_prev_ram=prev_ram if input_ram is not prev_ram else None,
                        focal_gamma=args.focal_gamma,
                        change_boost=args.change_boost,
                    )
                    loss = tf_loss

            if not torch.isfinite(loss):
                optimizer.zero_grad(set_to_none=True)
                advance_progress(progress, task, status="loss=nonfinite(skip)")
                continue

            accelerator.backward(loss)
            grad_norm = float(accelerator.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip).item())
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            lr_scheduler.step()

            loss_val = float(loss.item())
            sps, steps_s = throughput.update(samples=ram.shape[0] * accelerator.num_processes)
            status_str = f"loss={loss_val:.4f}"
            if roll_loss_val is not None:
                status_str += f" roll={roll_loss_val:.4f}"
            status_str += f" lr={lr_scheduler.get_last_lr()[0]:.2e} sps={sps:.1f}"
            advance_progress(progress, task, status=status_str)

            log_due = should_log_step(step, start_step=start_step, log_interval=args.log_interval, max_steps=args.max_steps)
            if accelerator.is_main_process and log_due:
                with torch.no_grad():
                    pred = raw_ref.logits_to_values(tf_logits.detach())
                    correct = pred == tf_target_ram
                    changed = tf_target_ram != prev_ram
                    acc_all = float(correct.float().mean().item())
                    acc_chg = float(correct[changed].float().mean().item()) if changed.any() else 1.0
                    extra_roll_log: dict[str, float] = {}
                    if roll_logits is not None and roll_target_ram is not None and roll_gt_prev is not None:
                        r_pred = raw_ref.logits_to_values(roll_logits.detach())
                        r_corr = r_pred == roll_target_ram
                        r_chg = roll_target_ram != roll_gt_prev
                        extra_roll_log = {
                            "tf_loss": float(tf_loss.detach().item()),
                            "roll_loss": float(roll_loss_val or 0.0),
                            "roll_acc_all": float(r_corr.float().mean().item()),
                            "roll_acc_changed": float(r_corr[r_chg].float().mean().item()) if r_chg.any() else 1.0,
                        }
                entry = {
                    "type": "train",
                    "step": step,
                    "elapsed_s": round(time.time() - start_time, 1),
                    "loss": loss_val,
                    "acc_all": acc_all,
                    "acc_changed": acc_chg,
                    **extra_roll_log,
                    "lr": float(lr_scheduler.get_last_lr()[0]),
                    "grad_norm": grad_norm,
                    "samples_per_second": round(sps, 2),
                    "steps_per_second": round(steps_s, 3),
                    **gpu_stats(device),
                }
                metrics.append(entry)
                with train_log_path.open("a") as fh:
                    fh.write(json.dumps(entry) + "\n")

            eval_due = eval_loader is not None and is_periodic_event_due(
                step, interval=args.eval_interval, max_steps=args.max_steps
            )
            ckpt_due = is_periodic_event_due(step, interval=args.checkpoint_interval, max_steps=args.max_steps)

            if eval_due or ckpt_due:
                accelerator.wait_for_everyone()

            eval_line: str | None = None
            if eval_due and accelerator.is_main_process and eval_loader is not None:
                eval_metrics, preview_pair = evaluate(
                    model,
                    loader=eval_loader,
                    device=device,
                    context_frames=args.context_frames,
                    eval_rollout_frames=args.eval_rollout_frames,
                    eval_rollout_samples=args.eval_rollout_samples,
                    semantic_groups=semantic_groups,
                    focal_gamma=args.focal_gamma,
                    change_boost=args.change_boost,
                    accelerator=accelerator,
                )
                eval_metrics["type"] = "eval"
                eval_metrics["step"] = step
                eval_metrics["elapsed_s"] = round(time.time() - start_time, 1)
                metrics.append(eval_metrics)

                eval_line = (
                    f"eval step={step:06d} loss={eval_metrics['loss']:.4f} "
                    f"tf_all={100*eval_metrics['tf_acc_all']:.2f}% "
                    f"tf_chg={100*eval_metrics['tf_acc_changed']:.2f}%"
                )
                if "rollout_acc_all" in eval_metrics:
                    eval_line += (
                        f" | roll@{int(eval_metrics['rollout_frames'])} "
                        f"all={100*eval_metrics['rollout_acc_all']:.2f}% "
                        f"chg={100*eval_metrics['rollout_acc_changed']:.2f}% "
                        f"player={100*eval_metrics.get('rollout_acc_player', 0.0):.2f}% "
                        f"timers={100*eval_metrics.get('rollout_acc_timers_hud', 0.0):.2f}% "
                        f"audio={100*eval_metrics.get('rollout_acc_audio', 0.0):.2f}%"
                    )

                if eval_metrics["loss"] < best_eval:
                    best_eval = eval_metrics["loss"]
                    save_training_state(
                        output_dir / "best.pt",
                        model=model,
                        optimizer=optimizer,
                        scheduler=lr_scheduler,
                        model_config=model_config,
                        step=step,
                        best_eval=best_eval,
                        metrics=metrics,
                        accelerator=accelerator,
                    )
                    eval_line += f" | best={best_eval:.4f}"

                if preview_pair is not None:
                    save_ram_rollout_preview(
                        preview_path(output_dir, split="ram_rollout", step=step),
                        gt_ram=preview_pair[0],
                        pred_ram=preview_pair[1],
                        title=f"step {step} ",
                    )
                save_metrics_json(output_dir / "metrics.json", metrics)

            if ckpt_due and accelerator.is_main_process:
                save_training_state(
                    output_dir / "latest.pt",
                    model=model,
                    optimizer=optimizer,
                    scheduler=lr_scheduler,
                    model_config=model_config,
                    step=step,
                    best_eval=best_eval,
                    metrics=metrics,
                    accelerator=accelerator,
                )
                if eval_line is not None:
                    eval_line += " | saved latest"

            if eval_line is not None and accelerator.is_main_process:
                log_console.print(eval_line)

            if eval_due or ckpt_due:
                accelerator.wait_for_everyone()

    if accelerator.is_main_process:
        save_metrics_json(output_dir / "metrics.json", metrics)
        console.print(f"Training complete. Best eval loss={best_eval:.4f}")


if __name__ == "__main__":
    main()
