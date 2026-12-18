#!/usr/bin/env python3
"""Train a deterministic latent world model with Accelerate.

This trainer removes flow-matching noise/timestep sampling.  The model predicts
the next VAE latent directly from a context window and the known controller
actions, then can be rolled forward autoregressively for preview/evaluation.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import sys
import time
from collections import deque
from pathlib import Path

import diffusers
import numpy as np
import torch
from accelerate import Accelerator
from accelerate.utils import set_seed
from PIL import Image
from rich.console import Console
from torch.nn import functional as F
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
project_root_str = str(PROJECT_ROOT)
if project_root_str not in sys.path:
    sys.path.insert(0, project_root_str)

from src.data.latent_dataset import LatentSequenceDataset
from src.data.normalized_dataset import load_palette_tensor
from src.models.latent_utils import (
    LatentNormalization,
    is_readable as _is_readable,
    load_json as _load_json,
    load_latent_normalization,
    load_latent_stats_path as _load_latent_stats_path,
    load_video_vae,
)
from src.models.video_world_model import (
    VideoLatentCausalARWorldModel,
    VideoLatentDeterministicWorldModel,
    VideoLatentDeterministicWorldModelCached,
    VideoLatentDeterministicWorldModelDecoderOnly,
)
from src.path_utils import resolve_workspace_path
from src.system_info import collect_system_info, print_system_info
from src.training.trainer_common import (
    ResidualErrorBuffer,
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
from src.training.posterior_noise import (
    LatentSequenceDatasetWithPosteriorLogvars,
    perturb_history_with_posterior_noise,
    posterior_logvars_available,
    posterior_noise_enabled,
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

console = Console()


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a deterministic video-latent world model with Accelerate.")
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)

    parser.add_argument("--disable-latent-normalization", action="store_true")

    parser.add_argument("--context-latents", type=int, default=255)
    parser.add_argument(
        "--train-rollout-latents",
        type=int,
        default=1,
        help="Closed-loop future latents to predict per training sample.",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=min(os.cpu_count() or 1, 16))

    parser.add_argument("--max-steps", type=int, required=True)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.001)
    add_optimizer_args(parser)
    parser.add_argument("--warmup-steps", type=int, default=1000)

    parser.add_argument("--eval-samples", type=int, default=1)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--log-interval", type=int, default=20)
    parser.add_argument("--eval-interval", type=int, default=2000)
    parser.add_argument("--checkpoint-interval", type=int, default=1000)

    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--action-dim", type=int, default=32)
    parser.add_argument(
        "--architecture",
        type=str,
        choices=["cached", "decoder_only", "causal_ar", "unified"],
        default="cached",
        help=(
            "Deterministic WM architecture: cache-friendly encoder-decoder, causal decoder-only, "
            "LLM-style all-step causal_ar, or unified full attention."
        ),
    )
    parser.add_argument("--num-layers", type=int, default=8, help="Layer count for --architecture decoder_only, causal_ar, or unified.")
    parser.add_argument(
        "--causal-tf-loss-weight",
        type=float,
        default=1.0,
        help="Weight on parallel teacher-forced context next-frame loss (used by --architecture causal_ar).",
    )
    parser.add_argument(
        "--causal-tf-warmup-latents",
        type=int,
        default=8,
        help="Cold-start context frames skipped in parallel teacher-forced loss for --architecture causal_ar.",
    )
    parser.add_argument("--num-encoder-layers", type=int, default=4)
    parser.add_argument("--num-decoder-layers", type=int, default=4)
    parser.add_argument("--num-heads", type=int, default=16)
    parser.add_argument("--mlp-ratio", type=float, default=4.0)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument(
        "--position-encoding",
        type=str,
        choices=["learned", "temporal_rope"],
        default="temporal_rope",
        help="Video-token temporal position strategy: learned slot embeddings or temporal RoPE in attention.",
    )
    parser.add_argument("--disable-residual-prediction", action="store_true")

    parser.add_argument("--loss", type=str, choices=["mse", "huber"], default="mse")
    parser.add_argument("--huber-delta", type=float, default=0.03)
    parser.add_argument("--grad-clip", type=float, default=10.0)

    parser.add_argument(
        "--error-buffer-size",
        type=int,
        default=1024,
        help="Prediction residual clips retained for optional history perturbation.",
    )
    parser.add_argument("--error-inject-prob", type=float, default=0.1)
    parser.add_argument("--error-inject-scale", type=float, default=0.05)
    parser.add_argument("--error-inject-start-step", type=int, default=2000)
    parser.add_argument("--error-buffer-clip", type=float, default=3.0)
    parser.add_argument("--history-noise-std", type=float, default=0.0)
    parser.add_argument(
        "--posterior-history-noise-prob",
        type=float,
        default=0.25,
        help=(
            "Per-sample probability of perturbing context latents using VAE posterior std, "
            "while keeping clean posterior means as targets."
        ),
    )
    parser.add_argument(
        "--posterior-history-noise-scale",
        type=float,
        default=0.25,
        help="Scale applied to VAE posterior std before context-latent perturbation.",
    )
    parser.add_argument(
        "--posterior-logvar-key",
        type=str,
        default=None,
        help="NPZ array key containing posterior log-variance (default: latent_config.json or logvars).",
    )

    parser.add_argument("--preview-interval", type=int, default=None,
                        help="Steps between rollout previews (default: eval-interval).")
    parser.add_argument("--preview-rollout-latents", type=int, default=64,
                        help="Total latents to generate via autoregressive rollout.")

    parser.add_argument("--mixed-precision", type=str, default="bf16",
                        choices=["no", "fp16", "bf16"],
                        help="Mixed precision mode passed to Accelerator.")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument(
        "--gradient-checkpointing",
        action="store_true",
        help="Recompute transformer block activations during backward to reduce VRAM.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume-from", type=str, default=None)

    args = parser.parse_args()
    if args.context_latents < 1:
        parser.error("--context-latents must be >= 1")
    if args.train_rollout_latents < 1:
        parser.error("--train-rollout-latents must be >= 1")
    if args.num_layers <= 0:
        parser.error("--num-layers must be > 0")
    if args.num_encoder_layers <= 0:
        parser.error("--num-encoder-layers must be > 0")
    if args.num_decoder_layers <= 0:
        parser.error("--num-decoder-layers must be > 0")
    if args.history_noise_std < 0.0:
        parser.error("--history-noise-std must be >= 0")
    if not (0.0 <= args.posterior_history_noise_prob <= 1.0):
        parser.error("--posterior-history-noise-prob must be in [0, 1]")
    if args.posterior_history_noise_scale < 0.0:
        parser.error("--posterior-history-noise-scale must be >= 0")
    return args


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _resolve_data_dir(args: argparse.Namespace) -> Path:
    if args.data_dir is not None:
        path = Path(args.data_dir).resolve()
        if not path.is_dir():
            raise FileNotFoundError(f"Dataset directory not found: {path}")
        return path
    candidate = PROJECT_ROOT / "data" / "latents"
    if candidate.is_dir():
        return candidate.resolve()
    raise FileNotFoundError("Could not infer --data-dir. Pass it explicitly.")


def _resolve_path(value: str | None, *, config_dir: Path | None = None) -> Path | None:
    return resolve_workspace_path(value, project_root=PROJECT_ROOT, config_dir=config_dir)


def load_latent_stats_path(
    *, data_dir: Path, latent_meta: dict | None, disable: bool = False
) -> Path | None:
    return _load_latent_stats_path(
        data_dir=data_dir,
        latent_meta=latent_meta,
        project_root=PROJECT_ROOT,
        disable=disable,
    )


def prepare_batch(
    batch: dict,
    *,
    device: torch.device,
    latent_normalization: LatentNormalization | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    actions = batch["actions"].to(device, non_blocking=True).long()
    latents = batch["latents"].to(device, non_blocking=True).float()
    if latent_normalization is not None:
        latents = latent_normalization.normalize(latents)
    return latents, actions


def compute_prediction_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    loss_type: str,
    huber_delta: float,
) -> torch.Tensor:
    if loss_type == "mse":
        return F.mse_loss(pred, target)
    return F.smooth_l1_loss(pred, target, beta=huber_delta)


def _unwrap_base_model(model: torch.nn.Module) -> torch.nn.Module:
    current = model
    while True:
        if hasattr(current, "_orig_mod"):
            current = current._orig_mod
        elif hasattr(current, "module"):
            current = current.module
        else:
            return current


def rollout_predictions(
    model: torch.nn.Module,
    *,
    seed_latents: torch.Tensor,
    actions: torch.Tensor,
    context_latents: int,
    rollout_latents: int,
    autocast_ctx,
    return_teacher_forced: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
    base_model = _unwrap_base_model(model)
    if isinstance(base_model, VideoLatentCausalARWorldModel):
        if rollout_latents == 1 or base_model.position_encoding == "temporal_rope":
            with autocast_ctx():
                out = model(
                    seed_latents[:, :, -context_latents:],
                    actions[:, : context_latents + rollout_latents],
                    rollout_latents=rollout_latents,
                    return_teacher_forced=return_teacher_forced,
                )
            return out
    if (
        rollout_latents > 1
        and isinstance(base_model, VideoLatentDeterministicWorldModelDecoderOnly)
        and base_model.position_encoding == "temporal_rope"
    ):
        with autocast_ctx():
            preds = model(
                seed_latents[:, :, -context_latents:],
                actions[:, : context_latents + rollout_latents],
                rollout_latents=rollout_latents,
            )
        return (preds, None) if return_teacher_forced else preds

    generated = seed_latents
    predictions: list[torch.Tensor] = []
    for offset in range(rollout_latents):
        history = generated[:, :, -context_latents:]
        step_actions = actions[:, offset : offset + context_latents + 1]
        model_input = torch.cat((history, history[:, :, -1:]), dim=2)
        with autocast_ctx():
            pred = model(
                model_input,
                step_actions,
            )
        predictions.append(pred)
        generated = torch.cat((generated, pred), dim=2)
    result = torch.cat(predictions, dim=2)
    return (result, None) if return_teacher_forced else result


def save_training_state(
    path: Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: LambdaLR,
    model_config: dict,
    step: int,
    best_eval: float,
    metrics: list,
    accelerator: Accelerator | None = None,
) -> None:
    state = {
        "model": get_model_state_dict(model, accelerator=accelerator),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "model_config": model_config,
        "step": step,
        "best_eval": best_eval,
        "metrics": metrics,
    }
    torch.save(state, path)


@torch.inference_mode()
def latents_to_frame_indices(
    vae: torch.nn.Module,
    latents: torch.Tensor,
    *,
    accelerator: Accelerator,
) -> torch.Tensor:
    with accelerator.autocast():
        logits = vae.decode(latents)
    return logits.argmax(dim=1)


def save_rollout_preview(
    path: Path,
    *,
    frames_gt: torch.Tensor,
    frames_pred: torch.Tensor,
    palette: torch.Tensor,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pal = (palette.detach().cpu().clamp(0, 1).numpy() * 255).astype(np.uint8)
    gt = pal[frames_gt.cpu().numpy()]
    pred = pal[frames_pred.cpu().numpy()]
    time_count = pred.shape[0]
    gt_count = gt.shape[0]
    height, width = pred.shape[1], pred.shape[2]
    blank = np.full((height, width, 3), 32, dtype=np.uint8)
    rows = []
    for index in range(time_count):
        gt_frame = gt[index] if index < gt_count else blank
        rows.append(np.concatenate([gt_frame, pred[index]], axis=1))
    Image.fromarray(np.concatenate(rows, axis=0)).save(path)


def evaluate(
    model: torch.nn.Module,
    *,
    loader: DataLoader,
    device: torch.device,
    context_latents: int,
    rollout_latents: int,
    accelerator: Accelerator,
    loss_type: str,
    huber_delta: float,
    latent_normalization: LatentNormalization | None,
) -> dict[str, float]:
    raw_model = unwrap_model(model)
    raw_model.eval()
    losses: list[float] = []
    mses: list[float] = []
    maes: list[float] = []
    with torch.no_grad():
        for batch in loader:
            latents, actions = prepare_batch(
                batch,
                device=device,
                latent_normalization=latent_normalization,
            )
            seed = latents[:, :, :context_latents]
            target = latents[:, :, context_latents : context_latents + rollout_latents]
            pred = rollout_predictions(
                raw_model,
                seed_latents=seed,
                actions=actions,
                context_latents=context_latents,
                rollout_latents=rollout_latents,
                autocast_ctx=accelerator.autocast,
            )
            losses.append(compute_prediction_loss(pred, target, loss_type=loss_type, huber_delta=huber_delta).item())
            mses.append(F.mse_loss(pred.float(), target.float()).item())
            maes.append(F.l1_loss(pred.float(), target.float()).item())
    raw_model.train()
    if not losses:
        return {"loss": 0.0, "mse": 0.0, "mae": 0.0}
    return {
        "loss": float(np.mean(losses)),
        "mse": float(np.mean(mses)),
        "mae": float(np.mean(maes)),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    clip_latent_count = args.context_latents + args.train_rollout_latents

    data_dir = _resolve_data_dir(args)
    output_dir = make_output_dir(
        project_root=PROJECT_ROOT,
        output_dir=args.output_dir,
        resume_from=args.resume_from,
        run_name=args.run_name,
        default_prefix="video_world_model",
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    runtime = create_accelerator_runtime(
        output_dir=output_dir,
        mixed_precision=args.mixed_precision,
        gradient_accumulation_steps=1,
    )
    accelerator = runtime.accelerator
    device = accelerator.device

    if torch.cuda.is_available():
        configure_cuda_runtime(matmul_precision="high")

    system_info = collect_system_info()
    if accelerator.is_main_process:
        print_system_info(system_info)

    latent_meta: dict | None = None
    latent_meta_path = data_dir / "latent_config.json"
    if latent_meta_path.is_file():
        latent_meta = _load_json(latent_meta_path)

    posterior_logvar_key = (
        args.posterior_logvar_key
        or (str(latent_meta.get("posterior_logvar_key")) if latent_meta is not None and latent_meta.get("posterior_logvar_key") else None)
        or "logvars"
    )
    use_posterior_history_noise = posterior_noise_enabled(
        probability=args.posterior_history_noise_prob,
        scale=args.posterior_history_noise_scale,
    )

    dataset_cls = LatentSequenceDatasetWithPosteriorLogvars if use_posterior_history_noise else LatentSequenceDataset
    dataset_kwargs = {"posterior_logvar_key": posterior_logvar_key} if use_posterior_history_noise else {}

    with accelerator.main_process_first():
        dataset = dataset_cls(
            data_dir=data_dir,
            clip_latents=clip_latent_count,
            include_actions=True,
            num_workers=args.num_workers,
            system_info=system_info,
            **dataset_kwargs,
        )
    if len(dataset) == 0:
        raise RuntimeError("No training samples found.")
    if use_posterior_history_noise and not posterior_logvars_available(dataset.data_files, posterior_logvar_key):
        raise RuntimeError(
            f"Posterior history noise is enabled, but latent files do not contain "
            f"'{posterior_logvar_key}'. Regenerate latents with posterior logvars or set "
            "--posterior-history-noise-scale 0."
        )

    latent_frame_height = int(latent_meta.get("frame_height", 0)) if latent_meta is not None else 0
    latent_frame_width = int(latent_meta.get("frame_width", 0)) if latent_meta is not None else 0
    latent_source_height = int(latent_meta.get("source_frame_height", latent_frame_height or 0)) if latent_meta is not None else 0
    latent_source_width = int(latent_meta.get("source_frame_width", latent_frame_width or 0)) if latent_meta is not None else 0
    action_frame_count = int(dataset.action_frame_count)
    expected_action_frame_count = int(latent_meta.get("action_frame_count", action_frame_count)) if latent_meta is not None else action_frame_count
    expected_latent_height = int(latent_meta.get("latent_height", 0)) if latent_meta is not None else 0
    expected_latent_width = int(latent_meta.get("latent_width", 0)) if latent_meta is not None else 0
    if expected_action_frame_count != action_frame_count:
        raise ValueError(
            f"Latent dataset action frame count mismatch: metadata says {expected_action_frame_count}, "
            f"indexed dataset says {action_frame_count}"
        )
    if expected_latent_height > 0 and expected_latent_height != int(dataset.latent_height):
        raise ValueError(
            f"Latent dataset height mismatch: metadata says {expected_latent_height}, indexed dataset says {dataset.latent_height}"
        )
    if expected_latent_width > 0 and expected_latent_width != int(dataset.latent_width):
        raise ValueError(
            f"Latent dataset width mismatch: metadata says {expected_latent_width}, indexed dataset says {dataset.latent_width}"
        )

    train_dataset, eval_dataset = split_train_eval_dataset(
        dataset,
        eval_samples=args.eval_samples,
        seed=args.seed,
    )

    if accelerator.is_main_process:
        console.print(f"Found {len(dataset)} segments of {clip_latent_count} latents.")
        if eval_dataset:
            console.print(f"Eval split: {len(eval_dataset)} eval, {len(train_dataset)} train")
        if use_posterior_history_noise:
            console.print(
                f"[posterior] Context perturbation from '{posterior_logvar_key}' "
                f"prob={args.posterior_history_noise_prob:g} scale={args.posterior_history_noise_scale:g}",
                markup=False,
            )

    train_loader = build_replacement_train_loader(
        train_dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    eval_loader = build_eval_loader(
        eval_dataset,
        batch_size=args.eval_batch_size or args.batch_size,
        num_workers=0,
        pin_memory=False,
    )

    latent_channels = int(dataset.latent_channels)
    latent_stats_path = load_latent_stats_path(
        data_dir=data_dir,
        latent_meta=latent_meta,
        disable=args.disable_latent_normalization,
    )
    latent_normalization: LatentNormalization | None = None
    if latent_stats_path is not None:
        latent_normalization = load_latent_normalization(
            stats_path=latent_stats_path,
            latent_channels=latent_channels,
            latent_height=int(dataset.latent_height),
            latent_width=int(dataset.latent_width),
            device=device,
        )
        if accelerator.is_main_process:
            console.print(
                f"[latents] Component normalization ({latent_normalization.scheme}, "
                f"v{latent_normalization.version}) from {latent_stats_path}"
            )
            if latent_frame_height > 0 and latent_frame_width > 0:
                console.print(
                    f"[latents] Source frames {latent_source_height}x{latent_source_width} -> "
                    f"encoded frames {latent_frame_height}x{latent_frame_width} -> "
                    f"latent grid {dataset.latent_height}x{dataset.latent_width}"
                )

    palette: torch.Tensor | None = None
    video_vae: torch.nn.Module | None = None
    palette_path = data_dir / "palette.json"
    if palette_path.is_file():
        palette = load_palette_tensor(data_dir)
    elif accelerator.is_main_process:
        console.print(f"[preview] Palette not found at {palette_path}; previews disabled", markup=False)

    vae_ckpt = latent_meta.get("video_vae_checkpoint") if latent_meta is not None else None
    vae_cfg = latent_meta.get("video_vae_config_path") if latent_meta is not None else None
    vae_ckpt_path = _resolve_path(vae_ckpt, config_dir=data_dir)
    vae_cfg_path = _resolve_path(vae_cfg, config_dir=data_dir)
    if not _is_readable(vae_cfg_path) and _is_readable(vae_ckpt_path):
        sibling = vae_ckpt_path.parent / "config.json"
        if sibling.is_file():
            vae_cfg_path = sibling
    if accelerator.is_main_process:
        console.print(f"[preview] Resolved VAE checkpoint: {vae_ckpt_path}", markup=False)
        console.print(f"[preview] Resolved VAE config: {vae_cfg_path}", markup=False)
    if _is_readable(vae_ckpt_path) and _is_readable(vae_cfg_path):
        try:
            video_vae, _vae_summary = load_video_vae(
                checkpoint_path=vae_ckpt_path,
                config_path=vae_cfg_path,
                num_colors=int(palette.shape[0]) if palette is not None else None,
                device=device,
            )
            if accelerator.is_main_process:
                console.print("[preview] Loaded video VAE for preview generation", markup=False)
        except Exception as exc:
            if accelerator.is_main_process:
                console.print(f"[preview] Failed to load VAE ({exc}); previews disabled", markup=False)
    elif accelerator.is_main_process:
        console.print("[preview] Missing readable VAE checkpoint/config; previews disabled", markup=False)

    actions_path = data_dir / "actions.json"
    if not actions_path.is_file():
        raise FileNotFoundError(f"Missing actions metadata: {actions_path}")
    actions_info = _load_json(actions_path)
    num_actions = int(actions_info.get("num_actions", 0))
    if num_actions <= 0:
        raise ValueError(f"Invalid num_actions in {actions_path}")
    action_values_meta = actions_info.get("reduced_to_original_value")
    action_values = (
        [int(value) for value in action_values_meta]
        if action_values_meta is not None
        else list(range(num_actions))
    )
    if accelerator.is_main_process:
        console.print(f"[actions] num_actions={num_actions}")
        console.print(f"[actions] action_frame_count={action_frame_count}")

    if args.architecture == "unified" and accelerator.is_main_process:
        token_count = (args.context_latents + 1) * int(dataset.latent_height) * int(dataset.latent_width)
        console.print(f"[model] unified full-attention token_count={token_count:,}")
        if token_count > 8192:
            console.print(
                "[model] WARNING: unified attention is quadratic in token_count; "
                "reduce --context-latents if this OOMs.",
                markup=False,
            )

    common_model_config = dict(
        latent_channels=latent_channels,
        num_actions=num_actions,
        action_frame_count=action_frame_count,
        action_dim=args.action_dim,
        action_values=action_values,
        d_model=args.d_model,
        num_heads=args.num_heads,
        mlp_ratio=args.mlp_ratio,
        dropout=args.dropout,
        max_latents=args.context_latents + 1,
        residual_prediction=not args.disable_residual_prediction,
        position_encoding=args.position_encoding,
    )
    if args.architecture == "unified":
        model_config = dict(
            common_model_config,
            architecture="deterministic_unified",
            num_layers=args.num_layers,
        )
        model_cls: type[torch.nn.Module] = VideoLatentDeterministicWorldModel
        model_label = "deterministic unified full attention"
    elif args.architecture == "decoder_only":
        model_config = dict(
            common_model_config,
            architecture="deterministic_decoder_only",
            num_layers=args.num_layers,
        )
        model_cls = VideoLatentDeterministicWorldModelDecoderOnly
        model_label = "deterministic decoder-only causal"
    elif args.architecture == "causal_ar":
        model_config = dict(
            common_model_config,
            architecture="deterministic_causal_ar",
            num_layers=args.num_layers,
        )
        model_cls = VideoLatentCausalARWorldModel
        model_label = "deterministic causal AR (all-step next-latent)"
    else:
        history_token_count = args.context_latents * int(dataset.latent_height) * int(dataset.latent_width)
        if accelerator.is_main_process:
            console.print(f"[model] cached encoder-decoder history_token_count={history_token_count:,}")
        model_config = dict(
            common_model_config,
            architecture="deterministic_cached",
            num_encoder_layers=args.num_encoder_layers,
            num_decoder_layers=args.num_decoder_layers,
        )
        model_cls = VideoLatentDeterministicWorldModelCached
        model_label = "deterministic cached encoder-decoder"
    init_config = dict(model_config)
    init_config.pop("architecture", None)
    model: torch.nn.Module = model_cls(**init_config).to(device)
    if args.gradient_checkpointing:
        model.set_gradient_checkpointing(True)
    diffusers_version = str(diffusers.__version__)
    num_params = sum(param.numel() for param in model.parameters() if param.requires_grad)
    if accelerator.is_main_process:
        console.print(f"[model] {model_label}, diffusers={diffusers_version}")
        console.print(f"[model] {num_params:,} trainable parameters")

    do_compile = args.compile and accelerator.num_processes == 1
    if args.compile and accelerator.num_processes > 1 and accelerator.is_main_process:
        console.print(
            "[compile] Multi-GPU: skipping manual torch.compile. "
            "Use `--dynamo_backend inductor` in the accelerate launch command instead."
        )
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
    warmup_steps = max(args.warmup_steps, 0)
    lr_scheduler = build_warmup_cosine_scheduler(
        optimizer,
        max_steps=args.max_steps,
        warmup_steps=warmup_steps,
        min_lr_scale=0.1,
    )

    model, optimizer, train_loader = accelerator.prepare(model, optimizer, train_loader)
    if hasattr(model, "broadcast_buffers"):
        model.broadcast_buffers = False

    start_step = 0
    best_eval = float("inf")
    metrics: list[dict] = []
    if args.resume_from is not None:
        resume_path = Path(args.resume_from)
        with accelerator.main_process_first():
            checkpoint = torch.load(resume_path, map_location=device, weights_only=False)
        load_model_state_dict(model, checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        lr_scheduler.load_state_dict(checkpoint["scheduler"])
        start_step = int(checkpoint.get("step", 0)) + 1
        best_eval = float(checkpoint.get("best_eval", float("inf")))
        metrics = checkpoint.get("metrics", [])
        if accelerator.is_main_process:
            console.print(f"[resume] Loaded checkpoint from {resume_path}; resuming from step {start_step}")
        del checkpoint
        if args.max_steps > 0 and start_step >= args.max_steps:
            if accelerator.is_main_process:
                console.print(f"[max-steps] Already at step {start_step} >= {args.max_steps}. Nothing to do.")
            return

    config = build_trainer_config(
        model_name="video_world_model",
        args=args,
        device=device,
        mixed_precision=args.mixed_precision,
        num_processes=accelerator.num_processes,
        data={
            "latent_channels": int(latent_channels),
            "latent_height": int(dataset.latent_height),
            "latent_width": int(dataset.latent_width),
            "num_actions": int(num_actions),
            "action_frame_count": int(action_frame_count),
            "clip_latents": int(clip_latent_count),
            "context_latents": int(args.context_latents),
            "train_rollout_latents": int(args.train_rollout_latents),
            "frame_height": int(latent_frame_height) if latent_frame_height > 0 else None,
            "frame_width": int(latent_frame_width) if latent_frame_width > 0 else None,
            "source_frame_height": int(latent_source_height) if latent_source_height > 0 else None,
            "source_frame_width": int(latent_source_width) if latent_source_width > 0 else None,
            "latent_stats_path": str(latent_stats_path) if latent_stats_path is not None else None,
            "latent_stats_version": int(latent_normalization.version) if latent_normalization is not None else None,
            "latent_normalization_scheme": latent_normalization.scheme if latent_normalization is not None else None,
            "posterior_logvar_key": posterior_logvar_key if use_posterior_history_noise else None,
            "posterior_history_noise_enabled": bool(use_posterior_history_noise),
        },
        model={
            "num_parameters": int(num_params),
            "config": model_config,
            "backend": "diffusers",
            "diffusers_version": diffusers_version,
        },
    )
    if accelerator.is_main_process:
        save_json(output_dir / "config.json", config, indent=2)

    error_buffer = ResidualErrorBuffer(args.error_buffer_size, clip_abs=args.error_buffer_clip)

    def _component_gnorms(raw_model: torch.nn.Module) -> dict[str, float]:
        target = unwrap_model(raw_model)

        def block_grad_params(blocks: torch.nn.ModuleList, name_fragment: str) -> list[torch.Tensor]:
            return [
                param for block in blocks
                for name, param in block.named_parameters()
                if name_fragment in name and param.grad is not None
            ]

        if hasattr(target, "blocks"):
            groups: dict[str, list[torch.Tensor]] = {
                "blk_attn": block_grad_params(target.blocks, "attn"),
                "blk_mlp": block_grad_params(target.blocks, "mlp"),
                "out_proj": [param for param in target.output_proj.parameters() if param.grad is not None],
                "in_proj": [param for param in target.input_proj.parameters() if param.grad is not None],
            }
            return {
                name: torch.stack([param.grad.detach().float().norm() for param in params]).norm().item()
                for name, params in groups.items() if params
            }
        groups: dict[str, list[torch.Tensor]] = {
            "enc_attn": block_grad_params(target.encoder_blocks, "attn"),
            "dec_attn": block_grad_params(target.decoder_blocks, "attn"),
            "enc_mlp": block_grad_params(target.encoder_blocks, "mlp"),
            "dec_mlp": block_grad_params(target.decoder_blocks, "mlp"),
            "out_proj": [param for param in target.output_proj.parameters() if param.grad is not None],
            "in_proj": [param for param in target.input_proj.parameters() if param.grad is not None],
        }
        if hasattr(target, "memory_blocks"):
            groups.update({
                "mem_attn": block_grad_params(target.memory_blocks, "attn"),
                "mem_mlp": block_grad_params(target.memory_blocks, "mlp"),
            })
        return {
            name: torch.stack([param.grad.detach().float().norm() for param in params]).norm().item()
            for name, params in groups.items() if params
        }

    train_iter = infinite_batches(train_loader)
    preview_length = args.context_latents + args.preview_rollout_latents
    preview_eligible = [
        (file_idx, latent_count) for file_idx, latent_count in enumerate(dataset.latent_counts)
        if latent_count >= preview_length
    ] if (video_vae is not None and palette is not None) else []
    if not preview_eligible and accelerator.is_main_process:
        console.print(f"[preview] No episode has {preview_length} latents; rollout previews disabled", markup=False)

    use_live = sys.stdout.isatty() and accelerator.is_main_process
    start_time = time.time()
    throughput_tracker = ThroughputTracker(window_steps=20)
    train_log_path = output_dir / "train_log.jsonl"

    if accelerator.is_main_process:
        console.print(f"Training on {len(train_dataset)} samples | output: {output_dir}")

    with build_progress(use_live=use_live) as progress:
        log_console = progress.console
        task = progress.add_task("Training", total=max(args.max_steps - start_step, 0), status="")
        last_loss_value = 0.0

        for step in range(start_step, args.max_steps):
            grad_norm = 0.0
            cgnorms: dict[str, float] = {}
            posterior_noise_stats = {
                "posterior_noise_frac": 0.0,
                "posterior_noise_norm": 0.0,
                "posterior_std_mean": 0.0,
            }
            log_due = should_log_step(
                step,
                start_step=start_step,
                log_interval=args.log_interval,
                max_steps=args.max_steps,
            )
            should_log = accelerator.is_main_process and log_due

            batch = next(train_iter)
            latents, actions = prepare_batch(
                batch,
                device=device,
                latent_normalization=latent_normalization,
            )

            clean_seed_latents = latents[:, :, :args.context_latents]
            seed_latents = clean_seed_latents
            target_latents = latents[:, :, args.context_latents : args.context_latents + args.train_rollout_latents]

            if args.history_noise_std > 0:
                seed_latents = seed_latents + args.history_noise_std * torch.randn_like(seed_latents)

            if use_posterior_history_noise:
                posterior_logvars = batch["posterior_logvars"].to(device, non_blocking=True).float()
                history_logvars = posterior_logvars[:, :, :args.context_latents]
                seed_latents, posterior_noise_stats = perturb_history_with_posterior_noise(
                    seed_latents,
                    history_logvars,
                    latent_normalization=latent_normalization,
                    probability=args.posterior_history_noise_prob,
                    scale=args.posterior_history_noise_scale,
                    compute_stats=should_log,
                )

            if (
                error_buffer.enabled()
                and step >= args.error_inject_start_step
                and len(error_buffer) > 0
                and random.random() < args.error_inject_prob
            ):
                perturb = error_buffer.sample(
                    batch_size=seed_latents.shape[0],
                    device=seed_latents.device,
                    dtype=seed_latents.dtype,
                    latents=args.context_latents,
                )
                if perturb is not None:
                    seed_latents = seed_latents + args.error_inject_scale * perturb

            want_tf_loss = args.architecture == "causal_ar" and args.causal_tf_loss_weight > 0.0
            rollout_out = rollout_predictions(
                model,
                seed_latents=seed_latents,
                actions=actions,
                context_latents=args.context_latents,
                rollout_latents=args.train_rollout_latents,
                autocast_ctx=accelerator.autocast,
                return_teacher_forced=want_tf_loss,
            )
            if want_tf_loss:
                pred_latents, tf_preds = rollout_out  # type: ignore[misc]
            else:
                pred_latents = rollout_out  # type: ignore[assignment]
                tf_preds = None

            rollout_loss = compute_prediction_loss(
                pred_latents,
                target_latents,
                loss_type=args.loss,
                huber_delta=args.huber_delta,
            )
            tf_loss_tensor: torch.Tensor | None = None
            if want_tf_loss and tf_preds is not None and tf_preds.shape[2] > 0:
                tf_targets = clean_seed_latents[:, :, 1:]
                warmup = min(max(int(args.causal_tf_warmup_latents), 0), max(int(tf_preds.shape[2]) - 1, 0))
                tf_loss_tensor = compute_prediction_loss(
                    tf_preds[:, :, warmup:],
                    tf_targets[:, :, warmup:],
                    loss_type=args.loss,
                    huber_delta=args.huber_delta,
                )
                loss = rollout_loss + float(args.causal_tf_loss_weight) * tf_loss_tensor
            else:
                loss = rollout_loss

            if not torch.isfinite(loss):
                optimizer.zero_grad(set_to_none=True)
                error_buffer.clear()
                advance_progress(progress, task, status=f"loss=nonfinite(skip) lr={lr_scheduler.get_last_lr()[0]:.2e}")
                continue

            accelerator.backward(loss)
            grad_norm_tensor = accelerator.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip)

            if should_log:
                grad_norm = grad_norm_tensor.item()
                cgnorms = _component_gnorms(accelerator.unwrap_model(model))

            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            lr_scheduler.step()

            if should_log:
                loss_value = loss.item()
                last_loss_value = loss_value
            else:
                loss_value = last_loss_value
            with torch.no_grad():
                residual = pred_latents.detach() - target_latents.detach()
                error_buffer.add_batch(residual)

            samples_per_second, steps_per_second = throughput_tracker.update(
                samples=latents.shape[0] * accelerator.num_processes,
            )
            advance_progress(
                progress,
                task,
                status=(
                    f"loss={loss_value:.5f} lr={lr_scheduler.get_last_lr()[0]:.2e}"
                    + f" errbuf={len(error_buffer)}"
                    + f" sps={samples_per_second:.1f}"
                ) if (should_log or step == start_step) else None,
            )

            if should_log:
                with torch.no_grad():
                    pred_f = pred_latents.detach().float()
                    target_f = target_latents.detach().float()
                    residual_f = pred_f - target_f
                    mse = F.mse_loss(pred_f, target_f).item()
                    mae = F.l1_loss(pred_f, target_f).item()
                    pred_norm = pred_f.norm(dim=1).mean().item()
                    target_norm = target_f.norm(dim=1).mean().item()
                    residual_norm = residual_f.norm(dim=1).mean().item()

                train_entry: dict = {
                    "type": "train",
                    "step": step,
                    "elapsed_s": round(time.time() - start_time, 1),
                    "loss": loss_value,
                    "rollout_loss": rollout_loss.item(),
                    **({"tf_loss": tf_loss_tensor.item()} if tf_loss_tensor is not None else {}),
                    "mse": mse,
                    "mae": mae,
                    "grad_norm": grad_norm,
                    **{f"grad_norm_{name}": value for name, value in cgnorms.items()},
                    "lr": float(lr_scheduler.get_last_lr()[0]),
                    "pred_norm": pred_norm,
                    "target_norm": target_norm,
                    "residual_norm": residual_norm,
                    **posterior_noise_stats,
                    "error_buffer_size": len(error_buffer),
                    "samples_per_sec": round(samples_per_second, 1),
                    "steps_per_sec": round(steps_per_second, 2),
                }
                train_entry.update(gpu_stats(device))
                metrics.append(train_entry)
                with train_log_path.open("a") as handle:
                    handle.write(json.dumps(train_entry) + "\n")
                if not use_live:
                    log_console.print(
                        f"step={step:06d} loss={train_entry['loss']:.5f} "
                        f"mse={train_entry['mse']:.5f} lr={train_entry['lr']:.2e} "
                        f"sps={samples_per_second:.1f}"
                    )

            eval_due = eval_loader is not None and is_periodic_event_due(
                step,
                interval=args.eval_interval,
                max_steps=args.max_steps,
            )
            should_checkpoint = is_periodic_event_due(
                step,
                interval=args.checkpoint_interval,
                max_steps=args.max_steps,
            )
            preview_interval = args.preview_interval or args.eval_interval
            preview_due = is_periodic_event_due(
                step,
                interval=preview_interval,
                max_steps=args.max_steps,
            )
            if eval_due or should_checkpoint or preview_due:
                accelerator.wait_for_everyone()

            eval_line: str | None = None
            if eval_due and accelerator.is_main_process:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                eval_metrics = evaluate(
                    model,
                    loader=eval_loader,
                    device=device,
                    context_latents=args.context_latents,
                    rollout_latents=args.train_rollout_latents,
                    accelerator=accelerator,
                    loss_type=args.loss,
                    huber_delta=args.huber_delta,
                    latent_normalization=latent_normalization,
                )
                eval_metrics["type"] = "eval"
                eval_metrics["step"] = step
                eval_metrics["elapsed_s"] = round(time.time() - start_time, 1)
                eval_metrics["lr"] = float(lr_scheduler.get_last_lr()[0])
                eval_metrics["train_grad_norm"] = grad_norm
                metrics.append(eval_metrics)

                eval_line = (
                    f"eval step={step:06d} loss={eval_metrics['loss']:.6f} "
                    f"mse={eval_metrics['mse']:.6f} mae={eval_metrics['mae']:.6f} "
                    f"gnorm={grad_norm:.2f}"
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
                    eval_line += f" | best={best_eval:.6f}"
                save_metrics_json(output_dir / "metrics.json", metrics)
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            if should_checkpoint and accelerator.is_main_process:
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

            if preview_due and accelerator.is_main_process and preview_eligible:
                preview_model = unwrap_model(model)
                was_training = preview_model.training
                preview_model.eval()
                with torch.no_grad():
                    try:
                        t0_preview = time.perf_counter()
                        episode_index, episode_latent_count = random.choice(preview_eligible)
                        clip_start_latent = random.randint(0, episode_latent_count - preview_length)
                        preview_clip = dataset.get_clip(episode_index, clip_start_latent, preview_length)
                        reference_latents, reference_actions = prepare_batch(
                            {
                                "latents": preview_clip["latents"].unsqueeze(0),
                                "actions": preview_clip["actions"].unsqueeze(0),
                            },
                            device=device,
                            latent_normalization=latent_normalization,
                        )
                        seed = reference_latents[:, :, :args.context_latents]
                        t0_rollout = time.perf_counter()
                        rollout_latents = torch.cat(
                            (
                                seed,
                                rollout_predictions(
                                    preview_model,
                                    seed_latents=seed,
                                    actions=reference_actions,
                                    context_latents=args.context_latents,
                                    rollout_latents=args.preview_rollout_latents,
                                    autocast_ctx=accelerator.autocast,
                                ),
                            ),
                            dim=2,
                        )
                        if torch.cuda.is_available():
                            torch.cuda.synchronize()
                        t_rollout = time.perf_counter() - t0_rollout

                        def denormalize_for_preview(latents: torch.Tensor) -> torch.Tensor:
                            return latent_normalization.denormalize(latents) if latent_normalization else latents

                        t0_decode = time.perf_counter()
                        rollout_frame_indices = latents_to_frame_indices(
                            video_vae,
                            denormalize_for_preview(rollout_latents),
                            accelerator=accelerator,
                        )
                        reference_frame_indices = latents_to_frame_indices(
                            video_vae,
                            denormalize_for_preview(reference_latents),
                            accelerator=accelerator,
                        )
                        if torch.cuda.is_available():
                            torch.cuda.synchronize()
                        t_decode = time.perf_counter() - t0_decode

                        t0_save = time.perf_counter()
                        out_path = preview_path(output_dir, split="rollout", step=step)
                        save_rollout_preview(
                            out_path,
                            frames_gt=reference_frame_indices[0, args.context_latents:],
                            frames_pred=rollout_frame_indices[0, args.context_latents:],
                            palette=palette,
                        )
                        t_save = time.perf_counter() - t0_save
                        t_preview = time.perf_counter() - t0_preview
                        log_console.print(
                            f"[rollout] {t_preview:.1f}s total "
                            f"(latents={preview_length} ctx={args.context_latents} pred={args.preview_rollout_latents} "
                            f"rollout={t_rollout:.1f}s decode={t_decode:.1f}s save={t_save:.1f}s) -> {out_path}",
                            markup=False,
                        )
                        del rollout_latents, rollout_frame_indices, reference_frame_indices, reference_latents, reference_actions
                    except torch.cuda.OutOfMemoryError:
                        log_console.print("[rollout] Skipped due to CUDA OOM", markup=False)
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    finally:
                        preview_model.train(was_training)

            if eval_due or should_checkpoint or preview_due:
                accelerator.wait_for_everyone()

    if accelerator.is_main_process:
        save_metrics_json(output_dir / "metrics.json", metrics)
        console.print(f"Training complete. Best eval loss={best_eval:.6f}")


if __name__ == "__main__":
    main()