#!/usr/bin/env python3
"""Train VideoLatentDiT (Diffusers backend) with Accelerate.

- Accelerator replaces manual torch.autocast / GradScaler boilerplate.
    Pass --mixed-precision bf16 (default), fp16, or no.
- Single .pt checkpoint files (best.pt / latest.pt) containing model,
    optimizer, scheduler, and metadata — matching the video VAE convention.
- Optional shifted logit-normal timestep sampler (--timestep-sampler logit_normal)
    concentrates training on mid-range noise levels, which improves sample quality.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import diffusers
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
    FLOW_SAMPLERS,
    LatentNormalization,
    denoise_future_segment as _denoise_future_segment,
    is_readable as _is_readable,
    load_json as _load_json,
    load_latent_normalization,
    load_latent_stats_path as _load_latent_stats_path,
    load_video_vae,
)
from src.models.video_dit import VideoLatentDiTDiffusers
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
# Timestep sampling
# ---------------------------------------------------------------------------

class UniformTimestepSampler:
    def sample(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return torch.rand(batch_size, device=device, dtype=dtype)


class LogitNormalTimestepSampler:
    """Shifted logit-normal sampler that concentrates on mid-range noise levels.

    Ported from LTX-2/packages/ltx-trainer/src/ltx_trainer/timestep_samplers.py.
    """

    def __init__(self, std: float = 1.0, eps: float = 1e-3, uniform_prob: float = 0.1) -> None:
        self.std = std
        self.eps = eps
        self.uniform_prob = uniform_prob
        self._p999 = 3.0902 * std
        self._p005 = -2.5758 * std

    def sample(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        normal = torch.randn(batch_size, device=device) * self.std
        logitnormal = torch.sigmoid(normal)

        p999 = torch.sigmoid(torch.tensor(self._p999, device=device))
        p005 = torch.sigmoid(torch.tensor(self._p005, device=device))

        raw = (logitnormal - p005) / (p999 - p005)
        stretched = torch.where(raw >= self.eps, raw, 2 * self.eps - raw).clamp(0, 1)

        uniform = (1 - self.eps) * torch.rand(batch_size, device=device) + self.eps
        mask = torch.rand(batch_size, device=device) > self.uniform_prob
        return torch.where(mask, stretched, uniform).to(dtype)


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train VideoLatentDiT with Accelerate.")
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)

    parser.add_argument("--disable-latent-normalization", action="store_true")
    parser.add_argument(
        "--disable-posterior-logvars",
        action="store_true",
        help="Disable VAE posterior-logvar context-latent noise perturbation.",
    )

    parser.add_argument("--context-latents", type=int, default=255)
    parser.add_argument(
        "--train-rollout-latents",
        type=int,
        default=4,
        help="Self-conditioned future latents to train per sample.",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=min(os.cpu_count() or 1, 16))

    parser.add_argument("--max-steps", type=int, required=True)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.001)
    add_optimizer_args(parser)
    parser.add_argument("--warmup-steps", type=int, default=1000)

    parser.add_argument("--eval-samples", type=int, default=64)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--eval-rollout-latents", type=int, default=8,
                        help="Autoregressive rollout horizon measured during eval (0 disables).")
    parser.add_argument("--eval-rollout-samples", type=int, default=8,
                        help="Maximum eval samples used for autoregressive rollout metrics.")
    parser.add_argument("--eval-rollout-ode-steps", type=int, default=4,
                        help="Flow ODE steps per latent for eval rollout metrics.")
    parser.add_argument(
        "--eval-rollout-ode-sampler",
        type=str,
        choices=FLOW_SAMPLERS,
        default="euler",
        help="Flow ODE sampler used for eval rollout metrics.",
    )
    parser.add_argument("--log-interval", type=int, default=20)
    parser.add_argument("--eval-interval", type=int, default=2000)
    parser.add_argument("--checkpoint-interval", type=int, default=1000)

    parser.add_argument("--d-model", type=int, default=384)
    parser.add_argument("--action-dim", type=int, default=32)
    parser.add_argument("--num-layers", type=int, default=8, help="Sets encoder and decoder layers to half this value each.")
    parser.add_argument("--num-encoder-layers", type=int, default=None)
    parser.add_argument("--num-decoder-layers", type=int, default=None)
    parser.add_argument("--num-heads", type=int, default=16)
    parser.add_argument("--mlp-ratio", type=float, default=4.0)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument(
        "--position-encoding",
        type=str,
        choices=["learned", "temporal_rope"],
        default="temporal_rope",
        help="Video-token temporal position strategy: current learned slot embeddings or temporal RoPE in attention.",
    )
    parser.add_argument(
        "--spatial-position-encoding",
        type=str,
        choices=["learned", "rope"],
        default="rope",
        help="Video-token spatial position strategy: learned residual coordinate projection or Q/K-only 2D RoPE.",
    )
    parser.add_argument(
        "--action-position-encoding",
        type=str,
        choices=["learned", "temporal_rope"],
        default="temporal_rope",
        help="Action-token temporal position strategy used by action cross-attention.",
    )

    parser.add_argument("--flow-loss", type=str, choices=["mse", "huber"], default="mse")
    parser.add_argument("--huber-delta", type=float, default=0.03)
    parser.add_argument("--grad-clip", type=float, default=10.0)

    parser.add_argument("--timestep-sampler", type=str, choices=["uniform", "logit_normal"],
                        default="logit_normal")

    parser.add_argument(
        "--error-buffer-size", type=int, default=1024,
        help="Residual clips retained for history perturbation.",
    )
    parser.add_argument("--error-inject-prob", type=float, default=0.1)
    parser.add_argument("--error-inject-scale", type=float, default=0.05)
    parser.add_argument("--error-inject-start-step", type=int, default=2000)
    parser.add_argument("--error-buffer-clip", type=float, default=3.0)

    parser.add_argument(
        "--posterior-history-noise-prob",
        type=float,
        default=0.25,
        help=(
            "Per-sample probability of perturbing context latents using VAE posterior std, "
            "while keeping clean posterior means as future targets."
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

    parser.add_argument("--preview-ode-steps", type=int, default=8)
    parser.add_argument(
        "--preview-ode-sampler",
        type=str,
        choices=FLOW_SAMPLERS,
        default="euler",
        help="Flow ODE sampler used for autoregressive rollout previews.",
    )
    parser.add_argument("--preview-interval", type=int, default=None,
                        help="Steps between rollout previews (default: eval-interval).")
    parser.add_argument("--preview-rollout-latents", type=int, default=64,
                        help="Total latents to generate via autoregressive rollout.")

    parser.add_argument("--mixed-precision", type=str, default="bf16",
                        choices=["no", "fp16", "bf16"],
                        help="Mixed precision mode passed to Accelerator.")
    parser.add_argument("--compile", action="store_true", default=True)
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
    if args.eval_rollout_latents < 0:
        parser.error("--eval-rollout-latents must be >= 0")
    if args.eval_rollout_samples < 0:
        parser.error("--eval-rollout-samples must be >= 0")
    if args.eval_rollout_ode_steps < 1:
        parser.error("--eval-rollout-ode-steps must be >= 1")
    if not (0.0 <= args.error_inject_prob <= 1.0):
        parser.error("--error-inject-prob must be in [0, 1]")
    if args.error_inject_scale < 0.0:
        parser.error("--error-inject-scale must be >= 0")

    default_half = (args.num_layers // 2)
    if args.num_encoder_layers is None:
        args.num_encoder_layers = default_half
    if args.num_decoder_layers is None:
        args.num_decoder_layers = default_half
    if args.num_encoder_layers <= 0:
        parser.error("--num-encoder-layers must be > 0")
    if args.num_decoder_layers <= 0:
        parser.error("--num-decoder-layers must be > 0")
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
        p = Path(args.data_dir).resolve()
        if not p.is_dir():
            raise FileNotFoundError(f"Dataset directory not found: {p}")
        return p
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
        data_dir=data_dir, latent_meta=latent_meta,
        project_root=PROJECT_ROOT, disable=disable,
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


def sample_flow_target(
    x0: torch.Tensor, t_sampler: UniformTimestepSampler | LogitNormalTimestepSampler
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Linear flow matching: x_t = (1-t)*x0 + t*eps,  v* = eps - x0."""
    t = t_sampler.sample(x0.shape[0], device=x0.device, dtype=x0.dtype)
    eps = torch.randn_like(x0)
    t_b = t.view(x0.shape[0], 1, 1, 1, 1)
    x_t = (1.0 - t_b) * x0 + t_b * eps
    return x_t, eps - x0, t, eps


def compute_flow_loss(
    pred: torch.Tensor, target: torch.Tensor, *, loss_type: str, huber_delta: float
) -> torch.Tensor:
    if loss_type == "mse":
        return F.mse_loss(pred, target)
    return F.smooth_l1_loss(pred, target, beta=huber_delta)


def build_video_latent_dit(*, model_config: dict) -> torch.nn.Module:
    return VideoLatentDiTDiffusers(**model_config)


# ---------------------------------------------------------------------------
# Checkpoint save / load (safetensors + JSON config)
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Inference utilities
# ---------------------------------------------------------------------------

def denoise_future_segment(
    model: torch.nn.Module,
    *,
    history_latents: torch.Tensor,
    actions: torch.Tensor,
    ode_steps: int,
    ode_sampler: str = "heun",
    accelerator: Accelerator,
) -> torch.Tensor:
    return _denoise_future_segment(
        unwrap_model(model),
        history_latents=history_latents,
        actions=actions,
        ode_steps=ode_steps,
        ode_sampler=ode_sampler,
        autocast_ctx=accelerator.autocast,
    )


@torch.no_grad()
def autoregressive_rollout(
    model: torch.nn.Module,
    *,
    seed_latents: torch.Tensor,
    all_actions: torch.Tensor,
    context_latents: int,
    total_latents: int,
    ode_steps: int,
    ode_sampler: str = "heun",
    accelerator: Accelerator,
) -> torch.Tensor:
    """Autoregressively roll out latent timesteps.

    *seed_latents* provides the initial ``context_latents`` of real data.
    At each step, the last ``context_latents`` generated latents become the
    new history and one future latent is predicted via ODE integration.
    *all_actions* must cover ``total_latents``.
    """
    generated = seed_latents  # (B, C, context_latents, H, W)
    while generated.shape[2] < total_latents:
        generated_latent_count = generated.shape[2]
        step_future = 1
        history = generated[:, :, -context_latents:]
        abs_start = generated_latent_count - context_latents
        abs_end = generated_latent_count + step_future
        step_actions = all_actions[:, abs_start:abs_end]
        pred = denoise_future_segment(
            model,
            history_latents=history,
            actions=step_actions,
            ode_steps=ode_steps,
            ode_sampler=ode_sampler,
            accelerator=accelerator,
        )
        generated = torch.cat([generated, pred], dim=2)
    return generated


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
    """Save a rollout preview: GT (left column) and prediction (right column).

    Each row shows one predicted timestep with ground truth on the left and
    the model's prediction on the right.  GT timesteps beyond the available
    length are rendered as dark-gray placeholders.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    pal = (palette.detach().cpu().clamp(0, 1).numpy() * 255).astype(np.uint8)
    gt = pal[frames_gt.cpu().numpy()]        # (T_gt, H, W, 3)
    pred = pal[frames_pred.cpu().numpy()]    # (T, H, W, 3)
    T = pred.shape[0]
    T_gt = gt.shape[0]
    H, W = pred.shape[1], pred.shape[2]
    blank = np.full((H, W, 3), 32, dtype=np.uint8)

    rows = []
    for t in range(T):
        gt_frame = gt[t] if t < T_gt else blank
        rows.append(np.concatenate([gt_frame, pred[t]], axis=1))
    Image.fromarray(np.concatenate(rows, axis=0)).save(path)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate(
    model: torch.nn.Module,
    *,
    loader: DataLoader,
    device: torch.device,
    context_latents: int,
    eval_rollout_latents: int,
    eval_rollout_samples: int,
    eval_rollout_ode_steps: int,
    eval_rollout_ode_sampler: str,
    accelerator: Accelerator,
    loss_type: str,
    huber_delta: float,
    latent_normalization: LatentNormalization | None,
    t_sampler: UniformTimestepSampler | LogitNormalTimestepSampler,
) -> dict[str, float]:
    # Unwrap DDP and torch.compile to avoid DDP collective ops or shape-specific
    # recompilation when only rank 0 runs evaluation.
    raw_model = unwrap_model(model)
    raw_model.eval()
    flow_losses: list[float] = []
    x0_mses: list[float] = []
    rollout_seen = 0
    rollout_mse_sum: torch.Tensor | None = None
    rollout_mae_sum: torch.Tensor | None = None
    with torch.no_grad():
        for batch in loader:
            latents, actions = prepare_batch(
                batch,
                device=device,
                latent_normalization=latent_normalization,
            )
            history = latents[:, :, :context_latents]
            future = latents[:, :, context_latents:context_latents + 1]
            if future.shape[2] != 1:
                raise ValueError(
                    f"Diffusers evaluation expects one future latent, got {future.shape[2]}"
                )
            step_actions = actions[:, :context_latents + 1]
            noisy_future, v_target, t, eps = sample_flow_target(future, t_sampler)
            model_input = torch.cat((history, noisy_future), dim=2)

            with accelerator.autocast():
                v_pred = raw_model(model_input, step_actions, t)

            flow_losses.append(
                compute_flow_loss(v_pred, v_target, loss_type=loss_type, huber_delta=huber_delta).item()
            )
            x0_mses.append(F.mse_loss(eps - v_pred, future).item())

            rollout_count = min(
                int(eval_rollout_latents),
                max(int(latents.shape[2]) - context_latents, 0),
            )
            if eval_rollout_samples > 0 and rollout_count > 0 and rollout_seen < eval_rollout_samples:
                take = min(int(latents.shape[0]), eval_rollout_samples - rollout_seen)
                rollout_seed = history[:take]
                rollout_actions = actions[:take, :context_latents + rollout_count]
                rollout_target = latents[:take, :, context_latents:context_latents + rollout_count]
                rollout_latents = autoregressive_rollout(
                    raw_model,
                    seed_latents=rollout_seed,
                    all_actions=rollout_actions,
                    context_latents=context_latents,
                    total_latents=context_latents + rollout_count,
                    ode_steps=eval_rollout_ode_steps,
                    ode_sampler=eval_rollout_ode_sampler,
                    accelerator=accelerator,
                )[:, :, context_latents:]
                rollout_error = (rollout_latents.float() - rollout_target.float())
                per_t_mse = rollout_error.square().mean(dim=(0, 1, 3, 4)).cpu()
                per_t_mae = rollout_error.abs().mean(dim=(0, 1, 3, 4)).cpu()
                if rollout_mse_sum is None:
                    rollout_mse_sum = torch.zeros(rollout_count, dtype=torch.float64)
                    rollout_mae_sum = torch.zeros(rollout_count, dtype=torch.float64)
                assert rollout_mae_sum is not None
                rollout_mse_sum[:rollout_count] += per_t_mse.to(torch.float64) * take
                rollout_mae_sum[:rollout_count] += per_t_mae.to(torch.float64) * take
                rollout_seen += take

    raw_model.train()
    if not flow_losses:
        return {"flow_loss": 0.0, "x0_mse": 0.0}
    metrics = {"flow_loss": float(np.mean(flow_losses)), "x0_mse": float(np.mean(x0_mses))}
    if rollout_seen > 0 and rollout_mse_sum is not None and rollout_mae_sum is not None:
        rollout_mse = rollout_mse_sum / float(rollout_seen)
        rollout_mae = rollout_mae_sum / float(rollout_seen)
        metrics["rollout_samples"] = int(rollout_seen)
        metrics["rollout_latents"] = int(rollout_mse.numel())
        metrics["rollout_mse"] = float(rollout_mse.mean().item())
        metrics["rollout_mae"] = float(rollout_mae.mean().item())
        metrics["rollout_terminal_mse"] = float(rollout_mse[-1].item())
        for idx, value in enumerate(rollout_mse.tolist(), start=1):
            metrics[f"rollout_mse_t{idx:03d}"] = float(value)
        for idx, value in enumerate(rollout_mae.tolist(), start=1):
            metrics[f"rollout_mae_t{idx:03d}"] = float(value)
    return metrics


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    max_future_latents = max(args.train_rollout_latents, args.eval_rollout_latents, 1)
    clip_latent_count = args.context_latents + max_future_latents

    data_dir = _resolve_data_dir(args)
    output_dir = make_output_dir(
        project_root=PROJECT_ROOT,
        output_dir=args.output_dir,
        resume_from=args.resume_from,
        run_name=args.run_name,
        default_prefix="video_latent_dit",
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    runtime = create_accelerator_runtime(
        output_dir=output_dir,
        mixed_precision=args.mixed_precision,
        gradient_accumulation_steps=1,
        find_unused_parameters=False,
    )
    accelerator = runtime.accelerator
    device = accelerator.device

    if torch.cuda.is_available():
        configure_cuda_runtime(matmul_precision="high")

    system_info = collect_system_info()
    if accelerator.is_main_process:
        print_system_info(system_info)

    # ------------------------------------------------------------------
    # Dataset
    # ------------------------------------------------------------------
    latent_meta: dict | None = None
    latent_meta_path = data_dir / "latent_config.json"
    if latent_meta_path.is_file():
        latent_meta = _load_json(latent_meta_path)

    posterior_logvar_key = (
        args.posterior_logvar_key
        or (str(latent_meta.get("posterior_logvar_key")) if latent_meta is not None and latent_meta.get("posterior_logvar_key") else None)
        or "logvars"
    )
    use_posterior_history_noise = not args.disable_posterior_logvars and posterior_noise_enabled(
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
            "--posterior-history-noise-scale 0 or pass --disable-posterior-logvars."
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

    # ------------------------------------------------------------------
    # Latent normalization
    # ------------------------------------------------------------------
    latent_channels = int(dataset.latent_channels)
    latent_stats_path = load_latent_stats_path(
        data_dir=data_dir, latent_meta=latent_meta,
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

    # ------------------------------------------------------------------
    # Palette and preview VAE
    # ------------------------------------------------------------------
    palette: torch.Tensor | None = None
    video_vae: torch.nn.Module | None = None
    palette_path = data_dir / "palette.json"
    if palette_path.is_file():
        palette = load_palette_tensor(data_dir)
    elif accelerator.is_main_process:
        console.print(
            f"[preview] Palette not found at {palette_path}; previews disabled",
            markup=False,
        )

    vae_ckpt = latent_meta.get("video_vae_checkpoint") if latent_meta is not None else None
    vae_cfg = latent_meta.get("video_vae_config_path") if latent_meta is not None else None
    vae_ckpt_path = _resolve_path(vae_ckpt, config_dir=data_dir)
    vae_cfg_path = _resolve_path(vae_cfg, config_dir=data_dir)
    if not _is_readable(vae_cfg_path) and _is_readable(vae_ckpt_path):
        sibling = vae_ckpt_path.parent / "config.json"
        if sibling.is_file():
            vae_cfg_path = sibling
    if accelerator.is_main_process:
        console.print(
            f"[preview] Resolved VAE checkpoint: {vae_ckpt_path}",
            markup=False,
        )
        console.print(
            f"[preview] Resolved VAE config: {vae_cfg_path}",
            markup=False,
        )
    if _is_readable(vae_ckpt_path) and _is_readable(vae_cfg_path):
        try:
            video_vae, vae_summary = load_video_vae(
                checkpoint_path=vae_ckpt_path, config_path=vae_cfg_path,
                num_colors=int(palette.shape[0]) if palette is not None else None,
                device=device,
            )
            if accelerator.is_main_process:
                console.print("[preview] Loaded video VAE for preview generation", markup=False)
        except Exception as exc:
            if accelerator.is_main_process:
                console.print(
                    f"[preview] Failed to load VAE ({exc}); previews disabled",
                    markup=False,
                )
    elif accelerator.is_main_process:
        console.print(
            "[preview] Missing readable VAE checkpoint/config; previews disabled",
            markup=False,
        )

    # ------------------------------------------------------------------
    # Actions metadata
    # ------------------------------------------------------------------
    actions_path = data_dir / "actions.json"
    if not actions_path.is_file():
        raise FileNotFoundError(f"Missing actions metadata: {actions_path}")
    actions_info = _load_json(actions_path)
    num_actions = int(actions_info.get("num_actions", 0))
    if num_actions <= 0:
        raise ValueError(f"Invalid num_actions in {actions_path}")
    action_values_meta = actions_info.get("reduced_to_original_value")
    action_values = (
        [int(v) for v in action_values_meta]
        if action_values_meta is not None
        else list(range(num_actions))
    )
    if accelerator.is_main_process:
        console.print(f"[actions] num_actions={num_actions}")
        console.print(f"[actions] action_frame_count={action_frame_count}")

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------
    model_config = dict(
        latent_channels=latent_channels,
        num_actions=num_actions,
        action_frame_count=action_frame_count,
        action_dim=args.action_dim,
        action_values=action_values,
        d_model=args.d_model,
        num_encoder_layers=args.num_encoder_layers,
        num_decoder_layers=args.num_decoder_layers,
        num_heads=args.num_heads,
        mlp_ratio=args.mlp_ratio,
        dropout=args.dropout,
        max_latents=clip_latent_count,
        position_encoding=args.position_encoding,
        spatial_position_encoding=args.spatial_position_encoding,
        action_position_encoding=args.action_position_encoding,
    )
    model: torch.nn.Module = build_video_latent_dit(model_config=model_config).to(device)
    if args.gradient_checkpointing:
        model.set_gradient_checkpointing(True)
    diffusers_version = str(diffusers.__version__)
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if accelerator.is_main_process:
        console.print(f"[model] encoder-decoder backend=diffusers diffusers={diffusers_version}")
        console.print(f"[model] {num_params:,} trainable parameters")

    # Compilation strategy:
    # - Single-GPU: compile here before accelerator.prepare().
    # - Multi-GPU: skip manual compile; use `accelerate launch --dynamo_backend inductor`
    #   which applies torch.compile during accelerator.prepare() in the correct DDP order.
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

    # ------------------------------------------------------------------
    # Optimizer + scheduler
    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    # Accelerator prepare
    # ------------------------------------------------------------------
    model, optimizer, train_loader = accelerator.prepare(model, optimizer, train_loader)

    # Disable buffer broadcasting — the only buffer (action_bit_lut) is a
    # constant lookup table identical on every rank.  DDP broadcasts buffers
    # on each forward pass, which causes NCCL deadlocks when rank-0-only
    # code (eval/checkpoint) runs between forward calls.
    if hasattr(model, "broadcast_buffers"):
        model.broadcast_buffers = False

    # ------------------------------------------------------------------
    # Resume
    # ------------------------------------------------------------------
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
                console.print(
                    f"[max-steps] Already at step {start_step} >= {args.max_steps}. Nothing to do."
                )
            return

    # ------------------------------------------------------------------
    # Timestep sampler
    # ------------------------------------------------------------------
    t_sampler: UniformTimestepSampler | LogitNormalTimestepSampler = (
        LogitNormalTimestepSampler() if args.timestep_sampler == "logit_normal"
        else UniformTimestepSampler()
    )

    # ------------------------------------------------------------------
    # Save training config
    # ------------------------------------------------------------------
    config = build_trainer_config(
        model_name="video_latent_dit",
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
            "eval_rollout_latents": int(args.eval_rollout_latents),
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

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    def _component_gnorms(raw_model: torch.nn.Module) -> dict[str, float]:
        groups: dict[str, list[torch.Tensor]] = {
            "enc_attn": [
                p for b in raw_model.encoder_blocks
                for name, p in b.named_parameters()
                if "attn" in name and p.grad is not None
            ],
            "dec_attn": [
                p for b in raw_model.decoder_blocks
                for name, p in b.named_parameters()
                if "attn" in name and p.grad is not None
            ],
            "enc_mlp": [
                p for b in raw_model.encoder_blocks
                for name, p in b.named_parameters()
                if "mlp" in name and p.grad is not None
            ],
            "dec_mlp": [
                p for b in raw_model.decoder_blocks
                for name, p in b.named_parameters()
                if "mlp" in name and p.grad is not None
            ],
            "out_proj": [p for p in raw_model.output_proj.parameters() if p.grad is not None],
            "in_proj":  [p for p in raw_model.input_proj.parameters()  if p.grad is not None],
        }
        return {
            k: torch.stack([p.grad.detach().float().norm() for p in ps]).norm().item()
            for k, ps in groups.items() if ps
        }

    train_iter = infinite_batches(train_loader)

    # Identify episodes long enough for a full rollout preview.
    _preview_length = args.context_latents + args.preview_rollout_latents
    _preview_eligible = [
        (fi, lc) for fi, lc in enumerate(dataset.latent_counts)
        if lc >= _preview_length
    ] if (video_vae is not None and palette is not None) else []
    if not _preview_eligible and accelerator.is_main_process:
        console.print(
            f"[preview] No episode has {_preview_length} latents; rollout previews disabled",
            markup=False,
        )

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

            history = latents[:, :, :args.context_latents]
            future = latents[:, :, args.context_latents:args.context_latents + args.train_rollout_latents]
            if future.shape[2] != args.train_rollout_latents:
                raise ValueError(
                    f"Diffusers training expects {args.train_rollout_latents} future latents, got {future.shape[2]}"
                )

            if use_posterior_history_noise:
                posterior_logvars = batch["posterior_logvars"].to(device, non_blocking=True).float()
                history_logvars = posterior_logvars[:, :, :args.context_latents]
                history, posterior_noise_stats = perturb_history_with_posterior_noise(
                    history,
                    history_logvars,
                    latent_normalization=latent_normalization,
                    probability=args.posterior_history_noise_prob,
                    scale=args.posterior_history_noise_scale,
                    compute_stats=should_log,
                )

            # Optional history perturbation
            if (
                error_buffer.enabled()
                and step >= args.error_inject_start_step
                and len(error_buffer) > 0
                and random.random() < args.error_inject_prob
            ):
                perturb = error_buffer.sample(
                    batch_size=history.shape[0],
                    device=history.device,
                    dtype=history.dtype,
                    latents=args.context_latents,
                )
                if perturb is not None:
                    history = history + args.error_inject_scale * perturb

            rollout_losses: list[torch.Tensor] = []
            rollout_x0_mses: list[torch.Tensor] = []
            rollout_residuals: list[torch.Tensor] = []
            log_v_pred: torch.Tensor | None = None
            log_v_target: torch.Tensor | None = None
            log_t: torch.Tensor | None = None
            log_eps: torch.Tensor | None = None
            log_future: torch.Tensor | None = None
            step_history = history
            for rollout_index in range(args.train_rollout_latents):
                step_future = future[:, :, rollout_index:rollout_index + 1]
                noisy_future, v_target, t, eps = sample_flow_target(step_future, t_sampler)
                model_input = torch.cat((step_history, noisy_future), dim=2)
                step_actions = actions[:, rollout_index:rollout_index + args.context_latents + 1]

                with accelerator.autocast():
                    v_pred = model(
                        model_input,
                        step_actions,
                        t,
                    )
                    step_loss = compute_flow_loss(
                        v_pred,
                        v_target,
                        loss_type=args.flow_loss,
                        huber_delta=args.huber_delta,
                    )
                x0_pred = eps - v_pred
                rollout_losses.append(step_loss)
                rollout_x0_mses.append(F.mse_loss(x0_pred.float(), step_future.float()).detach())
                rollout_residuals.append((x0_pred - step_future).detach())
                if rollout_index == 0:
                    log_v_pred = v_pred
                    log_v_target = v_target
                    log_t = t
                    log_eps = eps
                    log_future = step_future
                step_history = torch.cat((step_history[:, :, 1:], x0_pred.detach()), dim=2)
            loss = torch.stack(rollout_losses).mean()

            if not torch.isfinite(loss):
                optimizer.zero_grad(set_to_none=True)
                error_buffer.clear()
                advance_progress(
                    progress,
                    task,
                    status=f"loss=nonfinite(skip) lr={lr_scheduler.get_last_lr()[0]:.2e}",
                )
                continue

            accelerator.backward(loss)
            grad_norm_tensor = accelerator.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip)

            if should_log:
                grad_norm = grad_norm_tensor.item()
                raw = accelerator.unwrap_model(model)
                cgnorms = _component_gnorms(raw)

            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            lr_scheduler.step()
            if should_log:
                loss_value = loss.item()
                last_loss_value = loss_value
            else:
                loss_value = last_loss_value
            with torch.no_grad():
                error_buffer.add_batch(torch.cat(rollout_residuals, dim=2))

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
                ),
            )

            if should_log:
                assert log_v_pred is not None
                assert log_v_target is not None
                assert log_t is not None
                assert log_eps is not None
                assert log_future is not None
                with torch.no_grad():
                    vp = log_v_pred.detach().float()
                    vt = log_v_target.detach().float()
                    v_pred_norm = vp.norm(dim=1).mean().item()
                    v_target_norm = vt.norm(dim=1).mean().item()

                    # x0 reconstruction MSE (same formula as eval)
                    x0_mse = torch.stack(rollout_x0_mses).mean().item()
                    rollout_terminal_x0_mse = rollout_x0_mses[-1].item()

                    # Cosine similarity between predicted and target velocity
                    vp_flat = vp.flatten(start_dim=1)
                    vt_flat = vt.flatten(start_dim=1)
                    cos_sim = F.cosine_similarity(vp_flat, vt_flat, dim=1).mean().item()

                    # Loss stratified by timestep third (early/mid/late)
                    t_vals = log_t.detach().float()
                    loss_per_sample = (vp - vt).pow(2).flatten(start_dim=1).mean(dim=1)
                    t_low = t_vals < 1.0 / 3.0
                    t_mid = (t_vals >= 1.0 / 3.0) & (t_vals < 2.0 / 3.0)
                    t_high = t_vals >= 2.0 / 3.0
                    loss_t_early = loss_per_sample[t_low].mean().item() if t_low.any() else None
                    loss_t_mid = loss_per_sample[t_mid].mean().item() if t_mid.any() else None
                    loss_t_late = loss_per_sample[t_high].mean().item() if t_high.any() else None

                elapsed_s = time.time() - start_time
                train_entry: dict = {
                    "type": "train",
                    "step": step,
                    "elapsed_s": round(elapsed_s, 1),
                    "loss": loss_value,
                    "x0_mse": x0_mse,
                    "rollout_terminal_x0_mse": rollout_terminal_x0_mse,
                    "train_rollout_latents": int(args.train_rollout_latents),
                    "v_cos_sim": cos_sim,
                    "loss_t_early": loss_t_early,
                    "loss_t_mid": loss_t_mid,
                    "loss_t_late": loss_t_late,
                    "grad_norm": grad_norm,
                    **{f"grad_norm_{k}": v for k, v in cgnorms.items()},
                    "lr": float(lr_scheduler.get_last_lr()[0]),
                    "t_mean": float(log_t.mean().item()),
                    "t_std": float(log_t.std().item()),
                    "v_pred_norm": v_pred_norm,
                    "v_target_norm": v_target_norm,
                    "error_buffer_size": len(error_buffer),
                    "samples_per_sec": round(samples_per_second, 1),
                    "steps_per_sec": round(steps_per_second, 2),
                    **posterior_noise_stats,
                }
                train_entry.update(gpu_stats(device))
                metrics.append(train_entry)
                with train_log_path.open("a") as fh:
                    fh.write(json.dumps(train_entry) + "\n")
                if not use_live:
                    log_console.print(
                        f"step={step:06d} loss={train_entry['loss']:.5f} "
                        f"lr={train_entry['lr']:.2e}"
                        + f" sps={samples_per_second:.1f}"
                    )

            # ------------------------------------------------------------------
            # Evaluation
            # ------------------------------------------------------------------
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

            should_eval = eval_due and accelerator.is_main_process
            eval_line: str | None = None
            if should_eval:
                gc.collect()
                torch.cuda.empty_cache() if torch.cuda.is_available() else None

                eval_metrics = evaluate(
                    model,
                    loader=eval_loader,
                    device=device,
                    context_latents=args.context_latents,
                    eval_rollout_latents=args.eval_rollout_latents,
                    eval_rollout_samples=args.eval_rollout_samples,
                    eval_rollout_ode_steps=args.eval_rollout_ode_steps,
                    eval_rollout_ode_sampler=args.eval_rollout_ode_sampler,
                    accelerator=accelerator,
                    loss_type=args.flow_loss,
                    huber_delta=args.huber_delta,
                    latent_normalization=latent_normalization,
                    t_sampler=t_sampler,
                )
                eval_metrics["type"] = "eval"
                eval_metrics["step"] = step
                eval_metrics["elapsed_s"] = round(time.time() - start_time, 1)
                eval_metrics["lr"] = float(lr_scheduler.get_last_lr()[0])
                eval_metrics["train_grad_norm"] = grad_norm
                eval_cgnorms = _component_gnorms(accelerator.unwrap_model(model))
                eval_metrics.update({f"grad_norm_{k}": v for k, v in eval_cgnorms.items()})
                metrics.append(eval_metrics)

                eval_line = (
                    f"eval step={step:06d} flow_loss={eval_metrics['flow_loss']:.6f} "
                    f"x0_mse={eval_metrics['x0_mse']:.6f} "
                    f"gnorm={grad_norm:.2f} "
                    + " ".join(f"{k}={v:.2f}" for k, v in eval_cgnorms.items())
                )
                if "rollout_mse" in eval_metrics:
                    eval_line += (
                        f" rollout_mse={eval_metrics['rollout_mse']:.6f}"
                        f" terminal={eval_metrics['rollout_terminal_mse']:.6f}"
                    )

                is_new_best = eval_metrics["flow_loss"] < best_eval
                if is_new_best:
                    best_eval = eval_metrics["flow_loss"]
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
                torch.cuda.empty_cache() if torch.cuda.is_available() else None

            # ------------------------------------------------------------------
            # Periodic checkpoint
            # ------------------------------------------------------------------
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

            # ------------------------------------------------------------------
            # Autoregressive rollout preview
            # ------------------------------------------------------------------
            if preview_due and accelerator.is_main_process and _preview_eligible:
                with torch.no_grad():
                    try:
                        t0_preview = time.perf_counter()
                        context_latent_count = args.context_latents
                        predicted_latent_count = args.preview_rollout_latents

                        # Sample a fresh clip of exactly the right length.
                        episode_index, episode_latent_count = random.choice(_preview_eligible)
                        clip_start_latent = random.randint(0, episode_latent_count - _preview_length)
                        preview_clip = dataset.get_clip(episode_index, clip_start_latent, _preview_length)
                        reference_latents, reference_actions = prepare_batch(
                            {"latents": preview_clip["latents"].unsqueeze(0),
                             "actions": preview_clip["actions"].unsqueeze(0)},
                            device=device,
                            latent_normalization=latent_normalization,
                        )

                        seed_latents = reference_latents[:, :, :context_latent_count]

                        t0_denoise = time.perf_counter()
                        rollout_latents = autoregressive_rollout(
                            model,
                            seed_latents=seed_latents,
                            all_actions=reference_actions,
                            context_latents=context_latent_count,
                            total_latents=_preview_length,
                            ode_steps=args.preview_ode_steps,
                            ode_sampler=args.preview_ode_sampler,
                            accelerator=accelerator,
                        )
                        torch.cuda.synchronize()
                        t_denoise = time.perf_counter() - t0_denoise

                        def denormalize_for_preview(latents: torch.Tensor) -> torch.Tensor:
                            return latent_normalization.denormalize(latents) if latent_normalization else latents

                        t0_decode = time.perf_counter()
                        rollout_frame_indices = latents_to_frame_indices(
                            video_vae, denormalize_for_preview(rollout_latents), accelerator=accelerator
                        )
                        reference_frame_indices = latents_to_frame_indices(
                            video_vae, denormalize_for_preview(reference_latents), accelerator=accelerator
                        )
                        torch.cuda.synchronize()
                        t_decode = time.perf_counter() - t0_decode

                        t0_save = time.perf_counter()
                        out_path = preview_path(output_dir, split="rollout", step=step)
                        save_rollout_preview(
                            out_path,
                            frames_gt=reference_frame_indices[0, context_latent_count:],
                            frames_pred=rollout_frame_indices[0, context_latent_count:],
                            palette=palette,
                        )
                        t_save = time.perf_counter() - t0_save

                        t_preview = time.perf_counter() - t0_preview
                        log_console.print(
                            f"[rollout] {t_preview:.1f}s total "
                            f"(latents={_preview_length} ctx={context_latent_count} pred={predicted_latent_count} "
                            f"denoise={t_denoise:.1f}s "
                            f"decode={t_decode:.1f}s save={t_save:.1f}s) -> {out_path}",
                            markup=False,
                        )
                        del rollout_latents, rollout_frame_indices, reference_frame_indices, reference_latents, reference_actions
                    except torch.cuda.OutOfMemoryError:
                        log_console.print("[rollout] Skipped due to CUDA OOM", markup=False)
                        gc.collect()
                        torch.cuda.empty_cache()

            if eval_due or should_checkpoint or preview_due:
                accelerator.wait_for_everyone()

    if accelerator.is_main_process:
        save_metrics_json(output_dir / "metrics.json", metrics)
        console.print(f"Training complete. Best eval flow_loss={best_eval:.6f}")


if __name__ == "__main__":
    main()
