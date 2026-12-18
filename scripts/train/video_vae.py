#!/usr/bin/env python3
"""Train the Video VAE."""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from accelerate import Accelerator
from rich.console import Console
from torch.optim.lr_scheduler import LambdaLR

PROJECT_ROOT = Path(__file__).resolve().parents[2]
project_root_str = str(PROJECT_ROOT)
if project_root_str not in sys.path:
    sys.path.insert(0, project_root_str)

from src.models.gan_discriminator import build_palette_discriminator, count_trainable_parameters
from src.data.video_frames import SUPPORTED_FRAME_SIZES
from src.training.gan_training import LeCAMEMA, hinge_discriminator_loss, hinge_generator_loss, set_requires_grad
from src.training.losses import (
    apply_binary_mask_loss_weight,
    focal_cross_entropy,
    multiclass_accuracy,
    temporal_change_weight,
    vae_kl_loss,
)
from src.models.video_vae import LATENT_GRID_SIZE_CHOICES, VideoVAE, _downsampled_spatial_size, resolve_latent_grid_size
from src.models.auxiliary_heads import (
    NextFramePredictor,
    temporal_smoothness_loss,
)
from src.data.normalized_dataset import (
    NormalizedSequenceDataset,
    has_current_normalized_index,
    load_palette_tensor,
)
from src.training.palette_video_vae_training import (
    apply_palette_index_augmentation,
    evaluate_video_vae,
    frames_to_one_hot,
    save_video_preview,
)
from src.system_info import collect_system_info, print_system_info
from src.training.trainer_common import (
    add_optimizer_args,
    add_resume_scheduler_args,
    build_optimizer,
    build_trainer_config,
    configure_resume_scheduler,
    configure_cuda_runtime,
    format_bytes,
    gpu_stats,
    is_periodic_event_due,
    make_output_dir,
    preview_path,
    seed_everything,
    should_log_step,
    validate_resume_scheduler_args,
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
)


console = Console()

MODEL_NAME = "video_vae"
DEFAULT_OUTPUT_PREFIX = "video_vae"
MODEL_DESCRIPTION = "Train the Video VAE."
MODEL_DISPLAY_NAME = "Video VAE"
MODEL_CLS = VideoVAE
DOWNSAMPLED_SPATIAL_SIZE = _downsampled_spatial_size


def add_model_specific_args(parser: argparse.ArgumentParser) -> None:
    return None


def validate_model_specific_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    return None


def build_model_kwargs(args: argparse.Namespace, *, num_colors: int) -> dict[str, object]:
    return {
        "num_colors": num_colors,
        "base_channels": args.base_channels,
        "latent_channels": args.latent_channels,
        "temporal_downsample": args.temporal_downsample,
        "latent_grid_size": int(args.latent_grid_size),
        "dropout": args.dropout,
    }


def build_model_config(
    args: argparse.Namespace,
    *,
    num_parameters: int,
    discriminator_num_parameters: int,
) -> dict[str, object]:
    latent_grid_size = int(args.latent_grid_size)
    return {
        "num_parameters": int(num_parameters),
        "discriminator_parameters": int(discriminator_num_parameters),
        "base_channels": int(args.base_channels),
        "latent_channels": int(args.latent_channels),
        "temporal_downsample": int(args.temporal_downsample),
        "latent_grid_size": latent_grid_size,
        "remove_down5_block6": latent_grid_size == 14,
        "dropout": float(args.dropout),
        "predictive_reconstruction": bool(args.predictive_reconstruction),
        "predictive_max_drop_ratio": float(args.predictive_max_drop_ratio),
        "predictive_start_step": int(args.predictive_start_step),
        "next_frame_weight": float(args.next_frame_weight),
        "kl_free_bits": float(args.kl_free_bits),
        "temporal_smooth_weight": float(args.temporal_smooth_weight),
        "decoder_latent_noise_std": float(args.decoder_latent_noise_std),
        "decoder_latent_noise_prob": float(args.decoder_latent_noise_prob),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=MODEL_DESCRIPTION)
    parser.add_argument("--data-dir", type=str, default="data/normalized")
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--clip-frames", type=int, default=64)
    parser.add_argument(
        "--dataset-stride",
        type=int,
        default=1,
        help="Window stride in frames (with --clip-frames 1, --dataset-stride 2 halves RAM while keeping 30 FPS coverage).",
    )
    parser.add_argument(
        "--frame-size",
        type=int,
        default=224,
        choices=SUPPORTED_FRAME_SIZES,
        help="Output frame size used for training and eval previews.",
    )
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=1,
        help="Number of micro-batches to accumulate before each optimizer step.",
    )
    parser.add_argument("--num-workers", type=int, default=min(os.cpu_count() or 1, 16))
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.001)
    add_optimizer_args(parser)
    parser.add_argument("--warmup-steps", type=int, default=2000, help="Linear warmup from 0 to --lr over this many steps (default: 2000)")
    parser.add_argument("--kl-weight", type=float, default=.5/(224**2), help="Weight for KL divergence loss term.")
    parser.add_argument(
        "--kl-free-bits",
        type=float,
        default=0.02,
        help="Minimum KL in nats per latent channel, averaged over batch/time/spatial dims. 0 disables free bits.",
    )
    parser.add_argument(
        "--aux-loss-schedule",
        type=str,
        default="linear-warmup",
        choices=["constant", "linear-warmup"],
        help="Shared scheduler for KL and all auxiliary loss weights.",
    )
    parser.add_argument(
        "--aux-loss-warmup-steps",
        type=int,
        default=10000,
        help="Number of steps to linearly ramp the shared aux-loss scale to 1.0.",
    )
    parser.add_argument(
        "--aux-loss-start-scale",
        type=float,
        default=0.1,
        help="Starting scale for --aux-loss-schedule linear-warmup.",
    )
    parser.add_argument("--max-steps", type=int, required=True)
    parser.add_argument("--eval-samples", type=int, default=1024)
    parser.add_argument("--eval-batch-size", type=int, default=None)
    parser.add_argument("--log-interval", type=int, default=20)
    parser.add_argument("--eval-interval", type=int, default=1000)
    parser.add_argument("--checkpoint-interval", type=int, default=1000)
    parser.add_argument("--max-grad-norm", type=float, default=1.0, help="Gradient clipping norm. Set <= 0 to disable clipping.")
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--latent-channels", type=int, default=32)
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.001,
        help="Dropout probability used in model residual blocks.",
    )
    parser.add_argument(
        "--temporal-downsample",
        type=int,
        default=0,
        choices=[0, 1],
        help="Number of temporal downsamples in the VAE bottleneck (0 or 1).",
    )
    parser.add_argument(
        "--latent-grid-size",
        type=int,
        default=7,
        choices=LATENT_GRID_SIZE_CHOICES,
        help="Spatial latent grid size for 224x224 inputs (7 or 14).",
    )
    parser.add_argument(
        "--predictive-reconstruction",
        action="store_true",
        help="Encode only a random observed prefix and train the decoder to reconstruct the full clip.",
    )
    parser.add_argument(
        "--predictive-max-drop-ratio",
        type=float,
        default=0.3,
        help="Maximum fraction of suffix latent groups to drop for predictive reconstruction.",
    )
    parser.add_argument(
        "--predictive-start-step",
        type=int,
        default=0,
        help="Global step at which predictive reconstruction starts when enabled.",
    )
    parser.add_argument("--focal-gamma", type=float, default=1.5, help="Focal loss gamma (0 = standard cross-entropy, 2 = typical focal)")
    parser.add_argument(
        "--temporal-change-boost",
        type=float,
        default=1,
        help="Additive weight boost for pixels that changed from the previous frame (0=disabled).",
    )
    parser.add_argument(
        "--sprite-mask-loss-weight",
        type=float,
        default=5.0,
        help="Reconstruction loss multiplier for pixels marked by a sprite_mask sidecar (1=disabled).",
    )
    parser.add_argument(
        "--palette-aug-sample-prob",
        type=float,
        default=0.0,
        help="Per-sample probability of applying any palette augmentation at all.",
    )
    parser.add_argument(
        "--palette-aug-prob",
        type=float,
        default=0.4,
        help="Per-pixel probability of replacing an encoder input palette index once a sample is selected for augmentation.",
    )
    parser.add_argument(
        "--palette-aug-file",
        type=str,
        default="palette_distribution.json",
        help="Distribution JSON filename in --data-dir used to sample palette replacements for input corruption.",
    )
    parser.add_argument(
        "--decoder-latent-noise-std",
        type=float,
        default=0.0,
        help="Max std of uniform Gaussian noise σ~U(0, std) injected into latents before the decoder during training (0=disabled).",
    )
    parser.add_argument(
        "--decoder-latent-noise-prob",
        type=float,
        default=0.75,
        help="Per-frame probability of applying --decoder-latent-noise-std during training (remaining frames stay clean).",
    )
    parser.add_argument(
        "--eval-latent-noise-std",
        type=float,
        default=0.25,
        help="Normalized Gaussian noise std used to measure noisy-latent decoder robustness during eval (0=disabled).",
    )
    parser.add_argument(
        "--use-gan",
        action="store_true",
        help="Enable adversarial training with a compact discriminator.",
    )
    parser.add_argument(
        "--gan-weight",
        type=float,
        default=0.01,
        help="Generator adversarial loss weight.",
    )
    parser.add_argument(
        "--gan-lr",
        type=float,
        default=2e-4,
        help="Discriminator learning rate.",
    )
    parser.add_argument(
        "--gan-start-step",
        type=int,
        default=10000,
        help="Global step to start GAN updates.",
    )
    parser.add_argument(
        "--gan-target-size",
        type=str,
        default="~5m",
        choices=["~10m", "~5m"],
        help="Discriminator size preset.",
    )
    parser.add_argument(
        "--gan-discriminator-mode",
        type=str,
        default="2d",
        choices=["3d", "2d"],
        help="Discriminator input mode: 3d scores full clips, 2d scores independent frames.",
    )
    parser.add_argument(
        "--gan-hard-fake",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Feed the discriminator straight-through argmax fake clips instead of raw softmax probabilities.",
    )
    parser.add_argument(
        "--gan-label-smoothing",
        type=float,
        default=0.0,
        help="Uniform smoothing applied to both real and fake discriminator inputs (0=disabled).",
    )
    parser.add_argument(
        "--use-lecam",
        action="store_true",
        help="Enable LeCAM regularization for discriminator stabilization.",
    )
    parser.add_argument(
        "--lecam-weight",
        type=float,
        default=0.1,
        help="LeCAM regularization weight added to discriminator loss.",
    )
    parser.add_argument(
        "--lecam-decay",
        type=float,
        default=0.999,
        help="EMA decay for LeCAM running real/fake logits.",
    )
    # --- Auxiliary losses ---
    parser.add_argument(
        "--next-frame-weight",
        type=float,
        default=.5/(224**2),
        help="Weight for next-frame latent prediction loss (0=disabled).",
    )
    parser.add_argument(
        "--temporal-smooth-weight",
        type=float,
        default=.5/(224**2),
        help="Weight for temporal smoothness loss (0=disabled).",
    )
    parser.add_argument("--num-actions", type=int, default=42, help="Number of discrete actions for next-frame predictor embedding.")
    parser.add_argument("--action-embed-dim", type=int, default=16, help="Action embedding dimension for next-frame predictor.")
    parser.add_argument("--next-frame-hidden-dim", type=int, default=128, help="Hidden dim for next-frame predictor MLP.")

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--tf16",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable TF16 matmul precision.",
    )
    parser.add_argument(
        "--onehot-dtype",
        type=str,
        default="bfloat16",
        choices=["float32", "float16", "bfloat16"],
        help="Dtype for one-hot input tensors (reduces memory vs float32 when using float16/bfloat16).",
    )
    parser.add_argument(
        "--mixed-precision",
        type=str,
        default="bf16",
        choices=["no", "fp16", "bf16"],
        help="Mixed precision mode passed to Accelerator.",
    )
    parser.add_argument(
        "--compile",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=f"Compile the {MODEL_DISPLAY_NAME} with torch.compile.",
    )

    parser.add_argument("--resume-from", type=str, default=None)
    add_resume_scheduler_args(parser, default_tail_final_lr_scale=0.1)
    add_model_specific_args(parser)
    raw_argv = list(argv) if argv is not None else sys.argv[1:]
    args = parser.parse_args(raw_argv)
    if args.clip_frames <= 0:
        parser.error("--clip-frames must be > 0")
    if args.dataset_stride <= 0:
        parser.error("--dataset-stride must be > 0")
    if args.eval_batch_size is not None and args.eval_batch_size <= 0:
        parser.error("--eval-batch-size must be > 0")
    if args.gradient_accumulation_steps < 1:
        parser.error("--gradient-accumulation-steps must be >= 1")
    if args.max_grad_norm < 0:
        parser.error("--max-grad-norm must be >= 0")
    if args.aux_loss_warmup_steps < 0:
        parser.error("--aux-loss-warmup-steps must be >= 0")
    if not (0.0 <= args.aux_loss_start_scale <= 1.0):
        parser.error("--aux-loss-start-scale must be in [0, 1]")
    if not (0.0 <= args.palette_aug_sample_prob <= 1.0):
        parser.error("--palette-aug-sample-prob must be in [0, 1]")
    if not (0.0 <= args.palette_aug_prob <= 1.0):
        parser.error("--palette-aug-prob must be in [0, 1]")
    if args.decoder_latent_noise_std < 0.0:
        parser.error("--decoder-latent-noise-std must be >= 0")
    if not (0.0 <= args.decoder_latent_noise_prob <= 1.0):
        parser.error("--decoder-latent-noise-prob must be in [0, 1]")
    if args.eval_latent_noise_std < 0.0:
        parser.error("--eval-latent-noise-std must be >= 0")
    if not (0.0 <= args.dropout < 1.0):
        parser.error("--dropout must be in [0, 1)")
    if not (0.0 <= args.predictive_max_drop_ratio <= 1.0):
        parser.error("--predictive-max-drop-ratio must be in [0, 1]")
    if args.predictive_start_step < 0:
        parser.error("--predictive-start-step must be >= 0")
    if args.sprite_mask_loss_weight <= 0.0:
        parser.error("--sprite-mask-loss-weight must be > 0")
    if not (0.0 <= args.gan_label_smoothing < 1.0):
        parser.error("--gan-label-smoothing must be in [0, 1)")
    validate_model_specific_args(parser, args)
    validate_resume_scheduler_args(parser, args)
    return args


def load_palette_probabilities(
    data_dir: str,
    *,
    num_classes: int,
    filename: str,
    device: torch.device,
) -> torch.Tensor:
    dist_path = Path(data_dir) / filename
    if not dist_path.is_file():
        raise FileNotFoundError(
            f"Palette augmentation distribution file not found: {dist_path}. "
            "Run scripts/normalize.py first or disable --palette-aug-prob."
        )

    with dist_path.open() as handle:
        dist = json.load(handle)

    probs_data = dist.get("probabilities")
    counts_data = dist.get("counts")
    if probs_data is not None:
        probs = torch.tensor(probs_data, dtype=torch.float32)
    elif counts_data is not None:
        probs = torch.tensor(counts_data, dtype=torch.float32)
    else:
        raise ValueError(
            f"{dist_path} must contain either 'counts' or 'probabilities'"
        )

    if probs.ndim != 1 or probs.numel() != num_classes:
        raise ValueError(
            f"{dist_path} has {probs.numel()} classes but model expects {num_classes}"
        )

    probs = probs / probs.sum().clamp_min(1e-12)
    return probs.to(device)


def auxiliary_loss_scale(
    step: int,
    *,
    schedule: str,
    warmup_steps: int,
    start_scale: float,
) -> float:
    if schedule == "constant" or warmup_steps <= 0:
        return 1.0
    if schedule != "linear-warmup":
        raise ValueError(f"Unsupported auxiliary loss schedule: {schedule}")
    if warmup_steps <= 1:
        return 1.0
    progress = min(max(float(step) / float(warmup_steps - 1), 0.0), 1.0)
    return float(start_scale + (1.0 - start_scale) * progress)


def straight_through_hard_palette_video(logits: torch.Tensor) -> torch.Tensor:
    probs = logits.softmax(dim=1)
    hard_indices = probs.argmax(dim=1)
    hard = F.one_hot(hard_indices, num_classes=logits.shape[1]).movedim(-1, 1).to(dtype=probs.dtype)
    return probs + (hard - probs).detach()


def smooth_palette_video_for_discriminator(video: torch.Tensor, *, smoothing: float) -> torch.Tensor:
    if smoothing <= 0.0:
        return video
    if not (0.0 <= smoothing < 1.0):
        raise ValueError("smoothing must be in [0, 1)")
    keep_prob = video.new_tensor(1.0 - smoothing)
    uniform_prob = video.new_tensor(smoothing / video.shape[1])
    return video * keep_prob + uniform_prob


def palette_video_for_discriminator(video: torch.Tensor, *, mode: str) -> torch.Tensor:
    if mode == "3d":
        return video
    if mode == "2d":
        if video.ndim != 5:
            raise ValueError(f"Expected palette video shape (B, C, T, H, W), got {tuple(video.shape)}")
        batch_size, channels, frames, height, width = video.shape
        return video.movedim(1, 2).reshape(batch_size * frames, channels, height, width)
    raise ValueError(f"Unsupported GAN discriminator mode: {mode}")


def save_random_train_preview(
    path: Path,
    *,
    model: torch.nn.Module,
    train_dataset: torch.utils.data.Dataset,
    device: torch.device,
    num_colors: int,
    onehot_dtype: torch.dtype,
    palette: torch.Tensor,
    max_frames: int,
    accelerator: Accelerator,
) -> None:
    train_index = int(np.random.randint(len(train_dataset)))
    train_sample = train_dataset[train_index]
    train_frames = train_sample["frames"].unsqueeze(0).to(device, non_blocking=True).long()
    train_input = frames_to_one_hot(train_frames, num_colors, dtype=onehot_dtype)

    preview_model = accelerator.unwrap_model(model)
    was_training = preview_model.training
    preview_model.eval()
    try:
        with torch.no_grad(), accelerator.autocast():
            train_outputs = preview_model(train_input, sample_posterior=False)
        save_video_preview(
            path,
            train_frames.detach().cpu(),
            train_outputs.logits.detach().cpu(),
            palette,
            max_frames=max_frames,
        )
    finally:
        preview_model.train(was_training)
        del train_input, train_frames, train_sample


def save_training_state(
    path: Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: LambdaLR,
    scheduler_metadata: dict[str, int | float | str],
    step: int,
    best_eval: float,
    metrics: list[dict[str, float]],
    accelerator: Accelerator | None = None,
    discriminator: torch.nn.Module | None = None,
    discriminator_optimizer: torch.optim.Optimizer | None = None,
    lecam_ema: LeCAMEMA | None = None,
    next_frame_predictor: torch.nn.Module | None = None,
) -> None:
    model_state = get_model_state_dict(model, accelerator=accelerator)
    state = {
        "model": model_state,
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scheduler_metadata": scheduler_metadata,
        "step": step,
        "best_eval": best_eval,
        "metrics": metrics,
    }
    if discriminator is not None and discriminator_optimizer is not None:
        state["discriminator"] = get_model_state_dict(discriminator, accelerator=accelerator)
        state["discriminator_optimizer"] = discriminator_optimizer.state_dict()
        if lecam_ema is not None:
            state["lecam_ema"] = lecam_ema.state_dict()
    if next_frame_predictor is not None:
        state["next_frame_predictor"] = next_frame_predictor.state_dict()
    torch.save(state, path)


def _optimizer_group_sizes(state: object) -> list[int]:
    if not isinstance(state, dict):
        return []
    param_groups = state.get("param_groups")
    if not isinstance(param_groups, list):
        return []
    sizes: list[int] = []
    for group in param_groups:
        if not isinstance(group, dict):
            sizes.append(0)
            continue
        params = group.get("params")
        sizes.append(len(params) if isinstance(params, list) else 0)
    return sizes


def _load_resume_training_config(resume_from: str) -> tuple[dict[str, object] | None, Path | None]:
    cfg_path = Path(resume_from).resolve().parent / "config.json"
    if not cfg_path.is_file():
        return None, None
    try:
        with cfg_path.open() as handle:
            cfg = json.load(handle)
    except (json.JSONDecodeError, OSError):
        return None, cfg_path
    training_cfg = cfg.get("training")
    if isinstance(training_cfg, dict):
        return training_cfg, cfg_path
    return None, cfg_path


def _format_resume_optimizer_mismatch(
    *,
    error: Exception,
    resume_from: str,
    optimizer: torch.optim.Optimizer,
    checkpoint: dict[str, object],
    args: argparse.Namespace,
    next_frame_predictor: torch.nn.Module | None,
) -> str:
    current_sizes = _optimizer_group_sizes(optimizer.state_dict())
    checkpoint_sizes = _optimizer_group_sizes(checkpoint.get("optimizer"))
    lines: list[str] = [
        "[resume] Failed to load optimizer state.",
        f"Reason: {error}",
        f"Checkpoint: {resume_from}",
        f"Current optimizer param_groups={len(current_sizes)} sizes={current_sizes}",
        f"Checkpoint optimizer param_groups={len(checkpoint_sizes)} sizes={checkpoint_sizes}",
        "This usually means the trainable parameter set changed since the checkpoint was created.",
    ]

    current_has_nfp = next_frame_predictor is not None
    checkpoint_has_nfp = "next_frame_predictor" in checkpoint
    checkpoint_has_gan = "discriminator_optimizer" in checkpoint
    lines.append(
        "Current features: "
        f"use_gan={bool(args.use_gan)}, "
        f"next_frame_head={current_has_nfp}, "
        f"base_channels={int(args.base_channels)}, "
        f"latent_channels={int(args.latent_channels)}, "
        f"temporal_downsample={int(args.temporal_downsample)}, "
        f"latent_grid_size={int(args.latent_grid_size)}"
    )
    lines.append(
        "Checkpoint state keys: "
        f"has_discriminator_optimizer={checkpoint_has_gan}, "
        f"has_next_frame_predictor={checkpoint_has_nfp}"
    )

    training_cfg, cfg_path = _load_resume_training_config(resume_from)
    if training_cfg is not None:
        tracked_keys = [
            "use_gan",
            "gan_discriminator_mode",
            "predictive_reconstruction",
            "predictive_max_drop_ratio",
            "predictive_start_step",
            "aux_loss_schedule",
            "aux_loss_warmup_steps",
            "aux_loss_start_scale",
            "kl_free_bits",
            "next_frame_weight",
            "base_channels",
            "latent_channels",
            "temporal_downsample",
            "latent_grid_size",
            "num_actions",
            "action_embed_dim",
            "next_frame_hidden_dim",
        ]
        mismatch_notes: list[str] = []
        for key in tracked_keys:
            if not hasattr(args, key):
                continue
            current_value = getattr(args, key)
            if key == "latent_grid_size":
                checkpoint_value = resolve_latent_grid_size(training_cfg)
            else:
                checkpoint_value = training_cfg.get(key)
            if checkpoint_value is None:
                continue
            if current_value != checkpoint_value:
                mismatch_notes.append(f"{key}: current={current_value} checkpoint={checkpoint_value}")
        if mismatch_notes:
            lines.append(f"Config mismatches from {cfg_path}:")
            lines.extend(mismatch_notes)
        else:
            lines.append(f"Config file checked: {cfg_path} (no tracked mismatches found).")
    elif cfg_path is not None:
        lines.append(f"Config file could not be parsed for comparison: {cfg_path}")

    lines.append("If you changed architecture/aux flags intentionally, start a new run without --resume-from.")
    lines.append("If you intended to resume exactly, reuse the original flags from the checkpoint config.")
    return "\n".join(lines)


def _format_resume_discriminator_optimizer_mismatch(
    *,
    error: Exception,
    resume_from: str,
    discriminator_optimizer: torch.optim.Optimizer,
    checkpoint: dict[str, object],
    args: argparse.Namespace,
) -> str:
    current_sizes = _optimizer_group_sizes(discriminator_optimizer.state_dict())
    checkpoint_sizes = _optimizer_group_sizes(checkpoint.get("discriminator_optimizer"))
    lines: list[str] = [
        "[resume] Failed to load discriminator optimizer state.",
        f"Reason: {error}",
        f"Checkpoint: {resume_from}",
        f"Current discriminator optimizer param_groups={len(current_sizes)} sizes={current_sizes}",
        f"Checkpoint discriminator optimizer param_groups={len(checkpoint_sizes)} sizes={checkpoint_sizes}",
        "This usually means discriminator architecture or GAN settings changed.",
        f"Current GAN flags: use_gan={bool(args.use_gan)}, gan_target_size={args.gan_target_size}, "
        f"gan_discriminator_mode={args.gan_discriminator_mode}, use_lecam={bool(args.use_lecam)}",
        "Use the same GAN flags as the original run, or restart without --resume-from.",
    ]
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    if args.use_lecam and not args.use_gan:
        raise SystemExit("--use-lecam requires --use-gan")
    if args.kl_free_bits < 0.0:
        raise SystemExit("--kl-free-bits must be >= 0")
    if not (0.0 < args.lecam_decay < 1.0):
        raise SystemExit("--lecam-decay must be in (0, 1)")
    seed_everything(args.seed)

    output_dir = make_output_dir(
        project_root=PROJECT_ROOT,
        output_dir=args.output_dir,
        resume_from=args.resume_from,
        run_name=args.run_name,
        default_prefix=DEFAULT_OUTPUT_PREFIX,
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    ddp_find_unused_parameters = bool(args.predictive_reconstruction and args.predictive_start_step > 0)
    runtime = create_accelerator_runtime(
        output_dir=output_dir,
        mixed_precision=args.mixed_precision,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        find_unused_parameters=ddp_find_unused_parameters,
    )
    accelerator = runtime.accelerator
    device = runtime.device
    is_main_process = runtime.is_main_process

    if is_main_process:
        console.print(f"Using device: {device}")
    if torch.cuda.is_available():
        if args.tf16:
            configure_cuda_runtime(matmul_precision="medium")
            if is_main_process:
                console.print("[tf16] TF16 matmul precision enabled")
        else:
            configure_cuda_runtime(matmul_precision="high")
            if is_main_process:
                console.print("[tf32] TF32 matmul precision enabled")

    onehot_dtype_map = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    onehot_dtype = onehot_dtype_map[args.onehot_dtype]
    if args.mixed_precision != "no" and is_main_process:
        console.print(f"[mixed-precision] Enabled ({args.mixed_precision})")
    if ddp_find_unused_parameters and is_main_process:
        console.print("[ddp] Enabled find_unused_parameters for delayed predictive reconstruction")

    system_info = collect_system_info()
    if is_main_process:
        print_system_info(system_info)

    eval_batch_size = args.eval_batch_size or args.batch_size
    use_aux_actions = args.next_frame_weight > 0
    use_sprite_masks = args.sprite_mask_loss_weight != 1.0
    aux_loss_terms_enabled = any(
        weight > 0
        for weight in (
            args.kl_weight,
            args.next_frame_weight,
            args.temporal_smooth_weight,
        )
    )

    def build_data_for_frame_size(
        frame_size: int,
        *,
        stage_label: str,
    ) -> tuple[
        NormalizedSequenceDataset,
        torch.utils.data.Dataset,
        torch.utils.data.Dataset | None,
        torch.utils.data.DataLoader,
        torch.utils.data.DataLoader | None,
        int,
        int,
        int,
        int,
    ]:
        if is_main_process:
            console.print(
                f"[dataset:{stage_label}] Building sequence index at {frame_size}x{frame_size} "
                "(can take a few minutes on large runs)..."
            )
        dataset_index_is_cached = has_current_normalized_index(args.data_dir)
        if is_main_process and dataset_index_is_cached and accelerator.num_processes > 1:
            console.print(
                f"[dataset:{stage_label}] Cached index is current; loading per-rank RAM datasets concurrently."
            )

        dataset_context = (
            nullcontext()
            if dataset_index_is_cached
            else accelerator.main_process_first()
        )
        with dataset_context:
            stage_dataset = NormalizedSequenceDataset(
                data_dir=args.data_dir,
                clip_frames=args.clip_frames,
                frame_size=frame_size,
                include_actions=use_aux_actions,
                include_sprite_masks=use_sprite_masks,
                stride=args.dataset_stride,
                num_workers=args.num_workers,
                system_info=system_info,
                shard_rank=accelerator.process_index,
                num_shards=accelerator.num_processes,
            )
        if is_main_process:
            console.print(f"[dataset:{stage_label}] Index build complete.")
        if len(stage_dataset) == 0:
            raise RuntimeError("No training samples were found.")

        stage_frame_height = stage_dataset.frame_height
        stage_frame_width = stage_dataset.frame_width
        stage_source_frame_height = stage_dataset.source_frame_height
        stage_source_frame_width = stage_dataset.source_frame_width
        if stage_frame_height is None or stage_frame_width is None:
            raise RuntimeError("Could not determine training frame shape from dataset")
        if is_main_process:
            console.print(
                f"[dataset:{stage_label}] Found {len(stage_dataset)} sequence segments of {args.clip_frames} frames."
            )
            console.print(
                f"[dataset:{stage_label}] Dataset: {stage_dataset.num_files} files, {len(stage_dataset):,} samples, "
                f"{format_bytes(stage_dataset.dataset_bytes)} on disk."
            )

        stage_train_dataset, stage_eval_dataset = split_train_eval_dataset(
            stage_dataset,
            eval_samples=args.eval_samples,
            seed=args.seed,
        )
        if stage_eval_dataset is not None and is_main_process:
            console.print(
                f"[dataset:{stage_label}] Eval split: {len(stage_eval_dataset)} eval, "
                f"{len(stage_train_dataset)} train samples"
            )

        stage_train_loader = build_replacement_train_loader(
            stage_train_dataset,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            pin_memory=torch.cuda.is_available(),
        )
        stage_eval_loader = build_eval_loader(
            stage_eval_dataset,
            batch_size=eval_batch_size,
            num_workers=0,
            pin_memory=False,
        )
        return (
            stage_dataset,
            stage_train_dataset,
            stage_eval_dataset,
            stage_train_loader,
            stage_eval_loader,
            int(stage_frame_height),
            int(stage_frame_width),
            int(stage_source_frame_height or stage_frame_height),
            int(stage_source_frame_width or stage_frame_width),
        )

    target_frame_size = int(args.frame_size)
    current_frame_size = target_frame_size

    (
        dataset,
        train_dataset,
        eval_dataset,
        train_loader,
        eval_loader,
        frame_height,
        frame_width,
        source_frame_height,
        source_frame_width,
    ) = build_data_for_frame_size(target_frame_size, stage_label="train")

    palette_path = Path(args.data_dir) / "palette.json"
    palette = load_palette_tensor(args.data_dir)
    num_colors = palette.shape[0]
    if is_main_process:
        console.print(f"[palette] Loaded {num_colors} colours from {palette_path}")
    if args.temporal_change_boost > 0 and is_main_process:
        console.print(f"[temporal-change] Boost={args.temporal_change_boost:.2f}")
    if use_sprite_masks and is_main_process:
        bmz_count = len(list(Path(args.data_dir).glob("*.sprite_mask.bmz")))
        npy_count = len(list(Path(args.data_dir).glob("*.sprite_mask.npy")))
        console.print(
            f"[sprite-mask] Reconstruction loss multiplier={args.sprite_mask_loss_weight:.3f}; "
            f"found {bmz_count} .sprite_mask.bmz and {npy_count} .sprite_mask.npy sidecar(s). "
            "Missing masks use weight 1."
        )
    palette_aug_probs = None
    if args.palette_aug_sample_prob > 0.0 and args.palette_aug_prob > 0.0:
        palette_aug_probs = load_palette_probabilities(
            args.data_dir,
            num_classes=num_colors,
            filename=args.palette_aug_file,
            device=device,
        )
        if is_main_process:
            console.print(
                "[palette-aug] Enabled input corruption from "
                f"{Path(args.data_dir) / args.palette_aug_file} "
                f"(sample_p={args.palette_aug_sample_prob:.3f}, pixel_p={args.palette_aug_prob:.3f}, "
                f"min={palette_aug_probs.min().item():.4f}, max={palette_aug_probs.max().item():.4f})"
            )
    model = MODEL_CLS(**build_model_kwargs(args, num_colors=num_colors)).to(device)
    model.predictive_latent_pad.requires_grad_(bool(args.predictive_reconstruction))
    discriminator = None
    discriminator_optimizer = None
    lecam_ema = None
    discriminator_num_parameters = 0
    if args.use_gan:
        discriminator = build_palette_discriminator(
            num_colors,
            target_size=args.gan_target_size,
            mode=args.gan_discriminator_mode,
        ).to(device)
        discriminator_num_parameters = count_trainable_parameters(discriminator)
        if args.use_lecam:
            lecam_ema = LeCAMEMA(decay=args.lecam_decay)
        if is_main_process:
            console.print(
                f"[gan] Enabled {args.gan_discriminator_mode} discriminator {args.gan_target_size} "
                f"({discriminator_num_parameters:,} params), "
                f"gan_weight={args.gan_weight}, gan_lr={args.gan_lr:.2e}, "
                f"gan_start_step={args.gan_start_step}, "
                f"fake_input={'st-argmax' if args.gan_hard_fake else 'softmax'}, "
                f"label_smoothing={args.gan_label_smoothing:.3f}, "
                f"lecam={'on' if args.use_lecam else 'off'}"
            )

    # --- Auxiliary heads ---
    next_frame_predictor: NextFramePredictor | None = None
    if use_aux_actions:
        next_frame_predictor = NextFramePredictor(
            latent_dim=args.latent_channels,
            latent_height=DOWNSAMPLED_SPATIAL_SIZE(
                frame_height,
                latent_grid_size=int(args.latent_grid_size),
            ),
            latent_width=DOWNSAMPLED_SPATIAL_SIZE(
                frame_width,
                latent_grid_size=int(args.latent_grid_size),
            ),
            num_actions=args.num_actions,
            action_embed_dim=args.action_embed_dim,
            hidden_dim=args.next_frame_hidden_dim,
            action_temporal_stride=2 if args.temporal_downsample == 1 else 1,
        ).to(device)
        if is_main_process:
            nfp_params = sum(p.numel() for p in next_frame_predictor.parameters())
            console.print(
                f"[aux] Next-frame predictor enabled ({nfp_params:,} params), "
                f"weight={args.next_frame_weight}"
            )
    if args.temporal_smooth_weight > 0 and is_main_process:
        console.print(f"[aux] Temporal smoothness enabled, weight={args.temporal_smooth_weight}")
    if args.predictive_reconstruction and is_main_process:
        console.print(
            "[predictive] Enabled predictive reconstruction: "
            f"max_drop_ratio={args.predictive_max_drop_ratio:.3f}, "
            f"start_step={args.predictive_start_step}"
        )
    if args.decoder_latent_noise_std > 0.0 and is_main_process:
        console.print(
            "[decoder-noise] Enabled decoder latent noise augmentation: "
            f"max_std={args.decoder_latent_noise_std:.3f}, "
            f"prob={args.decoder_latent_noise_prob:.2f}"
        )
    if aux_loss_terms_enabled and is_main_process:
        if args.aux_loss_schedule == "constant":
            console.print("[aux-scheduler] Constant scale=1.0 for KL and auxiliary losses")
        else:
            console.print(
                "[aux-scheduler] Linear warmup for KL and auxiliary losses: "
                f"start_scale={args.aux_loss_start_scale:.3f}, "
                f"warmup_steps={args.aux_loss_warmup_steps}"
            )

    # Compilation strategy:
    # - Single-GPU: compile here before accelerator.prepare().
    # - Multi-GPU: skip manual compile; use `accelerate launch --dynamo_backend inductor`
    #   which applies torch.compile during accelerator.prepare() in the correct DDP order.
    do_compile = args.compile and accelerator.num_processes == 1
    if args.compile and accelerator.num_processes > 1 and is_main_process:
        console.print(
            "[compile] Multi-GPU: skipping manual torch.compile. "
            "Use `--dynamo_backend inductor` in the accelerate launch command instead."
        )
    if do_compile:
        if is_main_process:
            console.print("[compile] Compiling the model with torch.compile()...")
        model = torch.compile(model)
        if discriminator is not None:
            if is_main_process:
                console.print("[compile] Compiling discriminator with torch.compile()...")
            discriminator = torch.compile(discriminator)
        if is_main_process:
            console.print("[compile] Compilation complete.")

    num_parameters = int(sum(parameter.numel() for parameter in model.parameters()))

    # Collect all trainable params: model + auxiliary heads. The predictive pad
    # token is only trained when the predictive objective is enabled.
    if args.predictive_reconstruction:
        all_params = list(model.parameters())
    else:
        all_params = [
            parameter
            for name, parameter in model.named_parameters()
            if not name.endswith("predictive_latent_pad")
        ]
    if next_frame_predictor is not None:
        all_params += list(next_frame_predictor.parameters())
    optimizer = build_optimizer(
        all_params,
        optimizer_name=args.optimizer,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    if discriminator is not None:
        discriminator_optimizer = build_optimizer(
            discriminator.parameters(),
            optimizer_name=args.optimizer,
            lr=args.gan_lr,
            weight_decay=args.weight_decay,
        )
    warmup_steps = max(int(args.warmup_steps), 0)
    scheduler_min_lr_scale = 0.1

    best_eval = float("inf")
    metrics: list[dict[str, float]] = []

    if args.resume_from is not None:
        with accelerator.main_process_first():
            checkpoint = torch.load(args.resume_from, map_location=device, weights_only=False)
        load_model_state_dict(model, checkpoint["model"])
        if "optimizer" not in checkpoint:
            raise RuntimeError(
                f"[resume] Checkpoint is missing optimizer state: {args.resume_from}. "
                "Cannot resume training state."
            )
        try:
            optimizer.load_state_dict(checkpoint["optimizer"])
        except ValueError as exc:
            raise RuntimeError(
                _format_resume_optimizer_mismatch(
                    error=exc,
                    resume_from=args.resume_from,
                    optimizer=optimizer,
                    checkpoint=checkpoint,
                    args=args,
                    next_frame_predictor=next_frame_predictor,
                )
            ) from exc
        if args.use_gan and discriminator is not None and discriminator_optimizer is not None:
            if "discriminator" in checkpoint and "discriminator_optimizer" in checkpoint:
                load_model_state_dict(discriminator, checkpoint["discriminator"])
                try:
                    discriminator_optimizer.load_state_dict(checkpoint["discriminator_optimizer"])
                except ValueError as exc:
                    raise RuntimeError(
                        _format_resume_discriminator_optimizer_mismatch(
                            error=exc,
                            resume_from=args.resume_from,
                            discriminator_optimizer=discriminator_optimizer,
                            checkpoint=checkpoint,
                            args=args,
                        )
                    ) from exc
            else:
                if is_main_process:
                    console.print("[resume] Checkpoint has no discriminator state; GAN starts from scratch.")
            if args.use_lecam and lecam_ema is not None:
                if "lecam_ema" in checkpoint:
                    lecam_ema.load_state_dict(checkpoint["lecam_ema"])
                else:
                    if is_main_process:
                        console.print("[resume] Checkpoint has no LeCAM EMA state; LeCAM EMA resets.")
        if next_frame_predictor is not None and "next_frame_predictor" in checkpoint:
            next_frame_predictor.load_state_dict(checkpoint["next_frame_predictor"])
        best_eval = float(checkpoint.get("best_eval", float("inf")))
        metrics = list(checkpoint.get("metrics", []))
        scheduler_setup = configure_resume_scheduler(
            optimizer,
            max_steps=args.max_steps,
            warmup_steps=warmup_steps,
            min_lr_scale=scheduler_min_lr_scale,
            checkpoint=checkpoint,
            resume_lr_mode=args.resume_lr_mode,
            resume_extra_steps=args.resume_extra_steps,
            resume_tail_final_lr_scale=args.resume_tail_final_lr_scale,
            restart_base_lr=args.lr,
        )
        scheduler = scheduler_setup.scheduler
        scheduler_metadata = scheduler_setup.scheduler_metadata
        args.max_steps = scheduler_setup.max_steps
        start_step = scheduler_setup.start_step
        if is_main_process:
            console.print(f"[resume] Loaded training state from {args.resume_from} at step {start_step}")
            for message in scheduler_setup.log_messages:
                console.print(message)

        if args.max_steps > 0 and start_step >= args.max_steps:
            if is_main_process:
                console.print(
                    f"[max-steps] Already at step {start_step} >= {args.max_steps}. Nothing to do."
                )
            return
    else:
        scheduler_setup = configure_resume_scheduler(
            optimizer,
            max_steps=args.max_steps,
            warmup_steps=warmup_steps,
            min_lr_scale=scheduler_min_lr_scale,
        )
        scheduler = scheduler_setup.scheduler
        scheduler_metadata = scheduler_setup.scheduler_metadata
        args.max_steps = scheduler_setup.max_steps
        start_step = scheduler_setup.start_step
        if is_main_process:
            for message in scheduler_setup.log_messages:
                console.print(message)

    if args.use_gan and discriminator is not None and discriminator_optimizer is not None:
        model, discriminator, optimizer, discriminator_optimizer, train_loader = accelerator.prepare(
            model,
            discriminator,
            optimizer,
            discriminator_optimizer,
            train_loader,
        )
    else:
        model, optimizer, train_loader = accelerator.prepare(model, optimizer, train_loader)

    train_iter = infinite_batches(train_loader)

    config = build_trainer_config(
        model_name=MODEL_NAME,
        args=args,
        device=device,
        mixed_precision=args.mixed_precision,
        num_processes=accelerator.num_processes,
        data={
            "num_colors": int(num_colors),
            "clip_frames": int(args.clip_frames),
            "frame_height": int(frame_height),
            "frame_width": int(frame_width),
            "source_frame_height": int(source_frame_height or frame_height),
            "source_frame_width": int(source_frame_width or frame_width),
        },
        model=build_model_config(
            args,
            num_parameters=num_parameters,
            discriminator_num_parameters=discriminator_num_parameters,
        ),
    )
    if is_main_process:
        save_json(output_dir / "config.json", config, indent=2)
        console.print(f"Config saved to {output_dir / 'config.json'}")
        console.print(json.dumps(config, indent=2))

        console.print(f"Training {MODEL_DISPLAY_NAME} on {len(train_dataset)} samples")
        console.print(f"Output directory: {output_dir}")
        console.print(f"Device: {device}")
        console.print(f"Model parameters: {num_parameters:,}")
        dist_type = getattr(accelerator.distributed_type, "value", str(accelerator.distributed_type))
        global_batch = args.batch_size * accelerator.num_processes
        effective_batch = global_batch * args.gradient_accumulation_steps
        console.print(
            f"Distributed runtime: type={dist_type}, processes={accelerator.num_processes}, "
            f"local_batch={args.batch_size}, global_batch={global_batch}, "
            f"accum_steps={args.gradient_accumulation_steps}, effective_batch={effective_batch}"
        )

    start_time = time.time()
    throughput_tracker = ThroughputTracker(window_steps=20)
    bytes_per_sample = None
    use_live_progress = sys.stdout.isatty() and is_main_process

    total_train_steps = max(args.max_steps - start_step, 0)
    with build_progress(use_live=use_live_progress) as progress:
        log_console = progress.console
        train_task = progress.add_task("Training", total=total_train_steps, status="")
        onehot_buffer: torch.Tensor | None = None
        decoder_noise_std_tensor = (
            torch.zeros((), device=device, dtype=torch.float32)
            if args.decoder_latent_noise_std > 0.0
            else None
        )
        for step in range(start_step, args.max_steps):
            aux_scale = auxiliary_loss_scale(
                step,
                schedule=args.aux_loss_schedule,
                warmup_steps=args.aux_loss_warmup_steps,
                start_scale=args.aux_loss_start_scale,
            )
            effective_kl_weight = args.kl_weight * aux_scale
            effective_next_frame_weight = args.next_frame_weight * aux_scale
            effective_temporal_smooth_weight = args.temporal_smooth_weight * aux_scale
            if decoder_noise_std_tensor is not None:
                decoder_noise_std_tensor.fill_(args.decoder_latent_noise_std * aux_scale)
            effective_decoder_noise_std: float | torch.Tensor = (
                decoder_noise_std_tensor if decoder_noise_std_tensor is not None else 0.0
            )
            gan_active = args.use_gan and step >= args.gan_start_step
            gan_discr_loss_value = 0.0
            gan_gen_loss_value = 0.0
            gan_real_logit_value = 0.0
            gan_fake_logit_value = 0.0
            gan_lecam_reg_value = 0.0
            next_frame_loss_value = 0.0
            temporal_smooth_loss_value = 0.0
            raw_kl_loss_value = 0.0
            predictive_active = args.predictive_reconstruction and step >= args.predictive_start_step

            # Accumulators for logging (averaged across micro-steps).
            accum_steps = args.gradient_accumulation_steps
            accum_loss_sum = 0.0
            accum_recon_sum = 0.0
            accum_accuracy_sum = 0.0
            accum_kl_sum = 0.0
            accum_raw_kl_sum = 0.0
            accum_nf_sum = 0.0
            accum_ts_sum = 0.0
            accum_gen_adv_sum = 0.0
            accum_observed_frame_sum = 0.0
            accum_dropped_latent_sum = 0.0
            grad_norm = 0.0
            fake_video_detached = None
            discriminator_real_inputs: torch.Tensor | None = None

            for _accum_idx in range(accum_steps):
                batch = next(train_iter)
                frames = batch["frames"].to(device, non_blocking=True)
                input_frames = frames
                if palette_aug_probs is not None:
                    input_frames = apply_palette_index_augmentation(
                        frames,
                        sample_prob=args.palette_aug_sample_prob,
                        replacement_prob=args.palette_aug_prob,
                        replacement_probs=palette_aug_probs,
                    )
                input_frames = frames_to_one_hot(input_frames, num_colors, dtype=onehot_dtype, out=onehot_buffer)
                onehot_buffer = input_frames
                if bytes_per_sample is None:
                    _, time_steps, height, width = frames.shape
                    bytes_per_sample = (
                        num_colors
                        * time_steps
                        * height
                        * width
                        * torch.tensor([], dtype=onehot_dtype).element_size()
                    )

                with accelerator.accumulate(model):
                    with accelerator.autocast():
                        outputs = model(
                            input_frames,
                            predictive_reconstruction=predictive_active,
                            predictive_max_drop_ratio=args.predictive_max_drop_ratio,
                            decoder_latent_noise_std=effective_decoder_noise_std,
                            decoder_latent_noise_prob=args.decoder_latent_noise_prob,
                        )
                    target_frames = frames.long()
                    recon_logits = outputs.logits
                    recon_targets = target_frames

                    pixel_weight = None
                    if args.temporal_change_boost > 0:
                        pixel_weight = temporal_change_weight(target_frames, boost=args.temporal_change_boost)
                    if use_sprite_masks:
                        sprite_mask = batch.get("sprite_mask")
                        if sprite_mask is not None:
                            pixel_weight = apply_binary_mask_loss_weight(
                                pixel_weight,
                                sprite_mask.to(device, non_blocking=True),
                                weight=args.sprite_mask_loss_weight,
                            )

                    # Upcast to float32 for numerically stable loss computation.
                    recon_loss = focal_cross_entropy(
                        recon_logits.float(),
                        recon_targets,
                        gamma=args.focal_gamma,
                        pixel_weight=pixel_weight,
                    )
                    accuracy = multiclass_accuracy(recon_logits, recon_targets)
                    kl_loss = vae_kl_loss(
                        outputs.posterior_mean.float(),
                        outputs.posterior_logvar.float(),
                        free_bits=args.kl_free_bits,
                    )
                    if args.kl_free_bits > 0.0:
                        raw_kl_loss = vae_kl_loss(
                            outputs.posterior_mean.detach().float(),
                            outputs.posterior_logvar.detach().float(),
                        )
                    loss = recon_loss + effective_kl_weight * kl_loss

                    # --- Auxiliary losses ---
                    with accelerator.autocast():
                        if next_frame_predictor is not None and effective_next_frame_weight > 0:
                            actions = batch["actions"].to(device, non_blocking=True)
                            nf_pred, nf_target = next_frame_predictor(outputs.posterior_mean, actions)
                            next_frame_loss = F.mse_loss(nf_pred, nf_target)
                            loss = loss + effective_next_frame_weight * next_frame_loss

                        if effective_temporal_smooth_weight > 0:
                            temporal_loss = temporal_smoothness_loss(outputs.posterior_mean)
                            loss = loss + effective_temporal_smooth_weight * temporal_loss

                    # GAN generator adversarial loss.
                    if gan_active and discriminator is not None:
                        discriminator_real_inputs = frames_to_one_hot(
                            target_frames,
                            num_colors,
                            dtype=onehot_dtype,
                            out=onehot_buffer,
                        )
                        onehot_buffer = discriminator_real_inputs
                        discriminator_real_inputs = smooth_palette_video_for_discriminator(
                            discriminator_real_inputs,
                            smoothing=args.gan_label_smoothing,
                        )
                        discriminator_real_inputs = palette_video_for_discriminator(
                            discriminator_real_inputs,
                            mode=args.gan_discriminator_mode,
                        )
                        set_requires_grad(discriminator, False)
                        with accelerator.autocast():
                            if args.gan_hard_fake:
                                fake_video = straight_through_hard_palette_video(outputs.logits)
                            else:
                                fake_video = outputs.logits.softmax(dim=1)
                            fake_video = smooth_palette_video_for_discriminator(
                                fake_video,
                                smoothing=args.gan_label_smoothing,
                            )
                            fake_video = palette_video_for_discriminator(
                                fake_video,
                                mode=args.gan_discriminator_mode,
                            )
                            gen_adv_loss = hinge_generator_loss(discriminator(fake_video))
                        fake_video_detached = fake_video.detach()
                        loss = loss + args.gan_weight * gen_adv_loss
                        accum_gen_adv_sum += gen_adv_loss.item()
                        del fake_video, gen_adv_loss

                    accelerator.backward(loss)

                    if accelerator.sync_gradients:
                        if args.max_grad_norm > 0:
                            grad_norm = accelerator.clip_grad_norm_(all_params, max_norm=args.max_grad_norm).item()

                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

                # Track per-micro-step scalars for logging (outside accumulate context).
                accum_loss_sum += loss.item()
                accum_recon_sum += recon_loss.item()
                accum_accuracy_sum += accuracy.item()
                accum_kl_sum += kl_loss.item()
                if args.kl_free_bits > 0.0:
                    accum_raw_kl_sum += raw_kl_loss.item()  # type: ignore[possibly-undefined]
                if next_frame_predictor is not None and effective_next_frame_weight > 0:
                    accum_nf_sum += next_frame_loss.item()  # type: ignore[possibly-undefined]
                if effective_temporal_smooth_weight > 0:
                    accum_ts_sum += temporal_loss.item()  # type: ignore[possibly-undefined]
                if predictive_active:
                    accum_observed_frame_sum += float(getattr(outputs, "observed_frames", frames.shape[1]))
                    accum_dropped_latent_sum += float(getattr(outputs, "dropped_latents", 0))

                del outputs, recon_logits, recon_targets, target_frames

            # --- End of micro-step loop ---
            scheduler.step()

            # Compute averaged loss values for logging.
            avg_loss = accum_loss_sum / accum_steps
            avg_recon = accum_recon_sum / accum_steps
            avg_accuracy = accum_accuracy_sum / accum_steps
            avg_kl = accum_kl_sum / accum_steps
            raw_kl_loss_value = accum_raw_kl_sum / accum_steps if args.kl_free_bits > 0.0 else avg_kl
            next_frame_loss_value = accum_nf_sum / accum_steps
            temporal_smooth_loss_value = accum_ts_sum / accum_steps
            gan_gen_loss_value = accum_gen_adv_sum / accum_steps
            predictive_observed_frames = accum_observed_frame_sum / accum_steps if predictive_active else 0.0
            predictive_dropped_latents = accum_dropped_latent_sum / accum_steps if predictive_active else 0.0

            # GAN discriminator step (once per optimizer step, using last micro-batch data).
            if gan_active and discriminator is not None and discriminator_optimizer is not None:
                set_requires_grad(discriminator, True)
                discriminator_optimizer.zero_grad(set_to_none=True)
                with accelerator.autocast():
                    real_scores = discriminator(discriminator_real_inputs)
                    fake_scores = discriminator(fake_video_detached)
                    discr_loss = hinge_discriminator_loss(real_scores, fake_scores)
                    if args.use_lecam and lecam_ema is not None:
                        lecam_reg = lecam_ema.regularizer(real_scores, fake_scores)
                        gan_lecam_reg_value = lecam_reg.item()
                        discr_loss = discr_loss + args.lecam_weight * lecam_reg
                accelerator.backward(discr_loss)
                if args.max_grad_norm > 0:
                    accelerator.clip_grad_norm_(discriminator.parameters(), max_norm=args.max_grad_norm)
                discriminator_optimizer.step()

                if args.use_lecam and lecam_ema is not None:
                    lecam_ema.update(real_scores.mean(), fake_scores.mean())

                gan_discr_loss_value = discr_loss.item()
                gan_real_logit_value = real_scores.mean().item()
                gan_fake_logit_value = fake_scores.mean().item()
                del real_scores, fake_scores, discr_loss, fake_video_detached

            samples_per_second, steps_per_second = throughput_tracker.update(
                samples=args.batch_size * accelerator.num_processes * accum_steps,
            )

            if is_main_process:
                status = (
                    f"res={current_frame_size} "
                    f"loss={avg_loss:.4f} recon={avg_recon:.4f} acc={avg_accuracy:.4f} "
                    f"kl={avg_kl:.4f} lr={scheduler.get_last_lr()[0]:.2e} "
                    f"gnorm={grad_norm:.2f} "
                    f"samp/s={samples_per_second:.0f} step/s={steps_per_second:.2f}"
                )
                if aux_loss_terms_enabled:
                    status += f" aux={aux_scale:.3f}"
                stats = gpu_stats(device)
                if "gpu_util_pct" in stats:
                    status += f" gpu={stats['gpu_util_pct']:.0f}%"
                if "gpu_mem_pct" in stats:
                    status += f" mem={stats['gpu_mem_pct']:.0f}%"
                if "gpu_temp_c" in stats:
                    status += f" temp={stats['gpu_temp_c']:.0f}C"
                if bytes_per_sample is not None:
                    status += f" MB/s={(samples_per_second * bytes_per_sample) / 2**20:.0f}"
                if predictive_active:
                    status += f" pred_obs={predictive_observed_frames:.0f} pred_drop={predictive_dropped_latents:.1f}"
                if gan_active:
                    status += f" g_adv={gan_gen_loss_value:.4f} d={gan_discr_loss_value:.4f}"
                    if args.use_lecam:
                        status += f" lecam={gan_lecam_reg_value:.4f}"
                if next_frame_predictor is not None:
                    status += f" nf={next_frame_loss_value:.4f}"
                if args.temporal_smooth_weight > 0:
                    status += f" ts={temporal_smooth_loss_value:.4f}"

                advance_progress(progress, train_task, status=status)

            log_due = should_log_step(
                step,
                start_step=start_step,
                log_interval=args.log_interval,
                max_steps=args.max_steps,
            )
            if log_due and is_main_process:
                train_row = {
                    "type": "train",
                    "step": step,
                    "frame_size": int(current_frame_size),
                    "loss": avg_loss,
                    "recon_loss": avg_recon,
                    "accuracy": avg_accuracy,
                    "kl_loss": avg_kl,
                    "grad_norm": grad_norm,
                    "lr": float(scheduler.get_last_lr()[0]),
                    "aux_loss_scale": aux_scale,
                    "effective_kl_weight": effective_kl_weight,
                    "samples_per_sec": round(samples_per_second, 1),
                    "steps_per_sec": round(steps_per_second, 2),
                }
                if args.kl_free_bits > 0.0:
                    train_row["raw_kl_loss"] = raw_kl_loss_value
                    train_row["kl_free_bits"] = float(args.kl_free_bits)
                train_row.update(gpu_stats(device))
                if bytes_per_sample is not None:
                    train_row["throughput_mb_per_sec"] = round((samples_per_second * bytes_per_sample) / 2**20, 1)
                if use_sprite_masks:
                    train_row["sprite_mask_loss_weight"] = float(args.sprite_mask_loss_weight)
                if predictive_active:
                    train_row["predictive_reconstruction"] = 1.0
                    train_row["predictive_observed_frames"] = predictive_observed_frames
                    train_row["predictive_dropped_latents"] = predictive_dropped_latents
                if gan_active:
                    train_row.update(
                        {
                            "gan_generator_loss": gan_gen_loss_value,
                            "gan_discriminator_loss": gan_discr_loss_value,
                            "gan_real_logit": gan_real_logit_value,
                            "gan_fake_logit": gan_fake_logit_value,
                        }
                    )
                    if args.use_lecam:
                        train_row["gan_lecam_reg"] = gan_lecam_reg_value
                if next_frame_predictor is not None:
                    train_row["next_frame_loss"] = next_frame_loss_value
                    train_row["effective_next_frame_weight"] = effective_next_frame_weight
                if args.temporal_smooth_weight > 0:
                    train_row["temporal_smooth_loss"] = temporal_smooth_loss_value
                    train_row["effective_temporal_smooth_weight"] = effective_temporal_smooth_weight
                metrics.append(train_row)

            if log_due and not use_live_progress and is_main_process:
                elapsed = time.time() - start_time
                examples_per_second = (
                    (step - start_step + 1)
                    * args.batch_size
                    * accelerator.num_processes
                    * accum_steps
                    / max(elapsed, 1e-6)
                )
                log_console.print(
                    f"step={step:06d} loss={avg_loss:.4f} recon={avg_recon:.4f} "
                    f"kl={avg_kl:.4f} lr={scheduler.get_last_lr()[0]:.2e} "
                    f"gnorm={grad_norm:.2f} ex/s={examples_per_second:.1f}"
                    + (
                        f" g_adv={gan_gen_loss_value:.4f} d={gan_discr_loss_value:.4f} "
                        f"real={gan_real_logit_value:.4f} fake={gan_fake_logit_value:.4f}"
                        if gan_active
                        else ""
                    )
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
            if eval_due or should_checkpoint:
                accelerator.wait_for_everyone()

            eval_line: str | None = None
            should_eval = eval_due
            if should_eval:
                if torch.cuda.is_available():
                    gc.collect()
                    torch.cuda.empty_cache()

                try:
                    eval_metrics, preview = evaluate_video_vae(
                        model,
                        eval_loader,
                        device=device,
                        num_colors=num_colors,
                        kl_weight=effective_kl_weight,
                        kl_free_bits=args.kl_free_bits,
                        onehot_dtype=onehot_dtype,
                        focal_gamma=args.focal_gamma,
                        temporal_change_boost=args.temporal_change_boost,
                        sprite_mask_loss_weight=args.sprite_mask_loss_weight,
                        eval_latent_noise_std=args.eval_latent_noise_std,
                        next_frame_predictor=next_frame_predictor,
                        next_frame_weight=effective_next_frame_weight,
                        temporal_smooth_weight=effective_temporal_smooth_weight,
                        accelerator=accelerator,
                        aggregate_losses=True,
                    )
                except torch.cuda.OutOfMemoryError:
                    if is_main_process:
                        log_console.print("[eval][OOM] Eval pass OOM; skipping this eval window.")
                    if torch.cuda.is_available():
                        gc.collect()
                        torch.cuda.empty_cache()
                else:
                    if is_main_process:
                        eval_metrics["type"] = "eval"
                        eval_metrics["step"] = step
                        eval_metrics["frame_size"] = int(current_frame_size)
                        eval_metrics["lr"] = float(scheduler.get_last_lr()[0])
                        eval_metrics["aux_loss_scale"] = aux_scale
                        eval_metrics["effective_kl_weight"] = effective_kl_weight
                        if args.kl_free_bits > 0.0:
                            eval_metrics["kl_free_bits"] = float(args.kl_free_bits)
                        eval_metrics["train_grad_norm"] = grad_norm
                        if next_frame_predictor is not None:
                            eval_metrics["effective_next_frame_weight"] = effective_next_frame_weight
                        if args.temporal_smooth_weight > 0:
                            eval_metrics["effective_temporal_smooth_weight"] = effective_temporal_smooth_weight
                        if use_sprite_masks:
                            eval_metrics["sprite_mask_loss_weight"] = float(args.sprite_mask_loss_weight)
                        metrics.append(eval_metrics)
                        save_metrics_json(output_dir / "metrics.json", metrics)

                        eval_line = (
                            f"eval step={step:06d} loss={eval_metrics['loss']:.4f} "
                            f"recon={eval_metrics['recon_loss']:.4f} acc={eval_metrics['accuracy']*100:.2f}% "
                            f"kl={eval_metrics['kl_loss']:.4f}"
                        )
                        if "sprite_accuracy" in eval_metrics:
                            eval_line += f" spr={eval_metrics['sprite_accuracy']*100:.2f}%"
                        if "noisy_accuracy" in eval_metrics:
                            eval_line += f" n_acc={eval_metrics['noisy_accuracy']*100:.2f}%"
                        if "noisy_sprite_accuracy" in eval_metrics:
                            eval_line += f" n_spr={eval_metrics['noisy_sprite_accuracy']*100:.2f}%"
                        if "latent_kurtosis" in eval_metrics:
                            eval_line += (
                                f" z_std={eval_metrics['latent_std']:.2f}"
                                f" z_max={eval_metrics['latent_max_abs']:.2f}"
                                f" kurt={eval_metrics['latent_kurtosis']:.2f}"
                            )

                        if preview is not None:
                            save_video_preview(
                                preview_path(output_dir, split="eval", step=step),
                                preview[0],
                                preview[1],
                                palette,
                                max_frames=args.clip_frames,
                            )

                        try:
                            save_random_train_preview(
                                preview_path(output_dir, split="train", step=step),
                                model=model,
                                train_dataset=train_dataset,
                                device=device,
                                num_colors=num_colors,
                                onehot_dtype=onehot_dtype,
                                palette=palette,
                                max_frames=args.clip_frames,
                                accelerator=accelerator,
                            )
                        except torch.cuda.OutOfMemoryError:
                            log_console.print("[eval][OOM] Train preview OOM; skipping preview image.")
                            if torch.cuda.is_available():
                                gc.collect()
                                torch.cuda.empty_cache()

                        if eval_metrics["loss"] < best_eval:
                            best_eval = eval_metrics["loss"]
                            save_training_state(
                                output_dir / "best.pt",
                                model=model,
                                optimizer=optimizer,
                                scheduler=scheduler,
                                scheduler_metadata=scheduler_metadata,
                                step=step,
                                best_eval=best_eval,
                                metrics=metrics,
                                accelerator=accelerator,
                                discriminator=discriminator,
                                discriminator_optimizer=discriminator_optimizer,
                                lecam_ema=lecam_ema,
                                next_frame_predictor=next_frame_predictor,
                            )
                            eval_line += f" | best={best_eval:.6f}"

                    del preview
                    if torch.cuda.is_available():
                        gc.collect()
                        torch.cuda.empty_cache()

            if should_checkpoint and is_main_process:
                if eval_line is not None:
                    eval_line += " | saved latest"
                else:
                    log_console.print(f"[checkpoint] Saving latest weights at step {step}")
                save_training_state(
                    output_dir / "latest.pt",
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scheduler_metadata=scheduler_metadata,
                    step=step,
                    best_eval=best_eval,
                    metrics=metrics,
                    accelerator=accelerator,
                    discriminator=discriminator,
                    discriminator_optimizer=discriminator_optimizer,
                    lecam_ema=lecam_ema,
                    next_frame_predictor=next_frame_predictor,
                )

            if eval_line is not None and is_main_process:
                log_console.print(eval_line)

            if eval_due or should_checkpoint:
                accelerator.wait_for_everyone()

    if is_main_process:
        save_metrics_json(output_dir / "metrics.json", metrics)


if __name__ == "__main__":
    main()
