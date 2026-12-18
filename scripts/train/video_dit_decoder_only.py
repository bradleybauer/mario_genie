#!/usr/bin/env python3
"""Train a causal decoder-only video-latent DiT with Diffusion Forcing & Accelerate.

Supervises all noisy frames in a single block-causal FlexAttention forward pass
using independent per-frame diffusion timesteps (Diffusion Forcing), mixed with
clean-history prefixes matching rolling KV-cache inference.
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

import diffusers
import numpy as np
import torch
from accelerate import Accelerator
from accelerate.utils import set_seed
from PIL import Image
from rich.console import Console
from torch.nn import functional as F
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
project_root_str = str(PROJECT_ROOT)
if project_root_str not in sys.path:
    sys.path.insert(0, project_root_str)

from src.data.latent_dataset import LatentSequenceDataset
from src.data.normalized_dataset import load_palette_tensor
from src.models.latent_utils import (
    FLOW_SAMPLERS,
    LatentNormalization,
    is_readable as _is_readable,
    load_json as _load_json,
    load_latent_normalization,
    load_latent_stats_path as _load_latent_stats_path,
    load_video_vae,
)
from src.models.video_dit_decoder_only import VideoLatentDiTDecoderOnly
from src.path_utils import resolve_workspace_path, serialize_project_path
from src.system_info import collect_system_info, get_available_memory, print_system_info
from src.training.posterior_noise import (
    LatentSequenceDatasetWithPosteriorLogvars,
    perturb_history_with_posterior_noise,
    posterior_logvars_available,
    posterior_noise_enabled,
)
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

console = Console()


# ---------------------------------------------------------------------------
# Timestep samplers & Diffusion Forcing schedule
# ---------------------------------------------------------------------------


class UniformTimestepSampler:
    def __init__(self, eps: float = 1e-3) -> None:
        self.eps = eps

    def sample(self, shape: tuple[int, ...], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return ((1.0 - self.eps) * torch.rand(shape, device=device) + self.eps).to(dtype)


class LogitNormalTimestepSampler:
    """Shifted logit-normal sampler concentrating on mid-range noise levels."""

    def __init__(self, std: float = 1.0, eps: float = 1e-3, uniform_prob: float = 0.1) -> None:
        self.std = std
        self.eps = eps
        self.uniform_prob = uniform_prob
        self._p999 = 3.0902 * std
        self._p005 = -2.5758 * std

    def sample(self, shape: tuple[int, ...], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        normal = torch.randn(shape, device=device) * self.std
        logitnormal = torch.sigmoid(normal)

        p999 = torch.sigmoid(torch.tensor(self._p999, device=device))
        p005 = torch.sigmoid(torch.tensor(self._p005, device=device))

        raw = (logitnormal - p005) / (p999 - p005)
        stretched = torch.where(raw >= self.eps, raw, 2.0 * self.eps - raw).clamp(self.eps, 1.0)

        uniform = (1.0 - self.eps) * torch.rand(shape, device=device) + self.eps
        mask = torch.rand(shape, device=device) > self.uniform_prob
        return torch.where(mask, stretched, uniform).to(dtype)


def sample_diffusion_forcing_batch(
    x0: torch.Tensor,
    t_sampler: UniformTimestepSampler | LogitNormalTimestepSampler,
    *,
    clean_history_prob: float = 0.30,
    clean_history_tail: int = 1,
    df_clean_frame_prob: float = 0.20,
    df_max_clean_prefix: int = 16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build per-frame Diffusion Forcing targets for a clip ``x0: (B, C, T, H, W)``.

    Returns ``(x_t, v_target, timesteps, eps, loss_mask)`` where:
      - ``timesteps`` has shape ``(B, T)`` with ``0.0`` on clean context frames
      - ``loss_mask`` is a bool tensor ``(B, T)`` marking noisy supervised frames
    """
    batch, _, total_latents, _, _ = x0.shape
    device = x0.device
    dtype = x0.dtype
    if total_latents < 2:
        raise ValueError(f"Expected at least 2 latents per clip, got {total_latents}")

    tail = max(1, min(int(clean_history_tail), total_latents - 1))
    max_prefix = max(1, min(int(df_max_clean_prefix), total_latents - 1))

    sampled_t = t_sampler.sample((batch, total_latents), device=device, dtype=dtype)
    timesteps = torch.zeros((batch, total_latents), device=device, dtype=dtype)

    for b in range(batch):
        if random.random() < clean_history_prob:
            # Deployment-exact clean history [0 .. T-tail-1], noisy tail [T-tail .. T-1]
            timesteps[b, total_latents - tail :] = sampled_t[b, total_latents - tail :]
        else:
            # Diffusion Forcing: clean initial prefix + independent per-frame noise
            prefix = random.randint(1, max_prefix)
            row_t = sampled_t[b, prefix:].clone()
            if df_clean_frame_prob > 0.0 and row_t.numel() > 1:
                keep_clean = torch.rand(row_t.shape, device=device) < df_clean_frame_prob
                # Ensure at least the final frame is noisy so every sample has loss signal.
                keep_clean[-1] = False
                row_t = torch.where(keep_clean, torch.zeros_like(row_t), row_t)
            timesteps[b, prefix:] = row_t

    loss_mask = timesteps > 0.0
    eps = torch.randn_like(x0)
    t_b = timesteps.view(batch, 1, total_latents, 1, 1)
    x_t = (1.0 - t_b) * x0 + t_b * eps
    v_target = eps - x0
    return x_t, v_target, timesteps, eps, loss_mask


def compute_masked_flow_loss(
    v_pred: torch.Tensor,
    v_target: torch.Tensor,
    loss_mask: torch.Tensor,
    *,
    loss_type: str,
    huber_delta: float,
) -> torch.Tensor:
    """Compute flow-matching loss averaged over all noisy frames ``loss_mask: (B, T)``."""
    if loss_type == "mse":
        per_elem = (v_pred - v_target).pow(2)
    else:
        per_elem = F.smooth_l1_loss(v_pred, v_target, beta=huber_delta, reduction="none")
    per_frame = per_elem.mean(dim=(1, 3, 4))  # (B, T)
    mask_f = loss_mask.to(dtype=per_frame.dtype)
    return (per_frame * mask_f).sum() / mask_f.sum().clamp_min(1.0)


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train causal VideoLatentDiTDecoderOnly with Diffusion Forcing & Accelerate."
    )
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)

    parser.add_argument("--disable-latent-normalization", action="store_true")
    parser.add_argument(
        "--disable-posterior-logvars",
        action="store_true",
        help="Disable VAE posterior-logvar clean-context noise perturbation.",
    )

    parser.add_argument("--context-latents", type=int, default=90)
    parser.add_argument(
        "--chunk-latents",
        type=int,
        default=1,
        help="Future chunk size for clean-history training samples & KV-cached rollout (default: 1).",
    )
    parser.add_argument(
        "--clean-history-prob",
        type=float,
        default=0.30,
        help="Fraction of training clips using all-clean history + noisy tail (exact inference match).",
    )
    parser.add_argument(
        "--df-clean-frame-prob",
        type=float,
        default=0.20,
        help="Per-frame probability of clean (t=0) frame inside Diffusion Forcing clips.",
    )
    parser.add_argument(
        "--df-max-clean-prefix",
        type=int,
        default=16,
        help="Maximum clean prefix length sampled at the start of Diffusion Forcing clips.",
    )
    parser.add_argument(
        "--action-drop-prob",
        type=float,
        default=0.0,
        help="Per-sample probability of dropping action conditioning (enables CFG at inference).",
    )
    parser.add_argument(
        "--ram-tokens-dir",
        type=str,
        default=None,
        help="Optional directory of pre-encoded RAMWorldModel state_tokens (from encode_ram_tokens.py).",
    )
    parser.add_argument(
        "--ram-token-noise-std",
        type=float,
        default=0.05,
        help="Gaussian noise std added to RAM state_tokens during training for open-loop robustness.",
    )
    parser.add_argument(
        "--ram-drop-prob",
        type=float,
        default=0.05,
        help="Per-sample probability of zeroing RAM tokens during training.",
    )

    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=min(os.cpu_count() or 1, 16))

    parser.add_argument("--max-steps", type=int, required=True)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.001)
    add_optimizer_args(parser)
    parser.add_argument("--warmup-steps", type=int, default=1000)

    parser.add_argument("--eval-samples", type=int, default=64)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument(
        "--eval-rollout-latents",
        type=int,
        default=16,
        help="Autoregressive KV-cached rollout horizon measured during eval (0 disables).",
    )
    parser.add_argument("--eval-rollout-samples", type=int, default=8)
    parser.add_argument("--eval-rollout-ode-steps", type=int, default=8)
    parser.add_argument(
        "--eval-rollout-ode-sampler",
        type=str,
        choices=FLOW_SAMPLERS,
        default="heun",
    )
    parser.add_argument("--log-interval", type=int, default=20)
    parser.add_argument("--eval-interval", type=int, default=2000)
    parser.add_argument("--checkpoint-interval", type=int, default=1000)

    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--action-dim", type=int, default=40)
    parser.add_argument("--num-layers", type=int, default=12)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--mlp-ratio", type=float, default=4.0)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument(
        "--position-encoding",
        type=str,
        choices=["learned", "temporal_rope"],
        default="temporal_rope",
    )
    parser.add_argument(
        "--spatial-position-encoding",
        type=str,
        choices=["learned", "rope"],
        default="rope",
    )

    parser.add_argument("--flow-loss", type=str, choices=["mse", "huber"], default="mse")
    parser.add_argument("--huber-delta", type=float, default=0.03)
    parser.add_argument("--grad-clip", type=float, default=10.0)
    parser.add_argument(
        "--timestep-sampler",
        type=str,
        choices=["uniform", "logit_normal"],
        default="logit_normal",
    )

    parser.add_argument("--posterior-history-noise-prob", type=float, default=0.25)
    parser.add_argument("--posterior-history-noise-scale", type=float, default=0.25)
    parser.add_argument("--posterior-logvar-key", type=str, default=None)

    parser.add_argument("--preview-ode-steps", type=int, default=8)
    parser.add_argument("--preview-ode-sampler", type=str, choices=FLOW_SAMPLERS, default="heun")
    parser.add_argument("--preview-interval", type=int, default=None)
    parser.add_argument("--preview-rollout-latents", type=int, default=64)

    parser.add_argument("--mixed-precision", type=str, default="bf16", choices=["no", "fp16", "bf16"])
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
    if args.chunk_latents < 1:
        parser.error("--chunk-latents must be >= 1")
    if args.num_layers < 1:
        parser.error("--num-layers must be >= 1")
    if not (0.0 <= args.clean_history_prob <= 1.0):
        parser.error("--clean-history-prob must be in [0, 1]")
    if not (0.0 <= args.df_clean_frame_prob <= 1.0):
        parser.error("--df-clean-frame-prob must be in [0, 1]")
    if not (0.0 <= args.action_drop_prob <= 1.0):
        parser.error("--action-drop-prob must be in [0, 1]")
    if not (0.0 <= args.posterior_history_noise_prob <= 1.0):
        parser.error("--posterior-history-noise-prob must be in [0, 1]")
    if args.posterior_history_noise_scale < 0.0:
        parser.error("--posterior-history-noise-scale must be >= 0")
    return args


# ---------------------------------------------------------------------------
# Helpers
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


class LatentWithRamTokensDataset(Dataset):
    """Wraps a LatentSequenceDataset to attach frame-aligned RAMWorldModel state_tokens."""

    def __init__(
        self,
        base_dataset: LatentSequenceDataset,
        ram_tokens_dir: Path,
        *,
        temporal_stride: int = 1,
    ) -> None:
        self.base = base_dataset
        self.ram_tokens_dir = Path(ram_tokens_dir).resolve()
        self.temporal_stride = max(1, int(temporal_stride))
        self._npz_cache: dict[int, Any] = {}
        self.tokens_by_file: list[np.ndarray] | None = None

        self.token_files = [self.ram_tokens_dir / p.name for p in base_dataset.data_files]
        missing = [p.name for p in self.token_files if not p.is_file()]
        if missing:
            raise FileNotFoundError(
                f"Missing {len(missing)} RAM token files in {self.ram_tokens_dir}, e.g. {missing[:3]}"
            )

        with np.load(self.token_files[0], mmap_mode="r") as probe:
            shape = probe["state_tokens"].shape
            if len(shape) != 3:
                raise ValueError(f"Expected state_tokens (T, S, D), got {shape}")
            self.num_ram_tokens = int(shape[1])
            self.ram_state_dim = int(shape[2])

        total_bytes = sum(p.stat().st_size for p in self.token_files)
        avail = get_available_memory()
        if avail > 0 and total_bytes < max(avail - 3 * 2**30, 0):
            loaded: list[np.ndarray] = []
            for path in self.token_files:
                with np.load(path) as npz:
                    loaded.append(np.asarray(npz["state_tokens"]))
            self.tokens_by_file = loaded

    def __len__(self) -> int:
        return len(self.base)

    def _slice_ram_tokens(self, file_idx: int, start_latent: int, num_latents: int) -> torch.Tensor:
        if self.tokens_by_file is not None:
            arr = self.tokens_by_file[file_idx]
        else:
            npz = self._npz_cache.get(file_idx)
            if npz is None:
                npz = np.load(self.token_files[file_idx], mmap_mode="r")
                self._npz_cache[file_idx] = npz
            arr = npz["state_tokens"]
        if self.temporal_stride == 1:
            sl = arr[start_latent : start_latent + num_latents]
        else:
            idxs = np.arange(start_latent, start_latent + num_latents) * self.temporal_stride
            idxs = np.clip(idxs, 0, arr.shape[0] - 1)
            sl = arr[idxs]
        return torch.from_numpy(np.asarray(sl).copy())

    def __getitem__(self, idx: int) -> dict[str, Any]:
        sample = self.base[idx]
        file_idx = int(sample["file_idx"])
        start_idx = int(sample["start_idx"])
        sample["ram_tokens"] = self._slice_ram_tokens(file_idx, start_idx, self.base.clip_latents)
        return sample

    def get_clip(self, file_idx: int, start_idx: int, num_latents: int) -> dict[str, Any]:
        sample = self.base.get_clip(file_idx, start_idx, num_latents)
        sample["ram_tokens"] = self._slice_ram_tokens(file_idx, start_idx, num_latents)
        return sample


def prepare_batch(
    batch: dict,
    *,
    device: torch.device,
    latent_normalization: LatentNormalization | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    actions = batch["actions"].to(device, non_blocking=True).long()
    latents = batch["latents"].to(device, non_blocking=True).float()
    if latent_normalization is not None:
        latents = latent_normalization.normalize(latents)
    ram_tokens: torch.Tensor | None = None
    if "ram_tokens" in batch and batch["ram_tokens"] is not None:
        ram_tokens = batch["ram_tokens"].to(device, non_blocking=True).float()
    return latents, actions, ram_tokens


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


@torch.no_grad()
def autoregressive_rollout_cached(
    raw_model: VideoLatentDiTDecoderOnly,
    *,
    seed_latents: torch.Tensor,
    all_actions: torch.Tensor,
    context_latents: int,
    rollout_latents: int,
    chunk_latents: int,
    ode_steps: int,
    ode_sampler: str,
    autocast_ctx,
    all_ram_tokens: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fast KV-cached autoregressive rollout returning ``(B, C, rollout_latents, H, W)``."""
    seed_ram = all_ram_tokens[:, :context_latents] if all_ram_tokens is not None else None
    with autocast_ctx():
        cache = raw_model.init_rolling_cache(
            seed_latents[:, :, -context_latents:],
            all_actions[:, :context_latents],
            max_cache_latents=context_latents,
            history_ram_tokens=seed_ram,
        )
    preds: list[torch.Tensor] = []
    produced = 0
    step_chunk = max(1, int(chunk_latents))
    while produced < rollout_latents:
        k = min(step_chunk, rollout_latents - produced)
        next_actions = all_actions[:, context_latents + produced : context_latents + produced + k]
        next_ram = (
            all_ram_tokens[:, context_latents + produced : context_latents + produced + k]
            if all_ram_tokens is not None
            else None
        )
        pred, cache = raw_model.step_rolling_cache(
            next_actions,
            cache,
            ode_steps=ode_steps,
            ode_sampler=ode_sampler,
            autocast_ctx=autocast_ctx,
            next_ram_tokens=next_ram,
        )
        preds.append(pred)
        produced += k
    return torch.cat(preds, dim=2)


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
    chunk_latents: int,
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
    raw_model = unwrap_model(model)
    assert isinstance(raw_model, VideoLatentDiTDecoderOnly)
    raw_model.eval()

    flow_losses: list[float] = []
    x0_mses: list[float] = []
    rollout_seen = 0
    rollout_mse_sum: torch.Tensor | None = None
    rollout_mae_sum: torch.Tensor | None = None

    with torch.no_grad():
        for batch in loader:
            latents, actions, ram_tokens = prepare_batch(
                batch,
                device=device,
                latent_normalization=latent_normalization,
            )
            # 1-step teacher-forced clean-history eval
            clip = latents[:, :, : context_latents + 1]
            clip_actions = actions[:, : context_latents + 1]
            clip_ram = ram_tokens[:, : context_latents + 1] if ram_tokens is not None else None
            B = int(clip.shape[0])
            t_last = t_sampler.sample((B, 1), device=device, dtype=clip.dtype)
            timesteps = torch.zeros((B, context_latents + 1), device=device, dtype=clip.dtype)
            timesteps[:, -1:] = t_last
            eps = torch.randn_like(clip[:, :, -1:])
            t_b = t_last.view(B, 1, 1, 1, 1)
            noisy_last = (1.0 - t_b) * clip[:, :, -1:] + t_b * eps
            v_target = eps - clip[:, :, -1:]
            model_in = torch.cat((clip[:, :, :-1], noisy_last), dim=2)

            with accelerator.autocast():
                v_pred_all = raw_model(model_in, clip_actions, timesteps, ram_tokens=clip_ram)
            v_pred = v_pred_all[:, :, -1:]
            if loss_type == "mse":
                fl = F.mse_loss(v_pred, v_target).item()
            else:
                fl = F.smooth_l1_loss(v_pred, v_target, beta=huber_delta).item()
            flow_losses.append(fl)
            x0_mses.append(F.mse_loss((eps - v_pred).float(), clip[:, :, -1:].float()).item())

            # Multi-step KV-cached autoregressive rollout eval
            rollout_count = min(int(eval_rollout_latents), max(int(latents.shape[2]) - context_latents, 0))
            if (
                raw_model.position_encoding == "temporal_rope"
                and eval_rollout_samples > 0
                and rollout_count > 0
                and rollout_seen < eval_rollout_samples
            ):
                take = min(B, eval_rollout_samples - rollout_seen)
                roll_ram = (
                    ram_tokens[:take, : context_latents + rollout_count]
                    if ram_tokens is not None
                    else None
                )
                pred_roll = autoregressive_rollout_cached(
                    raw_model,
                    seed_latents=latents[:take, :, :context_latents],
                    all_actions=actions[:take, : context_latents + rollout_count],
                    context_latents=context_latents,
                    rollout_latents=rollout_count,
                    chunk_latents=chunk_latents,
                    ode_steps=eval_rollout_ode_steps,
                    ode_sampler=eval_rollout_ode_sampler,
                    autocast_ctx=accelerator.autocast,
                    all_ram_tokens=roll_ram,
                )
                target_roll = latents[:take, :, context_latents : context_latents + rollout_count]
                err = pred_roll.float() - target_roll.float()
                per_t_mse = err.square().mean(dim=(0, 1, 3, 4)).cpu()
                per_t_mae = err.abs().mean(dim=(0, 1, 3, 4)).cpu()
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
    metrics: dict[str, float] = {
        "flow_loss": float(np.mean(flow_losses)),
        "x0_mse": float(np.mean(x0_mses)),
    }
    if rollout_seen > 0 and rollout_mse_sum is not None and rollout_mae_sum is not None:
        rollout_mse = rollout_mse_sum / float(rollout_seen)
        rollout_mae = rollout_mae_sum / float(rollout_seen)
        metrics["rollout_samples"] = int(rollout_seen)
        metrics["rollout_latents"] = int(rollout_mse.numel())
        metrics["rollout_mse"] = float(rollout_mse.mean().item())
        metrics["rollout_mae"] = float(rollout_mae.mean().item())
        metrics["rollout_terminal_mse"] = float(rollout_mse[-1].item())
    return metrics


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    train_clip_latents = args.context_latents + args.chunk_latents
    eval_clip_latents = max(train_clip_latents, args.context_latents + args.eval_rollout_latents)

    data_dir = _resolve_data_dir(args)
    output_dir = make_output_dir(
        project_root=PROJECT_ROOT,
        output_dir=args.output_dir,
        resume_from=args.resume_from,
        run_name=args.run_name,
        default_prefix="video_dit_decoder_only",
    )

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

    latent_meta_path = data_dir / "latent_config.json"
    latent_meta = _load_json(latent_meta_path) if latent_meta_path.is_file() else None

    posterior_logvar_key = (
        args.posterior_logvar_key
        or (latent_meta.get("posterior_logvar_key") if latent_meta is not None else None)
        or "logvars"
    )
    use_posterior_history_noise = (
        not args.disable_posterior_logvars
        and posterior_noise_enabled(
            probability=args.posterior_history_noise_prob,
            scale=args.posterior_history_noise_scale,
        )
    )

    dataset_cls = (
        LatentSequenceDatasetWithPosteriorLogvars
        if use_posterior_history_noise
        else LatentSequenceDataset
    )
    dataset_kwargs = {"posterior_logvar_key": posterior_logvar_key} if use_posterior_history_noise else {}

    with accelerator.main_process_first():
        dataset = dataset_cls(
            data_dir=data_dir,
            clip_latents=eval_clip_latents,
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
            f"'{posterior_logvar_key}'. Regenerate latents with posterior logvars or pass "
            "--disable-posterior-logvars."
        )

    latent_channels = int(dataset.latent_channels)
    action_frame_count = int(dataset.action_frame_count)
    latent_temporal_stride = int(latent_meta.get("latent_temporal_stride", 1)) if latent_meta else 1

    num_ram_tokens = 0
    ram_state_dim = 0
    ram_tokens_meta: dict[str, Any] | None = None
    ram_tokens_dir: Path | None = None
    wrapped_dataset: Dataset = dataset
    if args.ram_tokens_dir is not None:
        ram_tokens_dir = Path(args.ram_tokens_dir).resolve()
        ram_cfg_path = ram_tokens_dir / "ram_tokens_config.json"
        if ram_cfg_path.is_file():
            ram_tokens_meta = _load_json(ram_cfg_path)
        with accelerator.main_process_first():
            wrapped_dataset = LatentWithRamTokensDataset(
                dataset,
                ram_tokens_dir,
                temporal_stride=latent_temporal_stride,
            )
        num_ram_tokens = wrapped_dataset.num_ram_tokens
        ram_state_dim = wrapped_dataset.ram_state_dim
        if accelerator.is_main_process:
            console.print(
                f"[ram] Conditioning VideoDiT on {num_ram_tokens}x{ram_state_dim} RAM state_tokens "
                f"from {ram_tokens_dir} (noise_std={args.ram_token_noise_std}, drop={args.ram_drop_prob})",
                markup=False,
            )

    train_dataset, eval_dataset = split_train_eval_dataset(
        wrapped_dataset,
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

    latent_stats_path = _load_latent_stats_path(
        data_dir=data_dir,
        latent_meta=latent_meta,
        project_root=PROJECT_ROOT,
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

    # Palette & preview VAE
    palette: torch.Tensor | None = None
    video_vae: torch.nn.Module | None = None
    palette_path = data_dir / "palette.json"
    if palette_path.is_file():
        palette = load_palette_tensor(data_dir)

    vae_ckpt_path = _resolve_path(
        latent_meta.get("video_vae_checkpoint") if latent_meta else None,
        config_dir=data_dir,
    )
    vae_cfg_path = _resolve_path(
        latent_meta.get("video_vae_config_path") if latent_meta else None,
        config_dir=data_dir,
    )
    if not _is_readable(vae_cfg_path) and _is_readable(vae_ckpt_path) and vae_ckpt_path is not None:
        sibling = vae_ckpt_path.parent / "config.json"
        if sibling.is_file():
            vae_cfg_path = sibling
    if _is_readable(vae_ckpt_path) and _is_readable(vae_cfg_path) and vae_ckpt_path and vae_cfg_path:
        try:
            video_vae, _ = load_video_vae(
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

    actions_path = data_dir / "actions.json"
    actions_info = _load_json(actions_path)
    num_actions = int(actions_info["num_actions"])
    action_values_meta = actions_info.get("reduced_to_original_value")
    action_values = (
        [int(v) for v in action_values_meta]
        if action_values_meta is not None
        else list(range(num_actions))
    )

    model_config = dict(
        architecture="dit_decoder_only",
        latent_channels=latent_channels,
        num_actions=num_actions,
        action_frame_count=action_frame_count,
        action_dim=args.action_dim,
        action_values=action_values,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        mlp_ratio=args.mlp_ratio,
        dropout=args.dropout,
        max_latents=train_clip_latents,
        position_encoding=args.position_encoding,
        spatial_position_encoding=args.spatial_position_encoding,
        num_ram_tokens=num_ram_tokens,
        ram_state_dim=ram_state_dim,
    )
    init_config = dict(model_config)
    init_config.pop("architecture", None)
    model: torch.nn.Module = VideoLatentDiTDecoderOnly(**init_config).to(device)
    if args.gradient_checkpointing:
        model.set_gradient_checkpointing(True)

    diffusers_version = str(diffusers.__version__)
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if accelerator.is_main_process:
        console.print(f"[model] causal decoder-only DiT (Diffusion Forcing), diffusers={diffusers_version}")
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
    lr_scheduler = build_warmup_cosine_scheduler(
        optimizer,
        max_steps=args.max_steps,
        warmup_steps=max(args.warmup_steps, 0),
        min_lr_scale=0.1,
    )

    model, optimizer, train_loader = accelerator.prepare(model, optimizer, train_loader)
    t_sampler = (
        LogitNormalTimestepSampler()
        if args.timestep_sampler == "logit_normal"
        else UniformTimestepSampler()
    )

    start_step = 0
    best_eval = float("inf")
    metrics: list[dict] = []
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
            console.print(f"[resume] Loaded {ckpt_path} (next step={start_step}, best_eval={best_eval:.6f})")

    config = build_trainer_config(
        model_name="video_dit_decoder_only",
        args=args,
        device=device,
        mixed_precision=args.mixed_precision,
        num_processes=accelerator.num_processes,
        data={
            "latent_channels": latent_channels,
            "latent_height": int(dataset.latent_height),
            "latent_width": int(dataset.latent_width),
            "num_actions": num_actions,
            "action_frame_count": action_frame_count,
            "clip_latents": train_clip_latents,
            "context_latents": int(args.context_latents),
            "chunk_latents": int(args.chunk_latents),
            "eval_rollout_latents": int(args.eval_rollout_latents),
            "latent_stats_path": str(latent_stats_path) if latent_stats_path is not None else None,
            "latent_stats_version": int(latent_normalization.version) if latent_normalization is not None else None,
            "latent_normalization_scheme": latent_normalization.scheme if latent_normalization is not None else None,
            "posterior_logvar_key": posterior_logvar_key if use_posterior_history_noise else None,
            "posterior_history_noise_enabled": bool(use_posterior_history_noise),
            "ram_tokens_dir": serialize_project_path(ram_tokens_dir, project_root=PROJECT_ROOT) if ram_tokens_dir else None,
            "ram_world_model_checkpoint": ram_tokens_meta.get("ram_world_model_checkpoint") if ram_tokens_meta else None,
            "num_ram_tokens": int(num_ram_tokens),
            "ram_state_dim": int(ram_state_dim),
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

    preview_length = args.context_latents + args.preview_rollout_latents
    preview_eligible = (
        [
            (file_idx, latent_count)
            for file_idx, latent_count in enumerate(dataset.latent_counts)
            if latent_count >= preview_length
        ]
        if (video_vae is not None and palette is not None)
        else []
    )
    train_iter = infinite_batches(train_loader)
    use_live = sys.stdout.isatty() and accelerator.is_main_process
    start_time = time.time()
    throughput_tracker = ThroughputTracker(window_steps=20)
    train_log_path = output_dir / "train_log.jsonl"

    if accelerator.is_main_process:
        console.print(f"Training on {len(train_dataset)} samples | output: {output_dir}")

    with build_progress(use_live=use_live) as progress:
        log_console = progress.console
        task = progress.add_task("Training", total=max(args.max_steps - start_step, 0), status="")

        for step in range(start_step, args.max_steps):
            batch = next(train_iter)
            latents_full, actions_full, ram_tokens_full = prepare_batch(
                batch,
                device=device,
                latent_normalization=latent_normalization,
            )
            x0 = latents_full[:, :, :train_clip_latents]
            actions = actions_full[:, :train_clip_latents]
            ram_tokens = (
                ram_tokens_full[:, :train_clip_latents]
                if ram_tokens_full is not None
                else None
            )
            if ram_tokens is not None and args.ram_token_noise_std > 0.0:
                ram_tokens = ram_tokens + args.ram_token_noise_std * torch.randn_like(ram_tokens)

            x_t, v_target, timesteps, eps, loss_mask = sample_diffusion_forcing_batch(
                x0,
                t_sampler,
                clean_history_prob=args.clean_history_prob,
                clean_history_tail=args.chunk_latents,
                df_clean_frame_prob=args.df_clean_frame_prob,
                df_max_clean_prefix=args.df_max_clean_prefix,
            )

            # Optional VAE posterior-std perturbation on clean (t=0) context frames
            if use_posterior_history_noise:
                posterior_logvars = batch["posterior_logvars"][:, :, :train_clip_latents].to(
                    device, non_blocking=True
                ).float()
                perturbed_clean, _ = perturb_history_with_posterior_noise(
                    x0,
                    posterior_logvars,
                    latent_normalization=latent_normalization,
                    probability=args.posterior_history_noise_prob,
                    scale=args.posterior_history_noise_scale,
                    compute_stats=False,
                )
                clean_mask = (~loss_mask).view(x0.shape[0], 1, train_clip_latents, 1, 1)
                x_t = torch.where(clean_mask, perturbed_clean, x_t)

            action_mask: torch.Tensor | None = None
            if args.action_drop_prob > 0.0:
                keep = (torch.rand((x0.shape[0], 1), device=device) >= args.action_drop_prob).float()
                action_mask = keep.expand(x0.shape[0], train_clip_latents)

            ram_mask: torch.Tensor | None = None
            if ram_tokens is not None and args.ram_drop_prob > 0.0:
                keep_r = (torch.rand((x0.shape[0], 1), device=device) >= args.ram_drop_prob).float()
                ram_mask = keep_r.expand(x0.shape[0], train_clip_latents)

            with accelerator.autocast():
                v_pred = model(
                    x_t,
                    actions,
                    timesteps,
                    action_mask=action_mask,
                    ram_tokens=ram_tokens,
                    ram_mask=ram_mask,
                )
                loss = compute_masked_flow_loss(
                    v_pred,
                    v_target,
                    loss_mask,
                    loss_type=args.flow_loss,
                    huber_delta=args.huber_delta,
                )

            if not torch.isfinite(loss):
                optimizer.zero_grad(set_to_none=True)
                advance_progress(progress, task, status=f"loss=nonfinite(skip) lr={lr_scheduler.get_last_lr()[0]:.2e}")
                continue

            accelerator.backward(loss)
            grad_norm = accelerator.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip).item()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            lr_scheduler.step()

            loss_value = float(loss.item())
            samples_per_second, steps_per_second = throughput_tracker.update(
                samples=x0.shape[0] * accelerator.num_processes,
            )
            advance_progress(
                progress,
                task,
                status=f"loss={loss_value:.5f} lr={lr_scheduler.get_last_lr()[0]:.2e} sps={samples_per_second:.1f}",
            )

            log_due = should_log_step(
                step,
                start_step=start_step,
                log_interval=args.log_interval,
                max_steps=args.max_steps,
            )
            if accelerator.is_main_process and log_due:
                with torch.no_grad():
                    x0_pred = (eps - v_pred.detach()).float()
                    per_frame_x0 = (x0_pred - x0.float()).pow(2).mean(dim=(1, 3, 4))
                    m_f = loss_mask.float()
                    x0_mse = float(((per_frame_x0 * m_f).sum() / m_f.sum().clamp_min(1.0)).item())
                    noisy_frac = float(m_f.mean().item())
                entry = {
                    "type": "train",
                    "step": step,
                    "elapsed_s": round(time.time() - start_time, 1),
                    "loss": loss_value,
                    "x0_mse": x0_mse,
                    "noisy_frame_frac": noisy_frac,
                    "lr": float(lr_scheduler.get_last_lr()[0]),
                    "grad_norm": grad_norm,
                    "samples_per_second": round(samples_per_second, 2),
                    "steps_per_second": round(steps_per_second, 3),
                    **gpu_stats(device),
                }
                metrics.append(entry)
                with train_log_path.open("a") as fh:
                    fh.write(json.dumps(entry) + "\n")

            eval_due = eval_loader is not None and is_periodic_event_due(
                step, interval=args.eval_interval, max_steps=args.max_steps
            )
            should_checkpoint = is_periodic_event_due(
                step, interval=args.checkpoint_interval, max_steps=args.max_steps
            )
            preview_interval = args.preview_interval or args.eval_interval
            preview_due = is_periodic_event_due(
                step, interval=preview_interval, max_steps=args.max_steps
            )

            if eval_due or should_checkpoint or preview_due:
                accelerator.wait_for_everyone()

            eval_line: str | None = None
            if eval_due and accelerator.is_main_process and eval_loader is not None:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                eval_metrics = evaluate(
                    model,
                    loader=eval_loader,
                    device=device,
                    context_latents=args.context_latents,
                    chunk_latents=args.chunk_latents,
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
                metrics.append(eval_metrics)

                eval_line = (
                    f"eval step={step:06d} flow_loss={eval_metrics['flow_loss']:.6f} "
                    f"x0_mse={eval_metrics['x0_mse']:.6f} gnorm={grad_norm:.2f}"
                )
                if "rollout_mse" in eval_metrics:
                    eval_line += (
                        f" rollout_mse={eval_metrics['rollout_mse']:.6f}"
                        f" terminal={eval_metrics['rollout_terminal_mse']:.6f}"
                    )
                if eval_metrics["flow_loss"] < best_eval:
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
                assert isinstance(preview_model, VideoLatentDiTDecoderOnly)
                was_training = preview_model.training
                preview_model.eval()
                with torch.no_grad():
                    try:
                        t0_preview = time.perf_counter()
                        episode_index, episode_latent_count = random.choice(preview_eligible)
                        clip_start_latent = random.randint(0, episode_latent_count - preview_length)
                        preview_clip = (
                            wrapped_dataset.get_clip(episode_index, clip_start_latent, preview_length)
                            if isinstance(wrapped_dataset, LatentWithRamTokensDataset)
                            else dataset.get_clip(episode_index, clip_start_latent, preview_length)
                        )
                        preview_batch: dict[str, Any] = {
                            "latents": preview_clip["latents"].unsqueeze(0),
                            "actions": preview_clip["actions"].unsqueeze(0),
                        }
                        if "ram_tokens" in preview_clip:
                            preview_batch["ram_tokens"] = preview_clip["ram_tokens"].unsqueeze(0)
                        reference_latents, reference_actions, reference_ram = prepare_batch(
                            preview_batch,
                            device=device,
                            latent_normalization=latent_normalization,
                        )
                        seed = reference_latents[:, :, : args.context_latents]
                        t0_roll = time.perf_counter()
                        pred_future = autoregressive_rollout_cached(
                            preview_model,
                            seed_latents=seed,
                            all_actions=reference_actions,
                            context_latents=args.context_latents,
                            rollout_latents=args.preview_rollout_latents,
                            chunk_latents=args.chunk_latents,
                            ode_steps=args.preview_ode_steps,
                            ode_sampler=args.preview_ode_sampler,
                            autocast_ctx=accelerator.autocast,
                            all_ram_tokens=reference_ram,
                        )
                        rollout_latents = torch.cat((seed, pred_future), dim=2)
                        if torch.cuda.is_available():
                            torch.cuda.synchronize()
                        t_roll = time.perf_counter() - t0_roll

                        def _denorm(z: torch.Tensor) -> torch.Tensor:
                            return latent_normalization.denormalize(z) if latent_normalization else z

                        t0_dec = time.perf_counter()
                        rollout_frames = latents_to_frame_indices(video_vae, _denorm(rollout_latents), accelerator=accelerator)
                        ref_frames = latents_to_frame_indices(video_vae, _denorm(reference_latents), accelerator=accelerator)
                        if torch.cuda.is_available():
                            torch.cuda.synchronize()
                        t_dec = time.perf_counter() - t0_dec

                        out_path = preview_path(output_dir, split="rollout", step=step)
                        save_rollout_preview(
                            out_path,
                            frames_gt=ref_frames[0, args.context_latents :],
                            frames_pred=rollout_frames[0, args.context_latents :],
                            palette=palette,
                        )
                        log_console.print(
                            f"[rollout] {time.perf_counter() - t0_preview:.1f}s total "
                            f"(ctx={args.context_latents} pred={args.preview_rollout_latents} "
                            f"rollout={t_roll:.1f}s decode={t_dec:.1f}s) -> {out_path}",
                            markup=False,
                        )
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
        console.print(f"Training complete. Best eval flow_loss={best_eval:.6f}")


if __name__ == "__main__":
    main()
