#!/usr/bin/env python3
"""Train the unified joint Video (Flow Matching) + NES RAM (Categorical) World Model.

Jointly trains a single causal 3D-RoPE decoder-only Transformer with:
- Two-stage intra-frame block-causal FlexAttention (RAM sees past Video+RAM;
  Video sees past Video+RAM + current-frame RAM).
- Diffusion Forcing flow-matching loss on video latents + focal change-boosted
  categorical cross-entropy on NES RAM bytes.
- Cross-modal anti-desync regularization: frame-level RAM masking and random
  RAM byte corruption force the backbone to continuously ground RAM in Video
  and Video in RAM.

Usage:
    # Fast local sanity check
    uv run python scripts/train/video_ram_joint.py \
      --run-name joint_sanity --context-latents 32 \
      --d-model 256 --num-layers 6 --num-heads 8 \
      --batch-size 8 --max-steps 2000 --disable-posterior-logvars --compile

    # Full-scale 2-GPU remote training
    uv run accelerate launch --num_processes 2 scripts/train/video_ram_joint.py \
      --run-name video_ram_joint_ctx32 \
      --context-latents 32 --d-model 512 --num-layers 8 --num-heads 8 \
      --batch-size 16 --num-workers 8 --max-steps 200000 \
      --lr 3e-4 --warmup-steps 2000 --disable-posterior-logvars --compile
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext as _null_cm
import gc
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from accelerate import Accelerator
from accelerate.utils import set_seed
from rich.console import Console
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.latent_dataset import LatentSequenceDataset
from src.data.normalized_dataset import load_palette_tensor
from src.models.latent_utils import (
    FLOW_SAMPLERS,
    LatentNormalization,
    load_json as _load_json,
    load_latent_normalization,
    load_latent_stats_path as _load_latent_stats_path,
    load_video_vae,
)
from src.models.video_dit import (
    POSITION_ENCODINGS,
    SPATIAL_POSITION_ENCODINGS,
)
from src.models.video_ram_joint import VideoRamJointWorldModel
from src.path_utils import resolve_workspace_path, serialize_project_path
from src.plot_style import apply_plot_style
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

# Reuse exact Diffusion Forcing batch sampler, timestep samplers & masked flow loss from video_dit_decoder_only
from scripts.train.video_dit_decoder_only import (
    LogitNormalTimestepSampler,
    UniformTimestepSampler,
    compute_masked_flow_loss,
    latents_to_frame_indices,
    sample_diffusion_forcing_batch,
    save_rollout_preview,
)

apply_plot_style()
console = Console()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train unified joint Video (Flow Matching) + NES RAM (Categorical) World Model."
    )
    parser.add_argument("--data-dir", type=str, default=None, help="Directory of pre-encoded video latents (default: data/latents).")
    parser.add_argument("--ram-dir", type=str, default=None, help="Directory of RAM episodes & ram_addresses.json (default: data/ram if present else data/normalized).")
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--disable-latent-normalization", action="store_true")
    parser.add_argument("--disable-posterior-logvars", action="store_true")

    # Sequence & Diffusion Forcing
    parser.add_argument("--context-latents", type=int, default=32)
    parser.add_argument("--clean-history-prob", type=float, default=0.3)
    parser.add_argument("--df-clean-frame-prob", type=float, default=0.2)
    parser.add_argument("--df-max-clean-prefix", type=int, default=16)
    parser.add_argument(
        "--clean-history-noise-prob",
        type=float,
        default=0.35,
        help="Probability of adding mild flow noise t_h ~ U(0, max_t) to clean history frames for rollout norm stabilization.",
    )
    parser.add_argument(
        "--clean-history-noise-max-t",
        type=float,
        default=0.08,
        help="Maximum flow-matching noise level applied to clean history frames.",
    )
    parser.add_argument(
        "--eval-history-timestep",
        type=float,
        default=0.0,
        help="History timestep committed during closed-loop KV rollout eval/previews (default: 0.0).",
    )
    parser.add_argument("--action-drop-prob", type=float, default=0.10)

    # Joint RAM loss & cross-modal anti-desync regularization
    parser.add_argument("--ram-loss-weight", type=float, default=1.0, help="Weight on RAM categorical CE loss.")
    parser.add_argument("--focal-gamma", type=float, default=1.0)
    parser.add_argument("--change-boost", type=float, default=5.0)
    parser.add_argument(
        "--ram-frame-drop-prob",
        type=float,
        default=0.08,
        help="Per-frame probability of masking prev_ram input & stay-gate so RAM head must ground in video history.",
    )
    parser.add_argument(
        "--ram-seq-drop-prob",
        type=float,
        default=0.05,
        help="Per-sequence probability of masking all prev_ram inputs (pure video-only resilience).",
    )
    parser.add_argument(
        "--ram-corrupt-batch-prob",
        type=float,
        default=0.15,
        help="Fraction of training sequences that receive random input RAM byte corruption.",
    )
    parser.add_argument(
        "--ram-corrupt-addr-prob",
        type=float,
        default=0.02,
        help="Per-byte corruption probability on selected sequences (trains cross-modal drift healing).",
    )
    parser.add_argument(
        "--ram-corrupt-anneal-start-frac",
        type=float,
        default=0.75,
        help="Fraction of max_steps after which RAM drop/corruption linearly anneals down (1.0 disables).",
    )
    parser.add_argument(
        "--ram-corrupt-min-scale",
        type=float,
        default=0.15,
        help="Final multiplier on RAM drop/corruption at max_steps.",
    )

    # Optimization & EMA
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=min(os.cpu_count() or 1, 8))
    parser.add_argument("--max-steps", type=int, required=True)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    add_optimizer_args(parser)
    parser.add_argument("--warmup-steps", type=int, default=2000)
    parser.add_argument("--grad-clip", type=float, default=10.0)
    parser.add_argument("--ema-decay", type=float, default=0.999, help="EMA weight decay (0.0 disables EMA).")
    parser.add_argument("--ema-start-step", type=int, default=1000, help="Step to begin EMA averaging.")

    # Architecture
    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--action-dim", type=int, default=32)
    parser.add_argument("--num-layers", type=int, default=8)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--mlp-ratio", type=float, default=4.0)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument(
        "--modality-specific-ffn",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use Mixture-of-Transformers (separate RAM & Video FFNs/AdaLN with shared attention).",
    )
    parser.add_argument("--position-encoding", type=str, choices=POSITION_ENCODINGS, default="temporal_rope")
    parser.add_argument("--spatial-position-encoding", type=str, choices=SPATIAL_POSITION_ENCODINGS, default="rope")
    parser.add_argument("--ram-embed-dim", type=int, default=8)
    parser.add_argument("--disable-binary-bits", action="store_true")
    parser.add_argument(
        "--ram-chunked",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use game-agnostic contiguous RAM chunking (un-pinched per-chunk input & output heads).",
    )
    parser.add_argument("--num-ram-tokens", type=int, default=8)
    parser.add_argument("--ram-state-dim", type=int, default=128)
    parser.add_argument("--ram-head-dim", type=int, default=384)
    parser.add_argument("--stay-gate-init-bias", type=float, default=3.0)

    # Flow matching
    parser.add_argument("--flow-loss", type=str, choices=("mse", "huber"), default="mse")
    parser.add_argument("--huber-delta", type=float, default=0.03)
    parser.add_argument("--timestep-sampler", type=str, choices=("uniform", "logit_normal"), default="logit_normal")
    parser.add_argument("--posterior-history-noise-prob", type=float, default=0.25)
    parser.add_argument("--posterior-history-noise-scale", type=float, default=0.25)
    parser.add_argument("--posterior-logvar-key", type=str, default=None)

    # Eval, logging & previews
    parser.add_argument("--eval-samples", type=int, default=64)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--eval-rollout-latents", type=int, default=16)
    parser.add_argument("--eval-rollout-samples", type=int, default=8)
    parser.add_argument("--eval-rollout-ode-steps", type=int, default=8)
    parser.add_argument("--eval-rollout-ode-sampler", type=str, choices=FLOW_SAMPLERS, default="heun")
    parser.add_argument("--log-interval", type=int, default=20)
    parser.add_argument("--eval-interval", type=int, default=5000)
    parser.add_argument("--checkpoint-interval", type=int, default=5000)
    parser.add_argument("--preview-ode-steps", type=int, default=8)
    parser.add_argument("--preview-ode-sampler", type=str, choices=FLOW_SAMPLERS, default="heun")
    parser.add_argument("--preview-interval", type=int, default=None)
    parser.add_argument("--preview-rollout-latents", type=int, default=64)

    # Runtime
    parser.add_argument("--mixed-precision", type=str, choices=("no", "fp16", "bf16"), default="bf16")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume-from", type=str, default=None)
    args = parser.parse_args()

    if args.context_latents < 1:
        parser.error("--context-latents must be >= 1")
    if args.ram_loss_weight < 0.0:
        parser.error("--ram-loss-weight must be >= 0")
    return args


# ---------------------------------------------------------------------------
# Dataset & helpers
# ---------------------------------------------------------------------------


def _resolve_latent_dir(args: argparse.Namespace) -> Path:
    if args.data_dir is not None:
        p = Path(args.data_dir).resolve()
        if not p.is_dir():
            raise FileNotFoundError(f"Latent dataset directory not found: {p}")
        return p
    candidate = PROJECT_ROOT / "data" / "latents"
    if candidate.is_dir():
        return candidate.resolve()
    raise FileNotFoundError("Could not infer --data-dir. Pass it explicitly.")


def _resolve_ram_dir(args: argparse.Namespace) -> Path:
    if args.ram_dir is not None:
        p = Path(args.ram_dir).resolve()
        if not p.is_dir():
            raise FileNotFoundError(f"RAM dataset directory not found: {p}")
        return p
    for rel in ("data/ram", "data/normalized"):
        cand = PROJECT_ROOT / rel
        if cand.is_dir() and (cand / "ram_addresses.json").is_file():
            return cand.resolve()
    raise FileNotFoundError("Could not infer --ram-dir with ram_addresses.json. Pass --ram-dir explicitly.")


def _resolve_path(value: str | None, *, config_dir: Path | None = None) -> Path | None:
    return resolve_workspace_path(value, project_root=PROJECT_ROOT, config_dir=config_dir)


class LatentWithRawRamDataset(Dataset):
    """Wraps a LatentSequenceDataset to attach frame-aligned raw uint8 NES RAM slices."""

    def __init__(
        self,
        base_dataset: LatentSequenceDataset,
        ram_dir: Path,
        *,
        temporal_stride: int = 1,
    ) -> None:
        self.base = base_dataset
        self.ram_dir = Path(ram_dir).resolve()
        self.temporal_stride = max(1, int(temporal_stride))
        self._npz_cache: dict[int, Any] = {}
        self.ram_by_file: list[np.ndarray] | None = None

        self.ram_files = [self.ram_dir / p.name for p in base_dataset.data_files]
        missing = [p.name for p in self.ram_files if not p.is_file()]
        if missing:
            raise FileNotFoundError(
                f"Missing {len(missing)} RAM episode files in {self.ram_dir}, e.g. {missing[:3]}"
            )

        with np.load(self.ram_files[0], mmap_mode="r") as probe:
            ram_shape = probe["ram"].shape
            if len(ram_shape) != 2:
                raise ValueError(f"Expected ram shape (T, N_addr), got {ram_shape}")
            self.n_addresses = int(ram_shape[1])

        # Estimate uncompressed uint8 RAM size; cache in host RAM if plenty of headroom.
        total_frames = sum(int(c) * self.temporal_stride for c in base_dataset.latent_counts)
        est_bytes = total_frames * self.n_addresses
        avail = get_available_memory()
        if avail > 0 and est_bytes < max(avail - 4 * 2**30, 0):
            loaded: list[np.ndarray] = []
            for path in self.ram_files:
                with np.load(path) as npz:
                    loaded.append(np.asarray(npz["ram"], dtype=np.uint8))
            self.ram_by_file = loaded

    def __len__(self) -> int:
        return len(self.base)

    def _slice_ram_plus1(self, file_idx: int, start_latent: int, num_latents: int) -> torch.Tensor:
        """Return ``(num_latents + 1, N_addr)`` uint8 covering ``[start-1, start, ..., start+num-1]``."""
        if self.ram_by_file is not None:
            arr = self.ram_by_file[file_idx]
        else:
            npz = self._npz_cache.get(file_idx)
            if npz is None:
                npz = np.load(self.ram_files[file_idx], mmap_mode="r")
                self._npz_cache[file_idx] = npz
            arr = npz["ram"]
        max_f = int(arr.shape[0]) - 1
        idxs = (np.arange(start_latent - 1, start_latent + num_latents) * self.temporal_stride)
        idxs = np.clip(idxs, 0, max_f)
        return torch.from_numpy(np.asarray(arr[idxs], dtype=np.uint8).copy())

    def __getitem__(self, idx: int) -> dict[str, Any]:
        sample = self.base[idx]
        file_idx = int(sample["file_idx"])
        start_idx = int(sample["start_idx"])
        sample["ram_plus1"] = self._slice_ram_plus1(file_idx, start_idx, self.base.clip_latents)
        return sample

    def get_clip(self, file_idx: int, start_idx: int, num_latents: int) -> dict[str, Any]:
        sample = self.base.get_clip(file_idx, start_idx, num_latents)
        sample["ram_plus1"] = self._slice_ram_plus1(file_idx, start_idx, num_latents)
        return sample


def prepare_joint_batch(
    batch: dict[str, Any],
    *,
    device: torch.device,
    latent_normalization: LatentNormalization | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(latents, actions, prev_ram, target_ram)`` on ``device``."""
    actions = batch["actions"].to(device, non_blocking=True).long()
    latents = batch["latents"].to(device, non_blocking=True).float()
    if latent_normalization is not None:
        latents = latent_normalization.normalize(latents)
    ram_plus1 = batch["ram_plus1"].to(device, non_blocking=True).to(torch.uint8)
    prev_ram = ram_plus1[:, :-1]
    target_ram = ram_plus1[:, 1:]
    return latents, actions, prev_ram, target_ram


class ModelEMA:
    """Float32 Exponential Moving Average of model parameters (rank-0 only)."""

    def __init__(self, model: torch.nn.Module, *, decay: float = 0.999, start_step: int = 1000) -> None:
        self.decay = float(decay)
        self.start_step = int(start_step)
        self.num_updates = 0
        self.shadow: dict[str, torch.Tensor] = {
            name: param.detach().float().clone()
            for name, param in model.named_parameters()
            if param.requires_grad
        }

    @torch.no_grad()
    def update(self, model: torch.nn.Module, *, step: int) -> None:
        if step < self.start_step:
            for name, param in model.named_parameters():
                if name in self.shadow:
                    self.shadow[name].copy_(param.detach().float())
            return
        self.num_updates += 1
        # Warm up effective decay smoothly from 0 -> self.decay over early EMA updates.
        eff_decay = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        shadow_list: list[torch.Tensor] = []
        src_list: list[torch.Tensor] = []
        for name, param in model.named_parameters():
            if name in self.shadow:
                shadow_list.append(self.shadow[name])
                src_list.append(param.detach().float())
        if shadow_list:
            torch._foreach_lerp_(shadow_list, src_list, 1.0 - eff_decay)

    @contextmanager
    def apply_to(self, model: torch.nn.Module):
        """Temporarily swap EMA weights into ``model`` for eval/preview, then restore."""
        backups: dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name in self.shadow:
                    backups[name] = param.detach().clone()
                    param.copy_(self.shadow[name].to(device=param.device, dtype=param.dtype))
        try:
            yield
        finally:
            with torch.no_grad():
                for name, param in model.named_parameters():
                    if name in backups:
                        param.copy_(backups[name])

    def export_model_state_dict(self, model: torch.nn.Module) -> dict[str, torch.Tensor]:
        """Return full state_dict (including buffers) with EMA parameter weights on CPU."""
        state: dict[str, torch.Tensor] = {}
        for k, v in model.state_dict().items():
            clean_k = k.removeprefix("_orig_mod.")
            if clean_k in self.shadow:
                state[clean_k] = self.shadow[clean_k].to(dtype=v.dtype).detach().cpu()
            else:
                state[clean_k] = v.detach().cpu()
        return state

    def load_from_state_dict(self, state: dict[str, torch.Tensor], *, num_updates: int = 0) -> None:
        self.num_updates = int(num_updates)
        with torch.no_grad():
            for name, tensor in self.shadow.items():
                src = state.get(name)
                if src is None:
                    src = state.get(f"_orig_mod.{name}")
                if src is not None:
                    tensor.copy_(src.to(device=tensor.device, dtype=torch.float32))


def _ram_corrupt_anneal_scale(
    step: int,
    *,
    max_steps: int,
    start_frac: float,
    min_scale: float,
) -> float:
    if start_frac >= 1.0 or max_steps <= 1:
        return 1.0
    start_step = int(round(float(start_frac) * float(max_steps)))
    if step <= start_step:
        return 1.0
    denom = max(1, max_steps - 1 - start_step)
    prog = min(1.0, max(0.0, (step - start_step) / float(denom)))
    return float(1.0 + prog * (float(min_scale) - 1.0))


def save_training_state(
    path: Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: LambdaLR,
    model_config: dict[str, Any],
    values_per_address: list[list[int]],
    kept_addresses: list[int],
    step: int,
    best_eval: float,
    metrics: list[dict[str, Any]],
    accelerator: Accelerator | None = None,
    ema: ModelEMA | None = None,
    include_train_model: bool = True,
) -> None:
    raw_state = get_model_state_dict(model, accelerator=accelerator)
    if ema is not None:
        raw_mod = unwrap_model(model)
        eval_state = ema.export_model_state_dict(raw_mod)
    else:
        eval_state = raw_state
    state: dict[str, Any] = {
        "model": eval_state,
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "model_config": model_config,
        "values_per_address": values_per_address,
        "kept_addresses": kept_addresses,
        "step": step,
        "best_eval": best_eval,
        "metrics": metrics,
        "ema_enabled": ema is not None,
        "ema_num_updates": ema.num_updates if ema is not None else 0,
    }
    if ema is not None and include_train_model:
        state["train_model"] = raw_state
    torch.save(state, path)


@torch.no_grad()
def joint_rollout_cached(
    model: VideoRamJointWorldModel,
    *,
    seed_latents: torch.Tensor,
    seed_prev_ram: torch.Tensor,
    last_seed_ram: torch.Tensor,
    all_actions: torch.Tensor,
    rollout_latents: int,
    ode_steps: int,
    ode_sampler: str,
    autocast_ctx,
    history_timestep: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Closed-loop joint KV-cached rollout returning ``(pred_video, pred_ram)``."""
    ctx = int(seed_latents.shape[2])
    with autocast_ctx():
        cache = model.init_rolling_cache(
            seed_latents,
            seed_prev_ram,
            all_actions[:, :ctx],
            last_seed_ram,
            max_cache_latents=ctx,
            history_timestep=history_timestep,
        )
    vids: list[torch.Tensor] = []
    rams: list[torch.Tensor] = []
    for offset in range(rollout_latents):
        next_act = all_actions[:, ctx + offset : ctx + offset + 1]
        pred_v, pred_r, cache = model.step_rolling_cache(
            next_act,
            cache,
            ode_steps=ode_steps,
            ode_sampler=ode_sampler,
            autocast_ctx=autocast_ctx,
            history_timestep=history_timestep,
            return_ram=True,
        )
        vids.append(pred_v)
        rams.append(pred_r)
    return torch.cat(vids, dim=2), torch.cat(rams, dim=1)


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
    eval_history_timestep: float,
    accelerator: Accelerator,
    loss_type: str,
    huber_delta: float,
    focal_gamma: float,
    change_boost: float,
    ram_loss_weight: float,
    latent_normalization: LatentNormalization | None,
    t_sampler: UniformTimestepSampler | LogitNormalTimestepSampler,
) -> dict[str, float]:
    raw_model = unwrap_model(model)
    assert isinstance(raw_model, VideoRamJointWorldModel)
    raw_model.eval()

    flow_losses: list[float] = []
    x0_mses: list[float] = []
    ram_losses: list[float] = []
    ram_acc_all_list: list[float] = []
    ram_acc_chg_list: list[float] = []

    rollout_seen = 0
    rollout_mse_sum: torch.Tensor | None = None
    rollout_ram_correct = 0.0
    rollout_ram_total = 0.0
    rollout_ram_chg_correct = 0.0
    rollout_ram_chg_total = 0.0

    with torch.no_grad():
        for batch in loader:
            latents, actions, prev_ram, target_ram = prepare_joint_batch(
                batch, device=device, latent_normalization=latent_normalization
            )
            clip_len = context_latents + 1
            clip = latents[:, :, :clip_len]
            clip_actions = actions[:, :clip_len]
            clip_prev_ram = prev_ram[:, :clip_len]
            clip_target_ram = target_ram[:, :clip_len]
            B = int(clip.shape[0])

            t_last = t_sampler.sample((B, 1), device=device, dtype=clip.dtype)
            timesteps = torch.zeros((B, clip_len), device=device, dtype=clip.dtype)
            timesteps[:, -1:] = t_last
            eps = torch.randn_like(clip[:, :, -1:])
            t_b = t_last.view(B, 1, 1, 1, 1)
            noisy_last = (1.0 - t_b) * clip[:, :, -1:] + t_b * eps
            v_target = eps - clip[:, :, -1:]
            model_in = torch.cat((clip[:, :, :-1], noisy_last), dim=2)

            with accelerator.autocast():
                out = raw_model(model_in, clip_prev_ram, clip_actions, timesteps)
            v_pred = out.velocity[:, :, -1:]
            if loss_type == "mse":
                fl = F.mse_loss(v_pred, v_target).item()
            else:
                fl = F.smooth_l1_loss(v_pred, v_target, beta=huber_delta).item()
            flow_losses.append(fl)
            x0_mses.append(F.mse_loss((eps - v_pred).float(), clip[:, :, -1:].float()).item())

            rl = raw_model.ram_categorical_loss(
                out.ram_logits[:, -1:],
                clip_target_ram[:, -1:],
                prev_ram=clip_prev_ram[:, -1:],
                focal_gamma=focal_gamma,
                change_boost=change_boost,
            ).item()
            ram_losses.append(rl)

            pred_ram_last = raw_model.logits_to_values(out.ram_logits[:, -1:])
            gt_last = clip_target_ram[:, -1:]
            prev_last = clip_prev_ram[:, -1:]
            correct = (pred_ram_last == gt_last)
            ram_acc_all_list.append(float(correct.float().mean().item()))
            changed = (gt_last != prev_last)
            if bool(changed.any()):
                ram_acc_chg_list.append(float(correct[changed].float().mean().item()))

            # Joint closed-loop KV-cached rollout eval
            rollout_count = min(int(eval_rollout_latents), max(int(latents.shape[2]) - context_latents, 0))
            if (
                raw_model.position_encoding == "temporal_rope"
                and eval_rollout_samples > 0
                and rollout_count > 0
                and rollout_seen < eval_rollout_samples
            ):
                take = min(B, eval_rollout_samples - rollout_seen)
                pred_v, pred_r = joint_rollout_cached(
                    raw_model,
                    seed_latents=latents[:take, :, :context_latents],
                    seed_prev_ram=prev_ram[:take, :context_latents],
                    last_seed_ram=target_ram[:take, context_latents - 1 : context_latents],
                    all_actions=actions[:take, : context_latents + rollout_count],
                    rollout_latents=rollout_count,
                    ode_steps=eval_rollout_ode_steps,
                    ode_sampler=eval_rollout_ode_sampler,
                    autocast_ctx=accelerator.autocast,
                    history_timestep=eval_history_timestep,
                )
                target_v = latents[:take, :, context_latents : context_latents + rollout_count]
                target_r = target_ram[:take, context_latents : context_latents + rollout_count]
                seed_r0 = target_ram[:take, context_latents - 1 : context_latents]

                per_t_mse = (pred_v.float() - target_v.float()).square().mean(dim=(0, 1, 3, 4)).cpu()
                if rollout_mse_sum is None:
                    rollout_mse_sum = torch.zeros(rollout_count, dtype=torch.float64)
                rollout_mse_sum[:rollout_count] += per_t_mse.to(torch.float64) * take

                r_correct = (pred_r == target_r)
                rollout_ram_correct += float(r_correct.sum().item())
                rollout_ram_total += float(r_correct.numel())
                r_changed = (target_r != seed_r0)
                rollout_ram_chg_correct += float((r_correct & r_changed).sum().item())
                rollout_ram_chg_total += float(r_changed.sum().item())
                rollout_seen += take

    raw_model.train()
    if not flow_losses:
        return {"flow_loss": 0.0, "ram_loss": 0.0, "joint_loss": 0.0}

    mean_flow = float(np.mean(flow_losses))
    mean_ram = float(np.mean(ram_losses))
    metrics: dict[str, float] = {
        "flow_loss": mean_flow,
        "x0_mse": float(np.mean(x0_mses)),
        "ram_loss": mean_ram,
        "joint_loss": mean_flow + float(ram_loss_weight) * mean_ram,
        "ram_tf_acc": float(np.mean(ram_acc_all_list)),
        "ram_tf_chg_acc": float(np.mean(ram_acc_chg_list)) if ram_acc_chg_list else 1.0,
    }
    if rollout_seen > 0 and rollout_mse_sum is not None:
        rm = rollout_mse_sum / float(rollout_seen)
        metrics["rollout_samples"] = int(rollout_seen)
        metrics["rollout_latents"] = int(rm.numel())
        metrics["rollout_mse"] = float(rm.mean().item())
        metrics["rollout_terminal_mse"] = float(rm[-1].item())
        metrics["rollout_ram_acc"] = rollout_ram_correct / max(rollout_ram_total, 1.0)
        if rollout_ram_chg_total > 0:
            metrics["rollout_ram_chg_acc"] = rollout_ram_chg_correct / rollout_ram_chg_total
    return metrics


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    train_clip_latents = args.context_latents + 1
    eval_clip_latents = max(train_clip_latents, args.context_latents + args.eval_rollout_latents)
    data_dir = _resolve_latent_dir(args)
    ram_dir = _resolve_ram_dir(args)

    ram_meta = json.loads((ram_dir / "ram_addresses.json").read_text())
    values_per_address: list[list[int]] = ram_meta["values_per_address"]
    kept_addresses: list[int] = [int(a) for a in ram_meta["kept_addresses"]]

    output_dir = make_output_dir(
        project_root=PROJECT_ROOT,
        output_dir=args.output_dir,
        resume_from=args.resume_from,
        run_name=args.run_name,
        default_prefix="video_ram_joint",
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
        base_dataset = dataset_cls(
            data_dir=data_dir,
            clip_latents=eval_clip_latents,
            include_actions=True,
            num_workers=args.num_workers,
            system_info=system_info,
            **dataset_kwargs,
        )
    if len(base_dataset) == 0:
        raise RuntimeError("No training samples found.")
    if use_posterior_history_noise and not posterior_logvars_available(base_dataset.data_files, posterior_logvar_key):
        raise RuntimeError(
            f"Posterior history noise is enabled, but latent files do not contain "
            f"'{posterior_logvar_key}'. Pass --disable-posterior-logvars."
        )

    temporal_stride = int(latent_meta.get("latent_temporal_stride", 1)) if latent_meta else 1

    with accelerator.main_process_first():
        joint_dataset = LatentWithRawRamDataset(
            base_dataset,
            ram_dir,
            temporal_stride=temporal_stride,
        )
    if accelerator.is_main_process:
        cache_mode = "in-RAM" if joint_dataset.ram_by_file is not None else "mmap"
        console.print(
            f"[joint] Paired {len(base_dataset.data_files)} episodes ({joint_dataset.n_addresses} RAM addrs, {cache_mode}) "
            f"| ram_loss_weight={args.ram_loss_weight}, frame_drop={args.ram_frame_drop_prob}, "
            f"corrupt={args.ram_corrupt_batch_prob}x{args.ram_corrupt_addr_prob}",
            markup=False,
        )

    train_dataset, eval_dataset = split_train_eval_dataset(
        joint_dataset,
        eval_samples=args.eval_samples,
        seed=args.seed,
    )
    train_loader = build_replacement_train_loader(
        train_dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    eval_loader = (
        build_eval_loader(
            eval_dataset,
            batch_size=args.eval_batch_size,
            num_workers=0,
            pin_memory=device.type == "cuda",
        )
        if eval_dataset is not None
        else None
    )

    latent_channels = int(base_dataset.latent_channels)
    action_frame_count = int(base_dataset.action_frame_count)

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
            latent_height=int(base_dataset.latent_height),
            latent_width=int(base_dataset.latent_width),
            device=device,
        )

    actions_info = _load_json(data_dir / "actions.json")
    num_actions = int(actions_info["num_actions"])
    action_values_meta = actions_info.get("reduced_to_original_value")
    action_values = (
        [int(v) for v in action_values_meta]
        if isinstance(action_values_meta, list) and len(action_values_meta) == num_actions
        else list(range(num_actions))
    )

    # Preview VAE & palette
    video_vae: torch.nn.Module | None = None
    palette: torch.Tensor | None = None
    if accelerator.is_main_process:
        if (data_dir / "palette.json").is_file():
            palette = load_palette_tensor(data_dir)
        vae_ckpt_path = _resolve_path(
            latent_meta.get("video_vae_checkpoint") if latent_meta else None,
            config_dir=data_dir,
        )
        vae_cfg_path = _resolve_path(
            latent_meta.get("video_vae_config_path") if latent_meta else None,
            config_dir=data_dir,
        )
        if (vae_cfg_path is None or not vae_cfg_path.is_file()) and vae_ckpt_path is not None and vae_ckpt_path.is_file():
            sibling = vae_ckpt_path.parent / "config.json"
            if sibling.is_file():
                vae_cfg_path = sibling
        if vae_ckpt_path is not None and vae_ckpt_path.is_file() and vae_cfg_path is not None and vae_cfg_path.is_file():
            try:
                video_vae, _ = load_video_vae(
                    checkpoint_path=vae_ckpt_path,
                    config_path=vae_cfg_path,
                    num_colors=int(palette.shape[0]) if palette is not None else None,
                    device=device,
                )
                console.print("[preview] Loaded video VAE for preview generation", markup=False)
            except Exception as exc:
                console.print(f"[preview] Failed to load VAE ({exc}); previews disabled", markup=False)

    model = VideoRamJointWorldModel(
        latent_channels=latent_channels,
        values_per_address=values_per_address,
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
        ram_embed_dim=args.ram_embed_dim,
        use_binary_bits=not args.disable_binary_bits,
        num_ram_tokens=args.num_ram_tokens,
        ram_state_dim=args.ram_state_dim,
        ram_head_dim=args.ram_head_dim,
        stay_gate_init_bias=args.stay_gate_init_bias,
        modality_specific_ffn=bool(args.modality_specific_ffn),
        ram_chunked=bool(args.ram_chunked),
    )
    if args.gradient_checkpointing:
        model.set_gradient_checkpointing(True)

    model_config = model.export_config()
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    if accelerator.is_main_process:
        mot_tag = "MoT" if args.modality_specific_ffn else "shared-FFN"
        ram_tag = f"chunked-RAM ({model.num_ram_tokens}x{model.ram_head_dim} rank={model.num_ram_tokens * model.ram_head_dim})" if model.ram_chunked else f"pinched-RAM (rank={model.ram_head_dim})"
        console.print(
            f"Unified Video+RAM Joint World Model [{mot_tag}, {ram_tag}] | {num_params:,} trainable params "
            f"({model.n_addresses} addrs, {model.total_classes:,} classes, {model.num_ram_tokens} RAM + "
            f"{base_dataset.latent_height * base_dataset.latent_width} video tokens/frame, "
            f"EMA={args.ema_decay}, posterior_noise={use_posterior_history_noise})"
        )

    optimizer = build_optimizer(
        model.parameters(),
        optimizer_name=args.optimizer,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    lr_scheduler = build_warmup_cosine_scheduler(
        optimizer,
        max_steps=args.max_steps,
        warmup_steps=args.warmup_steps,
    )

    start_step = 0
    best_eval = float("inf")
    metrics: list[dict[str, Any]] = []
    resumed_ema_state: dict[str, torch.Tensor] | None = None
    resumed_ema_updates = 0

    if args.resume_from:
        resume_path = Path(args.resume_from).resolve()
        if resume_path.is_dir():
            resume_path = resume_path / "latest.pt"
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        load_model_state_dict(model, ckpt.get("train_model", ckpt["model"]))
        if ckpt.get("ema_enabled"):
            resumed_ema_state = ckpt["model"]
            resumed_ema_updates = int(ckpt.get("ema_num_updates", 0))
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        if "scheduler" in ckpt:
            lr_scheduler.load_state_dict(ckpt["scheduler"])
        start_step = int(ckpt.get("step", -1)) + 1
        best_eval = float(ckpt.get("best_eval", float("inf")))
        metrics = list(ckpt.get("metrics", []))
        if accelerator.is_main_process:
            console.print(f"Resumed from {resume_path} at step {start_step} (best_eval={best_eval:.6f})")

    if args.compile:
        if accelerator.is_main_process:
            console.print("torch.compile()...")
        model = torch.compile(model)  # type: ignore[assignment]

    model, optimizer, train_loader = accelerator.prepare(model, optimizer, train_loader)

    ema: ModelEMA | None = None
    if args.ema_decay > 0.0 and accelerator.is_main_process:
        ema = ModelEMA(
            unwrap_model(model),
            decay=args.ema_decay,
            start_step=args.ema_start_step,
        )
        if resumed_ema_state is not None:
            ema.load_from_state_dict(resumed_ema_state, num_updates=resumed_ema_updates)
            resumed_ema_state = None

    t_sampler = (
        LogitNormalTimestepSampler() if args.timestep_sampler == "logit_normal" else UniformTimestepSampler()
    )

    config = build_trainer_config(
        model_name="video_ram_joint",
        args=args,
        device=device,
        mixed_precision=args.mixed_precision,
        num_processes=accelerator.num_processes,
        data={
            "latent_channels": latent_channels,
            "latent_height": int(base_dataset.latent_height),
            "latent_width": int(base_dataset.latent_width),
            "num_actions": num_actions,
            "action_frame_count": action_frame_count,
            "clip_latents": train_clip_latents,
            "context_latents": int(args.context_latents),
            "eval_rollout_latents": int(args.eval_rollout_latents),
            "latent_stats_path": str(latent_stats_path) if latent_stats_path is not None else None,
            "latent_stats_version": int(latent_normalization.version) if latent_normalization is not None else None,
            "latent_normalization_scheme": latent_normalization.scheme if latent_normalization is not None else None,
            "ram_data_dir": serialize_project_path(ram_dir, project_root=PROJECT_ROOT),
            "num_addresses": int(len(values_per_address)),
            "total_classes": int(unwrap_model(model).total_classes),
            "num_ram_tokens": int(args.num_ram_tokens),
            "ram_state_dim": int(args.ram_state_dim),
        },
        model={
            "num_parameters": int(num_params),
            "config": model_config,
        },
    )
    if accelerator.is_main_process:
        save_json(output_dir / "config.json", config, indent=2)

    preview_length = args.context_latents + args.preview_rollout_latents
    preview_eligible = (
        [
            (file_idx, latent_count)
            for file_idx, latent_count in enumerate(base_dataset.latent_counts)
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
            latents_full, actions_full, prev_ram_full, target_ram_full = prepare_joint_batch(
                batch, device=device, latent_normalization=latent_normalization
            )
            x0 = latents_full[:, :, :train_clip_latents]
            actions = actions_full[:, :train_clip_latents]
            clean_prev_ram = prev_ram_full[:, :train_clip_latents]
            target_ram = target_ram_full[:, :train_clip_latents]
            B = int(x0.shape[0])

            # Diffusion Forcing noise sampling on video frames
            x_t, v_target, timesteps, eps, loss_mask = sample_diffusion_forcing_batch(
                x0,
                t_sampler,
                clean_history_prob=args.clean_history_prob,
                clean_history_tail=1,
                df_clean_frame_prob=args.df_clean_frame_prob,
                df_max_clean_prefix=args.df_max_clean_prefix,
            )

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
                clean_mask = (~loss_mask).view(B, 1, train_clip_latents, 1, 1)
                x_t = torch.where(clean_mask, perturbed_clean, x_t)

            # History-noise stabilization (DFoT/Oasis): lightly perturb clean history frames
            # and condition on small t_h so the model learns to pull drifted rollout frames
            # back onto the latent manifold instead of amplifying norm drift.
            if args.clean_history_noise_prob > 0.0 and args.clean_history_noise_max_t > 0.0:
                clean_frames = ~loss_mask
                apply_hn = clean_frames & (
                    torch.rand((B, train_clip_latents), device=device) < float(args.clean_history_noise_prob)
                )
                if bool(apply_hn.any()):
                    t_hist = torch.rand((B, train_clip_latents), device=device, dtype=x0.dtype) * float(
                        args.clean_history_noise_max_t
                    )
                    t_hist_b = t_hist.view(B, 1, train_clip_latents, 1, 1)
                    noisy_hist = (1.0 - t_hist_b) * x_t + t_hist_b * torch.randn_like(x_t)
                    x_t = torch.where(apply_hn.view(B, 1, train_clip_latents, 1, 1), noisy_hist, x_t)
                    timesteps = torch.where(apply_hn, t_hist, timesteps)

            # Cross-modal anti-desync regularization on prev_ram (annealed late in training)
            corrupt_scale = _ram_corrupt_anneal_scale(
                step,
                max_steps=args.max_steps,
                start_frac=args.ram_corrupt_anneal_start_frac,
                min_scale=args.ram_corrupt_min_scale,
            )
            eff_corrupt_batch = float(args.ram_corrupt_batch_prob) * corrupt_scale
            eff_corrupt_addr = float(args.ram_corrupt_addr_prob)
            eff_frame_drop = float(args.ram_frame_drop_prob) * corrupt_scale
            eff_seq_drop = float(args.ram_seq_drop_prob) * corrupt_scale

            raw_for_corrupt = unwrap_model(model)
            assert isinstance(raw_for_corrupt, VideoRamJointWorldModel)
            prev_ram_in = clean_prev_ram
            if eff_corrupt_batch > 0.0 and eff_corrupt_addr > 0.0:
                corrupt_seq = torch.rand((B, 1, 1), device=device) < eff_corrupt_batch
                if bool(corrupt_seq.any()):
                    corrupted = raw_for_corrupt.corrupt_ram_bytes(
                        clean_prev_ram, corrupt_prob=eff_corrupt_addr
                    )
                    prev_ram_in = torch.where(corrupt_seq, corrupted, clean_prev_ram)

            ram_input_mask: torch.Tensor | None = None
            if eff_frame_drop > 0.0 or eff_seq_drop > 0.0:
                keep_frame = torch.rand((B, train_clip_latents), device=device) >= eff_frame_drop
                if eff_seq_drop > 0.0:
                    keep_seq = torch.rand((B, 1), device=device) >= eff_seq_drop
                    keep_frame = keep_frame & keep_seq
                ram_input_mask = keep_frame.float()

            action_mask: torch.Tensor | None = None
            if args.action_drop_prob > 0.0:
                keep_a = (torch.rand((B, 1), device=device) >= float(args.action_drop_prob)).float()
                action_mask = keep_a.expand(B, train_clip_latents)

            with accelerator.autocast():
                out = model(
                    x_t,
                    prev_ram_in,
                    actions,
                    timesteps,
                    action_mask=action_mask,
                    ram_input_mask=ram_input_mask,
                )
                video_loss = compute_masked_flow_loss(
                    out.velocity,
                    v_target,
                    loss_mask,
                    loss_type=args.flow_loss,
                    huber_delta=args.huber_delta,
                )
                ram_loss = raw_for_corrupt.ram_categorical_loss(
                    out.ram_logits,
                    target_ram,
                    prev_ram=prev_ram_in,
                    alt_prev_ram=clean_prev_ram,
                    focal_gamma=args.focal_gamma,
                    change_boost=args.change_boost,
                )
                loss = video_loss + float(args.ram_loss_weight) * ram_loss

            if not torch.isfinite(loss):
                optimizer.zero_grad(set_to_none=True)
                advance_progress(progress, task, status=f"loss=nonfinite(skip) lr={lr_scheduler.get_last_lr()[0]:.2e}")
                continue

            accelerator.backward(loss)
            grad_norm = accelerator.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip).item()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            lr_scheduler.step()
            if ema is not None:
                ema.update(unwrap_model(model), step=step)

            loss_val = float(loss.item())
            vid_val = float(video_loss.item())
            ram_val = float(ram_loss.item())
            samples_per_second, steps_per_second = throughput_tracker.update(
                samples=B * accelerator.num_processes,
            )
            advance_progress(
                progress,
                task,
                status=f"tot={loss_val:.4f} vid={vid_val:.4f} ram={ram_val:.4f} lr={lr_scheduler.get_last_lr()[0]:.2e} sps={samples_per_second:.1f}",
            )

            log_due = should_log_step(
                step, start_step=start_step, log_interval=args.log_interval, max_steps=args.max_steps
            )
            if accelerator.is_main_process and log_due:
                with torch.no_grad():
                    x0_pred = (eps - out.velocity.detach()).float()
                    per_frame_x0 = (x0_pred - x0.float()).pow(2).mean(dim=(1, 3, 4))
                    m_f = loss_mask.float()
                    x0_mse = float(((per_frame_x0 * m_f).sum() / m_f.sum().clamp_min(1.0)).item())
                entry = {
                    "type": "train",
                    "step": step,
                    "elapsed_s": round(time.time() - start_time, 1),
                    "loss": loss_val,
                    "video_loss": vid_val,
                    "ram_loss": ram_val,
                    "x0_mse": x0_mse,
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

            if eval_due and eval_loader is not None and accelerator.is_main_process:
                eval_raw = unwrap_model(model)
                ema_ctx = ema.apply_to(eval_raw) if ema is not None else _null_cm()
                with ema_ctx:
                    eval_metrics = evaluate(
                        eval_raw,
                        loader=eval_loader,
                        device=device,
                        context_latents=args.context_latents,
                        eval_rollout_latents=args.eval_rollout_latents,
                        eval_rollout_samples=args.eval_rollout_samples,
                        eval_rollout_ode_steps=args.eval_rollout_ode_steps,
                        eval_rollout_ode_sampler=args.eval_rollout_ode_sampler,
                        eval_history_timestep=args.eval_history_timestep,
                        accelerator=accelerator,
                        loss_type=args.flow_loss,
                        huber_delta=args.huber_delta,
                        focal_gamma=args.focal_gamma,
                        change_boost=args.change_boost,
                        ram_loss_weight=args.ram_loss_weight,
                        latent_normalization=latent_normalization,
                        t_sampler=t_sampler,
                    )
                entry = {
                    **eval_metrics,
                    "type": "eval",
                    "step": step,
                    "elapsed_s": round(time.time() - start_time, 1),
                    "lr": float(lr_scheduler.get_last_lr()[0]),
                }
                metrics.append(entry)
                with train_log_path.open("a") as fh:
                    fh.write(json.dumps(entry) + "\n")

                is_best = eval_metrics["joint_loss"] < best_eval
                if is_best:
                    best_eval = eval_metrics["joint_loss"]
                    save_training_state(
                        output_dir / "best.pt",
                        model=model,
                        optimizer=optimizer,
                        scheduler=lr_scheduler,
                        model_config=model_config,
                        values_per_address=values_per_address,
                        kept_addresses=kept_addresses,
                        step=step,
                        best_eval=best_eval,
                        metrics=metrics,
                        accelerator=accelerator,
                        ema=ema,
                        include_train_model=False,
                    )
                roll_str = ""
                if "rollout_mse" in eval_metrics:
                    roll_str = (
                        f" roll_vid={eval_metrics['rollout_mse']:.4f}"
                        f" term={eval_metrics['rollout_terminal_mse']:.4f}"
                        f" roll_ram={eval_metrics['rollout_ram_acc']*100:.2f}%"
                    )
                    if "rollout_ram_chg_acc" in eval_metrics:
                        roll_str += f" chg={eval_metrics['rollout_ram_chg_acc']*100:.1f}%"
                log_console.print(
                    f"eval step={step:06d} joint={eval_metrics['joint_loss']:.5f} "
                    f"vid={eval_metrics['flow_loss']:.5f} ram={eval_metrics['ram_loss']:.5f} "
                    f"tf_ram={eval_metrics['ram_tf_acc']*100:.2f}% "
                    f"tf_chg={eval_metrics['ram_tf_chg_acc']*100:.1f}%{roll_str} "
                    f"| best={best_eval:.5f}"
                    + (" | saved best" if is_best else ""),
                    markup=False,
                )

            if should_checkpoint and accelerator.is_main_process:
                save_training_state(
                    output_dir / "latest.pt",
                    model=model,
                    optimizer=optimizer,
                    scheduler=lr_scheduler,
                    model_config=model_config,
                    values_per_address=values_per_address,
                    kept_addresses=kept_addresses,
                    step=step,
                    best_eval=best_eval,
                    metrics=metrics,
                    accelerator=accelerator,
                    ema=ema,
                    include_train_model=True,
                )
                save_metrics_json(output_dir / "metrics.json", metrics)

            if preview_due and accelerator.is_main_process and preview_eligible:
                preview_model = unwrap_model(model)
                assert isinstance(preview_model, VideoRamJointWorldModel)
                was_training = preview_model.training
                preview_model.eval()
                preview_ema_ctx = ema.apply_to(preview_model) if ema is not None else _null_cm()
                try:
                    with preview_ema_ctx, torch.no_grad():
                        t0_p = time.perf_counter()
                        ep_idx, ep_count = random.choice(preview_eligible)
                        clip_start = random.randint(1, ep_count - preview_length)
                        pclip = joint_dataset.get_clip(ep_idx, clip_start, preview_length)
                        pbatch = {
                            "latents": pclip["latents"].unsqueeze(0),
                            "actions": pclip["actions"].unsqueeze(0),
                            "ram_plus1": pclip["ram_plus1"].unsqueeze(0),
                        }
                        ref_lat, ref_act, ref_prev_ram, ref_tgt_ram = prepare_joint_batch(
                            pbatch, device=device, latent_normalization=latent_normalization
                        )
                        seed_lat = ref_lat[:, :, : args.context_latents]
                        pred_future, pred_ram = joint_rollout_cached(
                            preview_model,
                            seed_latents=seed_lat,
                            seed_prev_ram=ref_prev_ram[:, : args.context_latents],
                            last_seed_ram=ref_tgt_ram[:, args.context_latents - 1 : args.context_latents],
                            all_actions=ref_act,
                            rollout_latents=args.preview_rollout_latents,
                            ode_steps=args.preview_ode_steps,
                            ode_sampler=args.preview_ode_sampler,
                            autocast_ctx=accelerator.autocast,
                            history_timestep=args.eval_history_timestep,
                        )
                        t_roll = time.perf_counter() - t0_p
                        roll_lat = torch.cat((seed_lat, pred_future), dim=2)
                        gt_lat = ref_lat[:, :, :preview_length]

                        def _denorm(z: torch.Tensor) -> torch.Tensor:
                            return latent_normalization.denormalize(z) if latent_normalization is not None else z

                        t_d0 = time.perf_counter()
                        assert video_vae is not None and palette is not None
                        gt_frames = latents_to_frame_indices(video_vae, _denorm(gt_lat), accelerator=accelerator)
                        pred_frames = latents_to_frame_indices(video_vae, _denorm(roll_lat), accelerator=accelerator)
                        t_dec = time.perf_counter() - t_d0
                        out_path = preview_path(output_dir, split="rollout", step=step)
                        save_rollout_preview(
                            out_path,
                            frames_gt=gt_frames[0, args.context_latents :],
                            frames_pred=pred_frames[0, args.context_latents :],
                            palette=palette,
                        )
                        ram_acc = float((pred_ram == ref_tgt_ram[:, args.context_latents :]).float().mean().item()) * 100.0
                        log_console.print(
                            f"[rollout] {time.perf_counter() - t0_p:.1f}s (ctx={args.context_latents} "
                            f"pred={args.preview_rollout_latents} roll={t_roll:.1f}s dec={t_dec:.1f}s "
                            f"ram_acc={ram_acc:.1f}%) -> {out_path}",
                            markup=False,
                        )
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    log_console.print("[rollout] Skipped due to CUDA OOM", markup=False)
                finally:
                    preview_model.train(was_training)

            if eval_due or should_checkpoint or preview_due:
                accelerator.wait_for_everyone()

    if accelerator.is_main_process:
        save_metrics_json(output_dir / "metrics.json", metrics)
        console.print(f"Training complete. Best eval joint_loss={best_eval:.6f}")

    gc.collect()


if __name__ == "__main__":
    main()
