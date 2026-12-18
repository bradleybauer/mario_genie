#!/usr/bin/env python3
"""Interactive diagnostic viewer for Video VAE reconstructions.

Loads a checkpoint, samples a random clip from the dataset, runs a forward
pass, and displays target/reconstruction views, the latent grid, and optional
intermediate activation panels. Extra diagnostics like reconstruction error,
correct-probability, and loss-weight maps can be enabled on demand.

Controls:
  Frame slider   – scrub through time
  Play / Pause   – animate playback
  Left / Right   – step one frame
  Any other key  – resample a new random clip

Usage:
    python scripts/eval/inspect_video_vae.py checkpoints/video_vae_20260410_134808
    python scripts/eval/inspect_video_vae.py checkpoints/video_vae_20260410_134808 --seed 42
    python scripts/eval/inspect_video_vae.py checkpoints/video_vae_20260410_134808 --best
    python scripts/eval/inspect_video_vae.py checkpoints/video_vae_20260410_134808 --predicted-frames 64
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from contextlib import nullcontext
from pathlib import Path

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Button, Slider
import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.plot_style import apply_plot_style, enable_slider_scroll, style_image_axes, style_widget, BG_COLOR
apply_plot_style()

from src.data.dataset_index import load_index
from src.data.normalized_dataset import load_palette_tensor
from src.data.video_frames import resize_palette_frames
from src.models.latent_utils import LatentNormalization, load_json, load_latent_normalization
from src.models.video_vae import VideoVAE, resolve_latent_grid_size
from src.models.video_vit_vae import VideoViTVAE
from src.training.losses import (
    focal_cross_entropy,
    softened_inverse_frequency_weights,
    spatial_weight_map,
    temporal_change_weight,
)
from src.training.palette_video_vae_training import frames_to_one_hot
from src.training.training_utils import load_model_state_dict


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

DEFAULT_ACTIVATION_STAGES = (
    "encoder_block1",
    "encoder_block3",
    "encoder_block5",
)
DEFAULT_VIT_ACTIVATION_STAGES = (
    "patch_embed",
    "patch_merge",
    "encoder_out",
)

def _resolve_device(choice: str) -> torch.device:
    if choice == "cpu":
        return torch.device("cpu")
    if choice == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("--device cuda but CUDA is not available")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _load_config(checkpoint_dir: Path) -> dict:
    cfg_path = checkpoint_dir / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing config.json in {checkpoint_dir}")
    with cfg_path.open() as f:
        return json.load(f)


def _load_latent_normalization(latents_dir: Path, device: torch.device = torch.device("cpu")) -> LatentNormalization | None:
    stats_path = latents_dir / "latent_stats.json"
    if not stats_path.is_file():
        return None
    try:
        stats = load_json(stats_path)
        mean_v = stats.get("component_mean")
        if mean_v is None:
            print(f"  latent normalization: skipping {stats_path} (missing component_mean)")
            return None
        shape = np.asarray(mean_v, dtype=np.float32).shape
        if len(shape) != 3:
            print(f"  latent normalization: skipping {stats_path} (invalid mean shape {shape})")
            return None
        return load_latent_normalization(
            stats_path=stats_path,
            latent_channels=shape[0],
            latent_height=shape[1],
            latent_width=shape[2],
            device=device,
        )
    except Exception as exc:
        print(f"  latent normalization: failed to load {stats_path}: {exc}")
        return None


def _load_class_weights(data_dir: str, *, num_classes: int, soften: float) -> torch.Tensor | None:
    dist_path = Path(data_dir) / "palette_distribution.json"
    if not dist_path.is_file():
        return None
    with dist_path.open() as f:
        dist = json.load(f)
    counts = torch.tensor(dist.get("counts") or dist["probabilities"], dtype=torch.float32)
    if counts.numel() != num_classes:
        return None
    return softened_inverse_frequency_weights(counts, soften=soften)


def _config_value(model_cfg: dict, training_cfg: dict, name: str, default: object) -> object:
    return model_cfg.get(name, training_cfg.get(name, default))


def _build_model(config: dict, device: torch.device) -> torch.nn.Module:
    model_name = str(config.get("model_name", "video_vae"))
    tcfg = dict(config["training"])
    dcfg = dict(config["data"])
    mcfg = dict(config.get("model", {}))
    common_kwargs = {
        "num_colors": int(dcfg["num_colors"]),
        "base_channels": int(_config_value(mcfg, tcfg, "base_channels", config.get("base_channels", 64))),
        "latent_channels": int(_config_value(mcfg, tcfg, "latent_channels", config.get("latent_channels", 64))),
        "temporal_downsample": int(_config_value(mcfg, tcfg, "temporal_downsample", config.get("temporal_downsample", 0))),
        "latent_grid_size": resolve_latent_grid_size(mcfg, config),
        "dropout": float(_config_value(mcfg, tcfg, "dropout", config.get("dropout", 0.0))),
    }
    if model_name == "video_vit_vae":
        clip_frames = int(_config_value(mcfg, tcfg, "clip_frames", config.get("clip_frames", 512)))
        default_temporal_positions = (clip_frames + 1) // 2 if common_kwargs["temporal_downsample"] == 1 else clip_frames
        model = VideoViTVAE(
            **common_kwargs,
            hidden_dim=_config_value(mcfg, tcfg, "vit_hidden_dim", None),
            depth=int(_config_value(mcfg, tcfg, "vit_depth", 6)),
            num_heads=int(_config_value(mcfg, tcfg, "vit_heads", 8)),
            mlp_ratio=float(_config_value(mcfg, tcfg, "vit_mlp_ratio", 4.0)),
            encoder_attention_window=int(_config_value(mcfg, tcfg, "vit_encoder_attention_window", 16)),
            decoder_attention_window=_config_value(mcfg, tcfg, "vit_decoder_attention_window", None),
            temporal_position_encoding=str(_config_value(mcfg, tcfg, "vit_temporal_position_encoding", "rope")),
            max_temporal_positions=int(_config_value(mcfg, tcfg, "vit_max_temporal_positions", default_temporal_positions)),
            attention_backend=str(_config_value(mcfg, tcfg, "vit_attention_backend", "sdpa")),
            latent_bound=str(_config_value(mcfg, tcfg, "latent_bound", "none")),
            latent_bound_scale=float(_config_value(mcfg, tcfg, "latent_bound_scale", 4.0)),
            latent_min_logvar=float(_config_value(mcfg, tcfg, "latent_min_logvar", -30.0)),
            latent_max_logvar=float(_config_value(mcfg, tcfg, "latent_max_logvar", 10.0)),
        )
    elif model_name in {"video_vae", ""}:
        model = VideoVAE(**common_kwargs)
    else:
        raise ValueError(f"Unsupported model_name in config: {model_name!r}")
    return model.to(device)


def _load_checkpoint(model: torch.nn.Module, ckpt_path: Path, device: torch.device) -> dict:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    load_model_state_dict(model, ckpt["model"])
    model.eval()
    return ckpt


def _slice_temporal_window(tensor: torch.Tensor, keep_start: int, keep_end: int, input_frames: int) -> torch.Tensor:
    """Slice a temporally aligned window from a (B, C, T, H, W) tensor."""
    t_out = int(tensor.shape[2])
    out_start = int(round(keep_start * t_out / max(input_frames, 1)))
    out_end = int(round(keep_end * t_out / max(input_frames, 1)))
    if keep_end > keep_start:
        out_end = max(out_end, out_start + 1)
    out_start = max(0, min(out_start, t_out))
    out_end = max(out_start, min(out_end, t_out))
    return tensor[:, :, out_start:out_end]


def _format_activation_stage_name(stage_name: str) -> str:
    parts = stage_name.split("_", maxsplit=1)
    if len(parts) != 2:
        return stage_name
    prefix = {"encoder": "Enc", "decoder": "Dec"}.get(parts[0], parts[0].title())
    suffix_key = parts[1]
    if suffix_key == "in":
        suffix = "Input"
    elif suffix_key == "out":
        suffix = "Output"
    elif suffix_key == "mid":
        suffix = "Mid"
    elif suffix_key.startswith("block"):
        suffix = f"Block {suffix_key[len('block'):]}"
    elif suffix_key.startswith("down"):
        suffix = f"Down {suffix_key[len('down'):]}"
    elif suffix_key.startswith("up"):
        suffix = f"Up {suffix_key[len('up'):]}"
    else:
        suffix = suffix_key.replace("_", " ").title()
    return f"{prefix} {suffix}".strip()


def _map_time_index(frame_idx: int, source_frames: int, target_frames: int) -> int:
    if target_frames <= 1 or source_frames <= 1:
        return 0
    if target_frames == source_frames:
        return min(frame_idx, target_frames - 1)
    return min(int(frame_idx * target_frames / source_frames), target_frames - 1)


def _group_activation_channels(activation: np.ndarray, target_channels: int) -> np.ndarray:
    """Average channel groups into a smaller latent-style code."""
    channels = int(activation.shape[0])
    if target_channels <= 0 or channels <= target_channels:
        return activation
    groups = np.array_split(np.arange(channels), target_channels)
    grouped = [activation[idx_group].mean(axis=0) for idx_group in groups if len(idx_group) > 0]
    return np.stack(grouped, axis=0)


def _default_activation_stages(model: torch.nn.Module) -> tuple[str, ...]:
    if isinstance(model, VideoViTVAE):
        candidates = DEFAULT_VIT_ACTIVATION_STAGES
    else:
        candidates = DEFAULT_ACTIVATION_STAGES
    return tuple(name for name in candidates if name in model._modules)


def _forward_video_vae_chunked(
    model: torch.nn.Module,
    frames: torch.Tensor,
    config: dict,
    device: torch.device,
    *,
    chunk_frames: int,
    chunk_overlap: int,
    activation_stages: tuple[str, ...],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Run chunked temporal inference and stitch outputs on CPU.

    Returns:
        logits_cpu: (1, C, T, H, W)
        mean_cpu: (1, Z, T_lat, H_lat, W_lat)
        logvar_cpu: (1, Z, T_lat, H_lat, W_lat)
        activations_cpu: stage_name -> (1, C, T_stage, H_stage, W_stage)
    """
    tcfg = config["training"]
    dcfg = config["data"]
    onehot_dtype_name = tcfg.get("onehot_dtype", "float32")
    onehot_dtype = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }.get(onehot_dtype_name, torch.float32)
    mixed_precision = tcfg.get("mixed_precision", "no")
    autocast_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(mixed_precision)

    total_frames = int(frames.shape[1])
    chunk_frames = min(max(int(chunk_frames), 1), total_frames)
    chunk_overlap = max(int(chunk_overlap), 0)
    if chunk_frames <= 2 * chunk_overlap:
        # Ensure each chunk contributes at least one new frame.
        chunk_overlap = max(0, (chunk_frames - 1) // 2)
    core_step = max(1, chunk_frames - 2 * chunk_overlap)

    logits_parts: list[torch.Tensor] = []
    mean_parts: list[torch.Tensor] = []
    logvar_parts: list[torch.Tensor] = []
    activation_parts: dict[str, list[torch.Tensor]] = {name: [] for name in activation_stages}

    current_activations: dict[str, torch.Tensor] = {}
    hook_handles = []

    for stage_name in activation_stages:
        module = getattr(model, stage_name)

        def _hook(_module, _inputs, output, *, name: str = stage_name):
            current_activations[name] = output.detach()

        hook_handles.append(module.register_forward_hook(_hook))

    try:
        core_start = 0
        while core_start < total_frames:
            core_end = min(core_start + core_step, total_frames)
            in_start = max(0, core_start - chunk_overlap)
            in_end = min(total_frames, core_end + chunk_overlap)

            frames_chunk = frames[:, in_start:in_end]
            model_input = frames_to_one_hot(frames_chunk.long(), dcfg["num_colors"], dtype=onehot_dtype)

            current_activations.clear()
            amp_ctx = torch.autocast(device_type=device.type, dtype=autocast_dtype) if autocast_dtype and device.type == "cuda" else nullcontext()
            with amp_ctx:
                outputs = model(model_input, sample_posterior=False)

            logits_chunk = outputs.logits.float().cpu()
            mean_chunk = outputs.posterior_mean.float().cpu()
            logvar_chunk = outputs.posterior_logvar.float().cpu()

            keep_start = core_start - in_start
            keep_end = keep_start + (core_end - core_start)
            t_in = int(in_end - in_start)

            logits_parts.append(_slice_temporal_window(logits_chunk, keep_start, keep_end, t_in))
            mean_parts.append(_slice_temporal_window(mean_chunk, keep_start, keep_end, t_in))
            logvar_parts.append(_slice_temporal_window(logvar_chunk, keep_start, keep_end, t_in))

            for stage_name in activation_stages:
                activation_chunk = current_activations.get(stage_name)
                if activation_chunk is None:
                    raise RuntimeError(f"Missing activation capture for stage '{stage_name}'")
                activation_cpu = activation_chunk.float().cpu()
                activation_parts[stage_name].append(
                    _slice_temporal_window(activation_cpu, keep_start, keep_end, t_in)
                )

            core_start = core_end
    finally:
        for handle in hook_handles:
            handle.remove()

    activations_cpu = {
        stage_name: torch.cat(parts, dim=2)
        for stage_name, parts in activation_parts.items()
    }
    return (
        torch.cat(logits_parts, dim=2),
        torch.cat(mean_parts, dim=2),
        torch.cat(logvar_parts, dim=2),
        activations_cpu,
    )


# ---------------------------------------------------------------------------
# Visualization helpers
# ---------------------------------------------------------------------------

def _latent_channel_grid(latent: np.ndarray, sep: int = 1) -> np.ndarray:
    """Arrange (C, H, W) latent channels into a rectangular grid image.

    *sep* pixels of NaN are inserted between channels so that the colormap
    renders them as a visible separator line.
    """
    C, H, W = latent.shape
    cols = 8
    rows = (C + cols - 1) // cols
    pad = rows * cols - C
    if pad > 0:
        latent = np.concatenate([latent, np.full((pad, H, W), np.nan, dtype=latent.dtype)], axis=0)
    latent = latent.reshape(rows, cols, H, W)

    cell_h = H + sep
    cell_w = W + sep
    grid = np.full((rows * cell_h - sep, cols * cell_w - sep), np.nan, dtype=latent.dtype)
    for r in range(rows):
        for c in range(cols):
            y = r * cell_h
            x = c * cell_w
            grid[y:y + H, x:x + W] = latent[r, c]
    return grid


def _entropy(logits_t: torch.Tensor) -> np.ndarray:
    """Per-pixel entropy from logits (C, H, W) → (H, W) numpy."""
    probs = F.softmax(logits_t.float(), dim=0)
    log_probs = torch.log2(probs.clamp_min(1e-12))
    return -(probs * log_probs).sum(dim=0).cpu().numpy()


def _correct_prob(logits_t: torch.Tensor, target_t: torch.Tensor) -> np.ndarray:
    """P(correct class) per pixel from logits (C, H, W) and target (H, W)."""
    probs = F.softmax(logits_t.float(), dim=0)  # (C, H, W)
    gathered = probs.gather(0, target_t.unsqueeze(0).long()).squeeze(0)  # (H, W)
    return gathered.cpu().numpy()


def _build_effective_loss_weight_map(
    frames: torch.Tensor,
    class_weight: torch.Tensor | None,
    *,
    class_weight_radius: float,
    class_weight_hardness: float,
    class_weight_temporal_ema: float,
    temporal_change_boost: float,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Return (effective_display_weight, pixel_weight) matching training semantics.

    ``effective_display_weight`` is the full multiplicative factor applied per pixel
    on the full clip, suitable for visualization. ``pixel_weight`` is
    the tensor passed to ``focal_cross_entropy`` alongside the optional per-class
    vector, matching the training call structure.
    """
    recon_targets = frames
    effective_weight: torch.Tensor | None = None
    pixel_weight: torch.Tensor | None = None

    if class_weight is not None and class_weight_radius >= 0.5:
        spatial_pw = spatial_weight_map(
            frames,
            class_weight,
            radius=class_weight_radius,
            hardness=class_weight_hardness,
            temporal_ema=class_weight_temporal_ema,
        )
        effective_weight = spatial_pw
        pixel_weight = effective_weight
    elif class_weight is not None:
        effective_weight = class_weight.to(frames.device, dtype=torch.float32)[recon_targets.long()]

    if temporal_change_boost > 0:
        change_pw = temporal_change_weight(
            frames,
            boost=temporal_change_boost,
        )
        pixel_weight = change_pw if pixel_weight is None else pixel_weight * change_pw
        effective_weight = change_pw if effective_weight is None else effective_weight * change_pw

    return effective_weight, pixel_weight


# ---------------------------------------------------------------------------
# Lightweight random clip sampler (mmap, no full dataset load)
# ---------------------------------------------------------------------------

class _ClipSampler:
    """Indexes .npz files on disk; loads individual clips via mmap on demand."""

    def __init__(self, data_dir: str | Path, clip_frames: int, frame_size: int) -> None:
        self.data_dir = Path(data_dir)
        self.clip_frames = clip_frames
        self.frame_size = frame_size
        self.npz_files = sorted(self.data_dir.glob("*.npz"))
        if not self.npz_files:
            raise FileNotFoundError(f"No .npz files found in {self.data_dir}")
        # Build a lightweight index: frame count per file.
        # Fast path: use pre-built JSON index if available.
        cached = load_index(self.data_dir)
        if cached is not None:
            idx_names = {e["filename"] for e in cached.get("files", [])}
            disk_names = {p.name for p in self.npz_files}
            if idx_names == disk_names:
                length_map = {e["filename"]: e["frame_count"] for e in cached["files"]}
                self._file_lengths = [length_map[p.name] for p in self.npz_files]
            else:
                cached = None  # stale – fall through to slow path
        if cached is None:
            self._file_lengths = []
            for path in self.npz_files:
                npz = np.load(path, mmap_mode="r")
                n = npz["frames"].shape[0]
                self._file_lengths.append(n)
                del npz
        self._valid_files = [
            i for i, n in enumerate(self._file_lengths) if n >= clip_frames
        ]
        if not self._valid_files:
            raise RuntimeError(
                f"No files have >= {clip_frames} frames in {self.data_dir}"
            )

    def sample(self, rng: np.random.Generator) -> tuple[torch.Tensor, str]:
        """Return (frames_tensor, info_string).  frames is (T, H, W) uint8."""
        fidx = self._valid_files[int(rng.integers(0, len(self._valid_files)))]
        path = self.npz_files[fidx]
        npz = np.load(path, mmap_mode="r")
        n = self._file_lengths[fidx]
        start = int(rng.integers(0, n - self.clip_frames + 1))
        frames = np.array(npz["frames"][start:start + self.clip_frames], dtype=np.uint8)
        del npz
        frames = resize_palette_frames(
            frames,
            target_height=self.frame_size,
            target_width=self.frame_size,
        )
        info = f"{path.stem} [{start}:{start + self.clip_frames}]"
        return torch.from_numpy(frames), info


# ---------------------------------------------------------------------------
# Core inspection
# ---------------------------------------------------------------------------

@torch.no_grad()
def _run_inspection(
    model: torch.nn.Module,
    sampler: _ClipSampler,
    palette_u8: np.ndarray,
    class_weight: torch.Tensor | None,
    latent_norm: LatentNormalization | None,
    config: dict,
    device: torch.device,
    rng: np.random.Generator,
    *,
    chunk_frames: int,
    chunk_overlap: int,
    activation_stages: tuple[str, ...],
) -> dict:
    """Sample a random clip, run the model, and compute all diagnostic arrays."""
    tcfg = config["training"]
    focal_gamma = tcfg.get("focal_gamma", 0.0)
    cw_radius = tcfg.get("class_weight_radius", 0.0)
    cw_hardness = tcfg.get("class_weight_hardness", 5.0)
    cw_temporal_ema = tcfg.get("class_weight_temporal_ema", 0.0)
    temporal_change_boost = tcfg.get("temporal_change_boost", 0.0)

    clip_frames, clip_info = sampler.sample(rng)
    frames = clip_frames.unsqueeze(0).to(device)  # (1, T, H, W) uint8

    logits_cpu, posterior_mean_cpu, posterior_logvar_cpu, activation_tensors_cpu = _forward_video_vae_chunked(
        model,
        frames,
        config,
        device,
        chunk_frames=chunk_frames,
        chunk_overlap=chunk_overlap,
        activation_stages=activation_stages,
    )
    recon_indices = logits_cpu.argmax(dim=1)  # (1, T, H, W)
    recon_logits = logits_cpu
    recon_targets = frames.long()

    T = frames.shape[1]
    frames_cpu = frames[0].cpu()  # (T, H, W)
    logits_cpu = logits_cpu[0].float()  # (C, T, H, W)
    recon_cpu = recon_indices[0].cpu()  # (T, H, W)
    latent_mean = posterior_mean_cpu[0].float()  # (Z, T_lat, H_lat, W_lat)
    latent_logvar = posterior_logvar_cpu[0].float()
    latent_standardized = False

    if latent_norm is not None:
        # latent_norm.mean is (1, Z, 1, H, W); squeeze to (Z, 1, H, W) for broadcasting
        norm_mean = latent_norm.mean[0]   # (Z, 1, H, W)
        norm_std = latent_norm.std[0]     # (Z, 1, H, W)
        latent_shape = (latent_mean.shape[0], latent_mean.shape[2], latent_mean.shape[3])
        stats_shape = (norm_mean.shape[0], norm_mean.shape[2], norm_mean.shape[3])
        if latent_shape == stats_shape:
            latent_mean = (latent_mean - norm_mean) / norm_std
            latent_standardized = True
        else:
            print(
                "  latent normalization: shape mismatch; "
                f"model latent (Z,H,W)={latent_shape} vs stats={stats_shape} from {latent_norm.stats_path}. "
                "Using raw latent means."
            )

    # RGB arrays
    target_rgb = palette_u8[frames_cpu.numpy()]  # (T, H, W, 3)
    recon_rgb = palette_u8[recon_cpu.numpy()]  # (T, H, W, 3)

    # Error overlay: dim target + red on wrong pixels
    error_mask = (recon_cpu != frames_cpu).numpy()  # (T, H, W) bool
    error_rgb = (target_rgb.astype(np.float32) * 0.3).astype(np.uint8)
    for t in range(T):
        error_rgb[t][error_mask[t]] = [255, 50, 50]

    # Per-frame accuracy
    H, W = frames_cpu.shape[1], frames_cpu.shape[2]
    per_frame_acc = np.array([
        1.0 - error_mask[t].sum() / (H * W) for t in range(T)
    ])

    # P(correct class) heatmap per frame
    confidence = np.stack([
        _correct_prob(logits_cpu[:, t], frames_cpu[t]) for t in range(T)
    ])  # (T, H, W)

    # Entropy per frame
    entropy = np.stack([
        _entropy(logits_cpu[:, t]) for t in range(T)
    ])  # (T, H, W)

    effective_weight, pixel_weight = _build_effective_loss_weight_map(
        frames_cpu.unsqueeze(0),
        class_weight.cpu() if class_weight is not None else None,
        class_weight_radius=cw_radius,
        class_weight_hardness=cw_hardness,
        class_weight_temporal_ema=cw_temporal_ema,
        temporal_change_boost=temporal_change_boost,
    )
    weight_map = None
    if effective_weight is not None:
        weight_map = effective_weight[0].numpy().astype(np.float32, copy=False)

    # Latent channel grid per time step
    latent_np = latent_mean.numpy()  # (Z, T_lat, H_lat, W_lat)
    T_lat = latent_np.shape[1]

    activation_data = []
    latent_channels = int(latent_np.shape[0])
    for stage_name in activation_stages:
        activation_np = activation_tensors_cpu[stage_name][0].numpy()
        display_values = activation_np
        title = _format_activation_stage_name(stage_name)
        if stage_name.startswith("encoder_block"):
            display_values = _group_activation_channels(activation_np, latent_channels)
            title = f"{title} Code"
        scale = float(np.nanpercentile(np.abs(display_values), 99.0)) if display_values.size else 0.0
        activation_data.append(
            {
                "name": stage_name,
                "title": title,
                "values": display_values,
                "T": int(display_values.shape[1]),
                "vmax": max(scale, 1e-6),
            }
        )

    # KL divergence per spatial position (mean over channels)
    kl_per_pos = 0.5 * (
        latent_mean.square() + latent_logvar.exp() - 1.0 - latent_logvar
    )  # (Z, T_lat, H_lat, W_lat)
    kl_spatial = kl_per_pos.mean(dim=0).numpy()  # (T_lat, H_lat, W_lat)

    # Source file info already captured from sampler

    # Per-frame loss using the same focal/class/pixel weighting as training.
    per_frame_loss = np.full(T, np.nan, dtype=np.float32)
    class_weight_for_loss = class_weight.cpu() if (class_weight is not None and cw_radius < 0.5) else None
    for t in range(recon_targets.shape[1]):
        pixel_weight_t = None if pixel_weight is None else pixel_weight[:, t:t + 1]
        loss_t = focal_cross_entropy(
            recon_logits[:, :, t:t + 1].float().cpu(),
            recon_targets[:, t:t + 1].cpu(),
            gamma=focal_gamma,
            class_weight=class_weight_for_loss,
            pixel_weight=pixel_weight_t,
        ).item()
        per_frame_loss[t] = loss_t

    return {
        "target_rgb": target_rgb,
        "recon_rgb": recon_rgb,
        "error_rgb": error_rgb,
        "error_mask": error_mask,
        "confidence": confidence,
        "entropy": entropy,
        "weight_map": weight_map,
        "latent": latent_np,
        "kl_spatial": kl_spatial,
        "activations": activation_data,
        "T": T,
        "T_lat": T_lat,
        "per_frame_acc": per_frame_acc,
        "per_frame_loss": per_frame_loss,
        "latent_standardized": latent_standardized,
        "clip_info": clip_info,
    }


# ---------------------------------------------------------------------------
# Interactive viewer
# ---------------------------------------------------------------------------

def _show_viewer(
    model: torch.nn.Module,
    sampler: _ClipSampler,
    palette_u8: np.ndarray,
    class_weight: torch.Tensor | None,
    latent_norm: LatentNormalization | None,
    config: dict,
    device: torch.device,
    args: argparse.Namespace,
    activation_stages: tuple[str, ...],
) -> None:
    rng = np.random.default_rng(args.seed)
    data = _run_inspection(
        model,
        sampler,
        palette_u8,
        class_weight,
        latent_norm,
        config,
        device,
        rng,
        chunk_frames=args.chunk_frames,
        chunk_overlap=args.chunk_overlap,
        activation_stages=activation_stages,
    )

    T = data["T"]

    # --- Layout: 3 columns, dynamic rows ---
    scale = args.scale
    H, W = data["target_rgb"].shape[1], data["target_rgb"].shape[2]
    panel_w = W * scale / 100
    panel_h = H * scale / 100
    ncols = 3

    encoder_activations = [
        activation for activation in data["activations"]
        if activation["name"].startswith("encoder_block")
    ]
    other_activations = [
        activation for activation in data["activations"]
        if not activation["name"].startswith("encoder_block")
    ]

    panel_specs: list[dict[str, object]] = [
        {"key": "target", "colspan": 1},
        {"key": "latent", "colspan": 2},
    ]
    panel_specs.extend({"key": f"act:{activation['name']}", "colspan": 1} for activation in encoder_activations)
    panel_specs.extend({"key": f"act:{activation['name']}", "colspan": 1} for activation in other_activations)
    if args.show_error:
        panel_specs.append({"key": "error", "colspan": 1})
    if args.show_confidence:
        panel_specs.append({"key": "confidence", "colspan": 1})
    if args.show_loss_weight:
        panel_specs.append({"key": "loss_weight", "colspan": 1})

    layout_slots: list[tuple[int, int, int, str]] = []
    row = 0
    col = 0
    for spec in panel_specs:
        colspan = int(spec["colspan"])
        if col + colspan > ncols:
            row += 1
            col = 0
        layout_slots.append((row, col, colspan, str(spec["key"])))
        col += colspan
        if col >= ncols:
            row += 1
            col = 0

    nrows = max(2, row if col == 0 else row + 1)
    fig_w = panel_w * ncols + 1.5
    fig_h = panel_h * nrows + 2.0

    fig = plt.figure(figsize=(fig_w, fig_h))
    gs = fig.add_gridspec(
        nrows, ncols,
        wspace=0.08, hspace=0.15,
        left=0.02, right=0.98, top=0.88, bottom=0.18,
    )

    axes_by_key: dict[str, matplotlib.axes.Axes] = {}
    for row_idx, col_idx, colspan, key in layout_slots:
        if colspan == 1:
            ax = fig.add_subplot(gs[row_idx, col_idx])
        else:
            ax = fig.add_subplot(gs[row_idx, col_idx:col_idx + colspan])
        axes_by_key[key] = ax

    ax_tgt = axes_by_key["target"]
    ax_err = axes_by_key.get("error")
    ax_conf = axes_by_key.get("confidence")
    ax_cw = axes_by_key.get("loss_weight")
    ax_lat = axes_by_key["latent"]
    activation_axes = {
        activation["name"]: axes_by_key[f"act:{activation['name']}"]
        for activation in data["activations"]
    }

    for ax in axes_by_key.values():
        ax.set_axis_off()
        style_image_axes(ax)

    im_tgt = ax_tgt.imshow(data["target_rgb"][0], interpolation="nearest")
    im_err = None
    if ax_err is not None:
        im_err = ax_err.imshow(data["error_rgb"][0], interpolation="nearest")

    im_conf = None
    if ax_conf is not None:
        im_conf = ax_conf.imshow(
            data["confidence"][0],
            interpolation="nearest",
            cmap="RdYlGn",
            vmin=0,
            vmax=1,
        )

    im_cw = None
    if ax_cw is not None:
        if data["weight_map"] is not None:
            cw_vmin = data["weight_map"].min()
            cw_vmax = data["weight_map"].max()
            im_cw = ax_cw.imshow(
                data["weight_map"][0],
                interpolation="nearest",
                cmap="inferno",
                vmin=cw_vmin,
                vmax=cw_vmax,
            )
        else:
            im_cw = ax_cw.imshow(np.zeros((H, W)), interpolation="nearest", cmap="gray")
            ax_cw.set_title("(no loss weighting)", fontsize=9)

    # Latent grid for frame 0
    lat_t0 = _latent_channel_grid(data["latent"][:, 0])
    lat_cmap = plt.get_cmap("coolwarm").copy()
    lat_cmap.set_bad(color=BG_COLOR)
    im_lat = ax_lat.imshow(lat_t0, interpolation="nearest", cmap=lat_cmap,
                           vmin=-3, vmax=3)

    activation_images: dict[str, matplotlib.image.AxesImage] = {}
    for activation in data["activations"]:
        ax = activation_axes[activation["name"]]
        activation_grid = _latent_channel_grid(activation["values"][:, 0])
        activation_images[activation["name"]] = ax.imshow(
            activation_grid,
            interpolation="nearest",
            cmap=lat_cmap,
            vmin=-activation["vmax"],
            vmax=activation["vmax"],
        )
        ax.set_title(activation["title"], fontsize=9)

    ax_tgt.set_title("Target", fontsize=9)
    if ax_err is not None:
        ax_err.set_title("Error", fontsize=9)
    if ax_conf is not None:
        ax_conf.set_title("Correct Probability", fontsize=9)
    if ax_cw is not None and data["weight_map"] is not None:
        ax_cw.set_title("Loss Weight", fontsize=9)
    def _latent_panel_title(d: dict) -> str:
        if d.get("latent_standardized", False):
            return "Standardized Latent μ (z-score)"
        return "Raw Latent μ"

    ax_lat.set_title(_latent_panel_title(data), fontsize=9)

    state = {"playing": False, "data": data, "frame": 0}

    def _fmt_title():
        d = state["data"]
        t = state["frame"]
        acc = d["per_frame_acc"][t]
        loss = d["per_frame_loss"][t]
        mean_acc = d["per_frame_acc"].mean()
        loss_str = "n/a" if np.isnan(loss) else f"{loss:.3f}"
        return (
            f"{d['clip_info']}  |  frame {t+1}/{d['T']}  |  "
            f"acc={acc:.3f}  loss={loss_str}  |  mean_acc={mean_acc:.3f}"
        )

    title_text = fig.suptitle(_fmt_title(), fontsize=10, fontweight="bold")

    # Slider
    ax_slider = plt.axes([0.15, 0.08, 0.55, 0.03])
    slider = Slider(ax_slider, "Frame", 1, T, valinit=1, valstep=1, valfmt="%d")
    style_widget(slider)
    enable_slider_scroll(slider)

    # Buttons
    ax_play = plt.axes([0.75, 0.08, 0.08, 0.04])
    btn_play = Button(ax_play, "Play")
    style_widget(btn_play)

    ax_resample = plt.axes([0.85, 0.08, 0.12, 0.04])
    btn_resample = Button(ax_resample, "Resample")
    style_widget(btn_resample)

    def _update_frame(t: int) -> None:
        d = state["data"]
        state["frame"] = t
        im_tgt.set_data(d["target_rgb"][t])
        if im_err is not None:
            im_err.set_data(d["error_rgb"][t])
        if im_conf is not None:
            im_conf.set_data(d["confidence"][t])
        if im_cw is not None and d["weight_map"] is not None:
            im_cw.set_data(d["weight_map"][t])
        lt = _map_time_index(t, d["T"], d["T_lat"])
        lat_grid = _latent_channel_grid(d["latent"][:, lt])
        im_lat.set_data(lat_grid)
        for activation in d["activations"]:
            image = activation_images[activation["name"]]
            activation_t = _map_time_index(t, d["T"], activation["T"])
            image.set_data(_latent_channel_grid(activation["values"][:, activation_t]))
        title_text.set_text(_fmt_title())
        fig.canvas.draw_idle()

    def on_slider(val):
        _update_frame(int(val) - 1)

    slider.on_changed(on_slider)

    def _resample():
        d = _run_inspection(
            model,
            sampler,
            palette_u8,
            class_weight,
            latent_norm,
            config,
            device,
            rng,
            chunk_frames=args.chunk_frames,
            chunk_overlap=args.chunk_overlap,
            activation_stages=activation_stages,
        )
        state["data"] = d
        ax_lat.set_title(_latent_panel_title(d), fontsize=9)
        for activation in d["activations"]:
            ax = activation_axes[activation["name"]]
            ax.set_title(activation["title"], fontsize=9)
        # Update slider range if clip length changed (unlikely but safe)
        slider.valmax = d["T"]
        slider.set_val(1)
        # Update class weight colorbar range
        if im_cw is not None and d["weight_map"] is not None:
            im_cw.set_clim(d["weight_map"].min(), d["weight_map"].max())
        for activation in d["activations"]:
            image = activation_images[activation["name"]]
            image.set_clim(-activation["vmax"], activation["vmax"])
        _update_frame(0)

    def on_play(event):
        if state["playing"]:
            anim.event_source.stop()
            btn_play.label.set_text("Play")
        else:
            anim.event_source.start()
            btn_play.label.set_text("Pause")
        state["playing"] = not state["playing"]

    btn_play.on_clicked(on_play)
    btn_resample.on_clicked(lambda _: _resample())

    def animate(_i):
        d = state["data"]
        next_frame = (state["frame"] + 1) % d["T"]
        _update_frame(next_frame)
        # Update slider without triggering on_slider (avoid double-draw)
        slider.eventson = False
        slider.set_val(next_frame + 1)
        slider.eventson = True
        return []

    def on_key(event):
        d = state["data"]
        if event.key in ("q", "escape"):
            return
        if event.key == "left":
            slider.set_val(max(1, int(slider.val) - 1))
        elif event.key == "right":
            slider.set_val(min(d["T"], int(slider.val) + 1))
        else:
            _resample()

    fig.canvas.mpl_connect("key_press_event", on_key)

    fps = args.fps
    anim = FuncAnimation(fig, animate, interval=1000 / fps, blit=False, cache_frame_data=False)

    # Start paused
    def _stop_after_init(_event):
        anim.event_source.stop()
        fig.canvas.mpl_disconnect(state["_stop_cid"])

    state["_stop_cid"] = fig.canvas.mpl_connect("draw_event", _stop_after_init)

    plt.show()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Interactive diagnostic viewer for Video VAE reconstructions.",
    )
    p.add_argument("checkpoint", help="Checkpoint directory (must contain config.json + latest.pt or best.pt)")
    p.add_argument("--best", action="store_true", help="Load best.pt instead of latest.pt")
    p.add_argument("--data-dir", default="data/normalized", help="Dataset directory (default: data/normalized)")
    p.add_argument("--seed", type=int, default=None, help="Random seed (default: random)")
    p.add_argument(
        "--clip-frames",
        type=int,
        default=None,
        help=(
            "Number of frames per sampled clip to inspect (default: checkpoint config value)."
        ),
    )
    p.add_argument(
        "--chunk-frames",
        type=int,
        default=64,
        help="Temporal chunk size used for VAE forward pass (default: 64)",
    )
    p.add_argument(
        "--chunk-overlap",
        type=int,
        default=8,
        help="Overlap between temporal chunks in frames (default: 8)",
    )
    p.add_argument("--fps", type=int, default=8, help="Playback FPS (default: 8)")
    p.add_argument("--scale", type=float, default=3.0, help="Display scale multiplier (default: 3.0)")
    p.add_argument(
        "--show-error",
        action="store_true",
        help="Show the reconstruction error panel (hidden by default)",
    )
    p.add_argument(
        "--show-confidence",
        action="store_true",
        help="Show the correct-probability panel (hidden by default)",
    )
    p.add_argument(
        "--show-loss-weight",
        action="store_true",
        help="Show the loss-weight panel (hidden by default)",
    )
    p.add_argument(
        "--activation-stages",
        nargs="*",
        default=None,
        help=(
            "Top-level model module names to visualize as intermediate activations. "
            "Defaults are architecture-specific."
        ),
    )
    p.add_argument(
        "--no-latent-normalization",
        action="store_true",
        help="Show raw latent means even if data/latents/latent_stats.json is available.",
    )
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"],
                   help="Device (default: auto)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    ckpt_dir = Path(args.checkpoint)
    if not ckpt_dir.is_dir():
        raise SystemExit(f"Not a directory: {ckpt_dir}")

    config = _load_config(ckpt_dir)
    tcfg = config["training"]
    dcfg = config["data"]
    device = _resolve_device(args.device)

    ckpt_name = "best.pt" if args.best else "latest.pt"
    ckpt_path = ckpt_dir / ckpt_name
    if not ckpt_path.is_file():
        raise SystemExit(f"Checkpoint not found: {ckpt_path}")

    print(f"Loading {ckpt_path} …")
    model = _build_model(config, device)
    ckpt = _load_checkpoint(model, ckpt_path, device)
    step = ckpt.get("step", "?")
    print(f"  step={step}  params={sum(p.numel() for p in model.parameters()):,}")

    available_activation_stages = tuple(model._modules)
    activation_stages = (
        _default_activation_stages(model)
        if args.activation_stages is None
        else tuple(args.activation_stages)
    )
    invalid_stages = [name for name in activation_stages if name not in available_activation_stages]
    if invalid_stages:
        choices = ", ".join(available_activation_stages)
        raise SystemExit(
            "Unknown activation stages: "
            f"{', '.join(invalid_stages)}. Available stages: {choices}"
        )
    if activation_stages:
        print(f"  activation stages: {', '.join(activation_stages)}")
    else:
        print("  activation stages: disabled")

    # Palette
    palette = load_palette_tensor(args.data_dir)
    palette_u8 = (palette.clamp(0, 1).numpy() * 255).astype(np.uint8)
    num_colors = dcfg["num_colors"]

    # Class weights
    class_weight = None
    if tcfg.get("use_class_weights", False):
        soften = tcfg.get("class_weight_soften", 0.3)
        class_weight = _load_class_weights(args.data_dir, num_classes=num_colors, soften=soften)
        if class_weight is not None:
            print(f"  class weights: soften={soften}, range=[{class_weight.min():.3f}, {class_weight.max():.3f}]")

    # Lightweight clip sampler (mmap, no full dataset load)
    clip_frames = int(args.clip_frames) if args.clip_frames is not None else int(dcfg["clip_frames"])
    if clip_frames <= 0:
        raise SystemExit("--clip-frames must be > 0")
    if args.chunk_frames <= 0:
        raise SystemExit("--chunk-frames must be > 0")
    if args.chunk_overlap < 0:
        raise SystemExit("--chunk-overlap must be >= 0")
    if args.chunk_frames <= 2 * args.chunk_overlap:
        raise SystemExit("--chunk-frames must be greater than 2 * --chunk-overlap")
    frame_size = dcfg.get("frame_height", dcfg.get("frame_size", 224))
    print(
        "  Indexing clips: "
        f"{args.data_dir}, clip_frames={clip_frames}, frame_size={frame_size}"
    )
    sampler = _ClipSampler(args.data_dir, clip_frames=clip_frames, frame_size=frame_size)
    print(f"  {len(sampler._valid_files)} files indexed ({len(sampler.npz_files)} total)")

    latent_norm = None
    if args.no_latent_normalization:
        print("  latent normalization: disabled")
    else:
        latent_norm = _load_latent_normalization(PROJECT_ROOT / "data" / "latents")
    if latent_norm is not None:
        print(f"  latent normalization: loaded {latent_norm.stats_path}")

    _show_viewer(
        model,
        sampler,
        palette_u8,
        class_weight,
        latent_norm,
        config,
        device,
        args,
        activation_stages,
    )


if __name__ == "__main__":
    main()
