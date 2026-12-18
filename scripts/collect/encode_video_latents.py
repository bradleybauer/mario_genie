#!/usr/bin/env python3
"""Pre-encode normalized frames into VAE latents for faster DiT training.

Reads data/normalized/*.npz, encodes each recording's frames through a frozen
video VAE, and writes per-recording .npz files to data/latents/ containing
posterior means as latents (float16), posterior log variances (float16), and actions.

Usage:
    python scripts/encode_latents.py --video-vae-checkpoint checkpoints/my_vae/video_vae_best.pt
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
project_root_str = str(PROJECT_ROOT)
if project_root_str not in sys.path:
    sys.path.insert(0, project_root_str)

from src.models.latent_utils import load_json
from src.models.video_vae import VideoVAE, resolve_latent_grid_size
from src.models.video_vit_vae import VideoViTVAE
from src.data.video_frames import SUPPORTED_FRAME_SIZES, resize_palette_frames, validate_frame_size
from src.path_utils import serialize_project_path
from src.training.training_utils import create_accelerator_runtime

console = Console()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pre-encode normalized frames into VAE latents.")
    parser.add_argument("--data-dir", type=str, default="data/normalized",
                        help="Directory containing normalized .npz files.")
    parser.add_argument(
        "--frame-size",
        type=int,
        default=None,
        choices=SUPPORTED_FRAME_SIZES,
        help="Resize frames to this square size before VAE encoding.",
    )
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Directory to write latent .npz files (defaults to data/latents.")
    parser.add_argument("--video-vae-checkpoint", type=str, default=None,
                        help="Path to the video VAE checkpoint (.pt).")
    parser.add_argument("--video-vae-config", type=str, default=None,
                        help="Path to the video VAE config.json (inferred from checkpoint dir if omitted).")
    parser.add_argument("--batch-frames", type=int, default=64,
                        help="Number of frames to encode at once (temporal batch size).")
    parser.add_argument("--min-batch-frames", type=int, default=2,
                        help="Minimum frames per chunk when auto-shrinking after CUDA OOM.")
    parser.add_argument("--onehot-dtype", type=str, default="bfloat16",
                        choices=["float32", "float16", "bfloat16"])
    parser.add_argument("--autocast", action="store_true", default=True,
                        help="Use torch.autocast for encoding.")
    parser.add_argument("--autocast-dtype", type=str, default="bfloat16",
                        choices=["float16", "bfloat16"])
    parser.add_argument("--mixed-precision", type=str, default="bf16",
                        choices=["no", "fp16", "bf16"],
                        help="Mixed precision mode passed to Accelerator.")
    parser.add_argument("--no-auto-batch-shrink", action="store_true",
                        help="Disable automatic batch-frames reduction on CUDA OOM.")
    parser.add_argument("--overwrite", action="store_true",
                        help="Re-encode files that already exist in output-dir.")
    parser.add_argument(
        "--stats-only",
        action="store_true",
        help="Skip encoding and recompute latent_stats.json from existing latent .npz files in output-dir.",
    )
    args = parser.parse_args()
    args.frame_size = validate_frame_size(args.frame_size)
    if args.output_dir is None:
        args.output_dir = "data/latents" if args.frame_size == 224 else f"data/latents_{args.frame_size}"
    if not args.stats_only and not args.video_vae_checkpoint:
        parser.error("--video-vae-checkpoint is required unless --stats-only is set")
    return args


def infer_vae_config_path(args: argparse.Namespace) -> Path:
    if args.video_vae_config is not None:
        return Path(args.video_vae_config).resolve()
    if args.video_vae_checkpoint is None:
        raise FileNotFoundError("--video-vae-checkpoint is required to infer the VAE config path")
    sibling = Path(args.video_vae_checkpoint).resolve().parent / "config.json"
    if sibling.is_file():
        return sibling
    raise FileNotFoundError(
        "Could not infer VAE config from checkpoint directory; pass --video-vae-config explicitly."
    )


def config_value(
    model_cfg: dict[str, Any],
    training_cfg: dict[str, Any],
    legacy_cfg: dict[str, Any],
    name: str,
    default: object,
) -> object:
    return model_cfg.get(name, training_cfg.get(name, legacy_cfg.get(name, default)))


def normalize_checkpoint_state_dict(state: object) -> dict[str, Any]:
    state_dict = state["model"] if isinstance(state, dict) and "model" in state else state
    if not isinstance(state_dict, dict):
        raise TypeError(f"Expected checkpoint state_dict to be a dict, got {type(state_dict).__name__}")
    if any(str(key).startswith("_orig_mod.") for key in state_dict):
        return {str(key).removeprefix("_orig_mod."): value for key, value in state_dict.items()}
    return state_dict


def detect_video_vae_model_type(cfg: dict[str, Any], state_dict: dict[str, Any]) -> str:
    model_name = str(cfg.get("model_name", "")).lower()
    model_cfg = dict(cfg.get("model", {}))
    training_cfg = dict(cfg.get("training", {}))
    architecture = str(model_cfg.get("architecture", "")).lower()
    if (
        model_name == "video_vit_vae"
        or "vit" in architecture
        or "vit_architecture" in model_cfg
        or "vit_architecture" in training_cfg
        or any(str(key).startswith(("patch_embed.", "patch_merge.", "spatial_pos")) for key in state_dict)
    ):
        return "video_vit_vae"
    return "video_vae"


def load_video_vae(
    checkpoint_path: Path,
    config_path: Path,
    num_colors: int,
    device: torch.device,
) -> tuple[torch.nn.Module, dict]:
    cfg = load_json(config_path)
    model_cfg = dict(cfg.get("model", {}))
    training_cfg = dict(cfg.get("training", {}))
    data_cfg = dict(cfg.get("data", {}))
    base_channels = int(config_value(model_cfg, training_cfg, cfg, "base_channels", 64))
    latent_channels = int(config_value(model_cfg, training_cfg, cfg, "latent_channels", 64))
    temporal_downsample = int(config_value(model_cfg, training_cfg, cfg, "temporal_downsample", 0))
    dropout = float(config_value(model_cfg, training_cfg, cfg, "dropout", 0.01))
    vae_num_colors = int(data_cfg.get("num_colors", cfg.get("num_colors", num_colors)))

    if vae_num_colors != num_colors:
        raise ValueError(
            f"VAE config expects num_colors={vae_num_colors} but palette has {num_colors}."
        )

    state = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = normalize_checkpoint_state_dict(state)
    model_type = detect_video_vae_model_type(cfg, state_dict)

    common_kwargs = {
        "num_colors": vae_num_colors,
        "base_channels": base_channels,
        "latent_channels": latent_channels,
        "temporal_downsample": temporal_downsample,
        "dropout": dropout,
        "latent_grid_size": resolve_latent_grid_size(model_cfg, cfg),
    }
    if model_type == "video_vit_vae":
        clip_frames = int(config_value(model_cfg, training_cfg, cfg, "clip_frames", 512))
        default_temporal_positions = (clip_frames + 1) // 2 if temporal_downsample == 1 else clip_frames
        vae = VideoViTVAE(
            **common_kwargs,
            hidden_dim=config_value(model_cfg, training_cfg, cfg, "vit_hidden_dim", None),
            depth=int(config_value(model_cfg, training_cfg, cfg, "vit_depth", 6)),
            num_heads=int(config_value(model_cfg, training_cfg, cfg, "vit_heads", 8)),
            mlp_ratio=float(config_value(model_cfg, training_cfg, cfg, "vit_mlp_ratio", 4.0)),
            encoder_attention_window=int(config_value(model_cfg, training_cfg, cfg, "vit_encoder_attention_window", 16)),
            decoder_attention_window=config_value(model_cfg, training_cfg, cfg, "vit_decoder_attention_window", None),
            temporal_position_encoding=str(config_value(model_cfg, training_cfg, cfg, "vit_temporal_position_encoding", "rope")),
            max_temporal_positions=int(config_value(model_cfg, training_cfg, cfg, "vit_max_temporal_positions", default_temporal_positions)),
            attention_backend=str(config_value(model_cfg, training_cfg, cfg, "vit_attention_backend", "sdpa")),
            latent_bound=str(config_value(model_cfg, training_cfg, cfg, "latent_bound", "none")),
            latent_bound_scale=float(config_value(model_cfg, training_cfg, cfg, "latent_bound_scale", 4.0)),
            latent_min_logvar=float(config_value(model_cfg, training_cfg, cfg, "latent_min_logvar", -30.0)),
            latent_max_logvar=float(config_value(model_cfg, training_cfg, cfg, "latent_max_logvar", 10.0)),
        )
    else:
        vae = VideoVAE(**common_kwargs)
    vae.load_state_dict(state_dict)
    vae.to(device)
    vae.eval()
    for p in vae.parameters():
        p.requires_grad_(False)

    summary = {
        "model_name": model_type,
        "base_channels": base_channels,
        "latent_channels": latent_channels,
        "temporal_downsample": temporal_downsample,
        "num_colors": vae_num_colors,
        "latent_grid_size": int(common_kwargs["latent_grid_size"]),
    }
    if model_type == "video_vit_vae":
        summary["vit_architecture"] = "overlap-causal-stream"
        summary["vit_temporal_position_encoding"] = str(config_value(model_cfg, training_cfg, cfg, "vit_temporal_position_encoding", "rope"))
    return vae, summary


def group_actions_by_latent(actions_np: np.ndarray, *, temporal_downsample: int) -> np.ndarray:
    if temporal_downsample not in (0, 1):
        raise ValueError("temporal_downsample must be 0 or 1")
    if actions_np.ndim != 1:
        raise ValueError(f"actions must be 1D frame action IDs, got shape {tuple(actions_np.shape)}")

    action_frame_count = 2 ** temporal_downsample
    if actions_np.shape[0] == 0:
        return actions_np.reshape(0, action_frame_count)

    starts = np.arange(0, actions_np.shape[0], action_frame_count, dtype=np.int64)
    offsets = np.arange(action_frame_count, dtype=np.int64)
    indices = starts[:, None] + offsets[None, :]
    indices = np.clip(indices, 0, actions_np.shape[0] - 1)
    return actions_np[indices]


def frames_to_one_hot(
    frames: torch.Tensor,
    num_colors: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Convert (B, T, H, W) palette indices to (B, num_colors, T, H, W) one-hot."""
    if frames.dtype != torch.long:
        frames = frames.long()
    out = torch.zeros(
        frames.shape[0], num_colors, frames.shape[1], frames.shape[2], frames.shape[3],
        dtype=dtype, device=frames.device,
    )
    out.scatter_(1, frames.unsqueeze(1), 1)
    return out


def encode_file(
    vae: torch.nn.Module,
    frames_np: np.ndarray,
    *,
    num_colors: int,
    batch_frames: int,
    min_batch_frames: int,
    onehot_dtype: torch.dtype,
    device: torch.device,
    autocast_ctx,
    auto_batch_shrink: bool,
    require_even_batch_frames: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode all frames from one recording, returning mean/logvar arrays as float16 numpy.

    Uses the VAE's streaming encoder path so causal temporal state is carried
    across chunk boundaries instead of resetting every batch.
    """
    total_frames = frames_np.shape[0]
    latent_chunks: list[np.ndarray] = []
    logvar_chunks: list[np.ndarray] = []
    encode_state = vae.init_encode_stream_state()

    if batch_frames < 1:
        raise ValueError("batch_frames must be >= 1")
    if min_batch_frames < 1:
        raise ValueError("min_batch_frames must be >= 1")
    if require_even_batch_frames and (batch_frames % 2 != 0 or min_batch_frames % 2 != 0):
        raise ValueError("batch_frames and min_batch_frames must be even when temporal downsampling is enabled")

    effective_batch_frames = max(batch_frames, min_batch_frames)
    start = 0
    while start < total_frames:
        current_batch_frames = min(effective_batch_frames, total_frames - start)
        if require_even_batch_frames and current_batch_frames > 1 and current_batch_frames % 2 != 0:
            current_batch_frames -= 1
        end = min(start + current_batch_frames, total_frames)
        is_final_chunk = end >= total_frames

        chunk = None
        one_hot = None
        mean = None
        logvar = None

        try:
            chunk = torch.from_numpy(frames_np[start:end]).to(device)
            # VAE expects (B, C, T, H, W) — use batch=1 with T=chunk_len
            one_hot = frames_to_one_hot(chunk.unsqueeze(0), num_colors, onehot_dtype)
            with torch.inference_mode(), autocast_ctx:
                mean, logvar, next_encode_state = vae.encode_stream(one_hot, encode_state, final=is_final_chunk)
            # mean/logvar shape: (1, latent_ch, T, H', W')
            if mean.shape[2] > 0:
                latent_chunks.append(mean[0].cpu().to(torch.float16).numpy())
                logvar_chunks.append(logvar[0].cpu().to(torch.float16).numpy())
            encode_state = next_encode_state
            start = end
        except torch.OutOfMemoryError as exc:
            if device.type != "cuda" or not auto_batch_shrink:
                raise

            if current_batch_frames <= min_batch_frames:
                raise RuntimeError(
                    f"CUDA OOM even at minimum batch-frames ({min_batch_frames})."
                ) from exc

            next_batch_frames = max(min_batch_frames, current_batch_frames // 2)
            if require_even_batch_frames and next_batch_frames % 2 != 0:
                next_batch_frames -= 1
            if next_batch_frames >= current_batch_frames:
                next_batch_frames = current_batch_frames - 1
                if require_even_batch_frames and next_batch_frames % 2 != 0:
                    next_batch_frames -= 1
            next_batch_frames = max(min_batch_frames, next_batch_frames)

            console.print(
                f"[yellow][oom][/yellow] CUDA OOM at batch-frames={current_batch_frames}; "
                f"retrying with batch-frames={next_batch_frames}"
            )
            effective_batch_frames = next_batch_frames
            torch.cuda.empty_cache()
        finally:
            del chunk, one_hot, mean, logvar

    # Concatenate along temporal axis (dim 1 in (C, T, H', W'))
    return np.concatenate(latent_chunks, axis=1), np.concatenate(logvar_chunks, axis=1)


def latent_output_is_complete(path: Path) -> bool:
    """Return whether an encoded latent file has the current required arrays."""
    if not path.is_file():
        return False
    with np.load(path, mmap_mode="r") as data:
        return all(name in data.files for name in ("latents", "logvars", "actions"))


def shard_paths_for_process(paths: list[Path], *, process_index: int, num_processes: int) -> list[Path]:
    if num_processes < 1:
        raise ValueError("num_processes must be >= 1")
    if process_index < 0 or process_index >= num_processes:
        raise ValueError(f"process_index must be in [0, {num_processes}), got {process_index}")
    return paths[process_index::num_processes]


def compute_latent_component_stats(
    latent_files: list[Path],
    *,
    chunk_frames: int = 2048,
) -> dict[str, Any]:
    """Compute per-component latent statistics over encoded latent files.

    Components are indexed by (C, H, W) and aggregated over time/file axes.
    """
    if not latent_files:
        raise RuntimeError("No latent files were provided for statistics computation.")

    component_sum: np.ndarray | None = None
    component_sum_sq: np.ndarray | None = None
    channels = 0
    height = 0
    width = 0
    count_per_component = 0
    total_values = 0
    global_sum = 0.0
    global_sum_sq = 0.0
    global_abs_sum = 0.0
    global_min = float("inf")
    global_max = float("-inf")

    for npz_path in latent_files:
        with np.load(npz_path, mmap_mode="r") as data:
            if "latents" not in data.files:
                raise ValueError(f"{npz_path.name} is missing latents array")

            latents = data["latents"]
            if latents.ndim != 4:
                raise ValueError(
                    f"{npz_path.name} has invalid latents shape {tuple(latents.shape)}; expected (C, T, H, W)"
                )

            file_channels, file_frames, file_height, file_width = (int(v) for v in latents.shape)
            if component_sum is None:
                channels = file_channels
                height = file_height
                width = file_width
                component_sum = np.zeros((channels, height, width), dtype=np.float64)
                component_sum_sq = np.zeros((channels, height, width), dtype=np.float64)
            elif (file_channels, file_height, file_width) != (channels, height, width):
                raise ValueError(
                    f"{npz_path.name} has inconsistent latent shape {tuple(latents.shape)}; "
                    f"expected ({channels}, T, {height}, {width})"
                )

            for start in range(0, file_frames, chunk_frames):
                end = min(start + chunk_frames, file_frames)
                chunk = np.asarray(latents[:, start:end], dtype=np.float32)
                chunk64 = chunk.astype(np.float64, copy=False)
                chunk_sq = np.square(chunk64)
                chunk_abs = np.abs(chunk64)

                assert component_sum is not None
                assert component_sum_sq is not None
                component_sum += chunk64.sum(axis=1, dtype=np.float64)
                component_sum_sq += chunk_sq.sum(axis=1, dtype=np.float64)

                count_per_component += int(end - start)
                total_values += int(chunk.size)
                global_sum += float(chunk64.sum(dtype=np.float64))
                global_sum_sq += float(chunk_sq.sum(dtype=np.float64))
                global_abs_sum += float(chunk_abs.sum(dtype=np.float64))
                global_min = min(global_min, float(chunk.min()))
                global_max = max(global_max, float(chunk.max()))

    if component_sum is None or component_sum_sq is None or count_per_component <= 0 or total_values <= 0:
        raise RuntimeError("Unable to compute latent statistics from provided files.")

    component_mean = component_sum / float(count_per_component)
    component_var = component_sum_sq / float(count_per_component) - np.square(component_mean)
    component_std = np.sqrt(np.maximum(component_var, 0.0))

    std_epsilon = 1e-6
    component_std_clamped = np.maximum(component_std, std_epsilon)

    global_mean = global_sum / float(total_values)
    global_var = global_sum_sq / float(total_values) - global_mean * global_mean
    global_std = float(np.sqrt(max(global_var, 0.0)))
    global_rms = float(np.sqrt(max(global_sum_sq / float(total_values), 0.0)))

    return {
        "latent_stats_version": 2,
        "normalization_scheme": "component_chw_shared_time",
        "num_files": len(latent_files),
        "latent_shape": {
            "channels": channels,
            "height": height,
            "width": width,
        },
        "count_per_component": int(count_per_component),
        "std_epsilon": std_epsilon,
        "component_mean": component_mean.tolist(),
        "component_std": component_std.tolist(),
        "component_std_clamped": component_std_clamped.tolist(),
        "global_stats": {
            "mean": float(global_mean),
            "std": global_std,
            "rms": global_rms,
            "abs_mean": float(global_abs_sum / float(total_values)),
            "min": float(global_min),
            "max": float(global_max),
        },
    }


def main() -> None:
    args = parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    runtime = create_accelerator_runtime(
        output_dir=output_dir,
        mixed_precision=args.mixed_precision,
        gradient_accumulation_steps=1,
    )
    accelerator = runtime.accelerator
    device = runtime.device

    def log(*objects: object, **kwargs: Any) -> None:
        if accelerator.is_main_process:
            console.print(*objects, **kwargs)

    latent_config_path = output_dir / "latent_config.json"
    latent_meta = load_json(latent_config_path) if latent_config_path.is_file() else {}

    if args.stats_only:
        if accelerator.is_main_process:
            latent_npz_files = sorted(p for p in output_dir.iterdir() if p.suffix == ".npz")
            if not latent_npz_files:
                raise RuntimeError(f"No latent .npz files found in {output_dir}.")

            log(f"[stats] Computing latent component stats over {len(latent_npz_files)} files...")
            stats_start = time.time()
            latent_stats = compute_latent_component_stats(latent_npz_files)
            stats_path = output_dir / "latent_stats.json"
            with stats_path.open("w") as f:
                json.dump(latent_stats, f, indent=2)
            latent_meta["latent_stats_file"] = stats_path.name
            latent_meta["latent_stats_path"] = serialize_project_path(stats_path, project_root=PROJECT_ROOT)
            latent_meta["latent_stats_version"] = int(latent_stats["latent_stats_version"])
            latent_meta["latent_normalization_scheme"] = str(latent_stats["normalization_scheme"])
            with latent_config_path.open("w") as f:
                json.dump(latent_meta, f, indent=2)
            stats_elapsed = time.time() - stats_start
            log(f"[stats] Wrote {stats_path} in {stats_elapsed:.1f}s")
            log(f"Output: {output_dir}")
        accelerator.wait_for_everyone()
        return

    log(f"Using device: {device}")
    if accelerator.num_processes > 1:
        log(f"[accelerate] Distributed encoding with {accelerator.num_processes} processes")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    dtype_map = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    onehot_dtype = dtype_map[args.onehot_dtype]
    autocast_dtype = dtype_map[args.autocast_dtype]

    autocast_enabled = args.autocast and device.type == "cuda"
    if autocast_enabled and autocast_dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        log("[autocast] bfloat16 unsupported; falling back to float16.")
        autocast_dtype = torch.float16

    def make_autocast_ctx():
        if autocast_enabled:
            return torch.autocast(device_type="cuda", dtype=autocast_dtype)
        return nullcontext()

    data_dir = Path(args.data_dir)

    # Load palette to get num_colors
    palette_path = data_dir / "palette.json"
    if not palette_path.is_file():
        raise FileNotFoundError(f"Missing {palette_path}")
    palette_info = load_json(palette_path)
    num_colors = len(palette_info["colors_rgb"])
    log(f"[palette] {num_colors} colors")

    # Load VAE
    vae_checkpoint = Path(args.video_vae_checkpoint).resolve()
    vae_config = infer_vae_config_path(args)
    vae, vae_summary = load_video_vae(vae_checkpoint, vae_config, num_colors, device)
    if not autocast_enabled and onehot_dtype != torch.float32:
        log("[encode] Non-autocast encoding requires float32 inputs; overriding --onehot-dtype to float32.")
        onehot_dtype = torch.float32

    log(
        f"[vae] latent_channels={vae_summary['latent_channels']} "
        f"temporal_downsample={vae_summary['temporal_downsample']}"
    )
    if vae_summary["temporal_downsample"] > 0 and args.batch_frames % 2 != 0:
        raise ValueError("--batch-frames must be even when the VAE uses temporal downsampling")
    if vae_summary["temporal_downsample"] > 0 and args.min_batch_frames % 2 != 0:
        raise ValueError("--min-batch-frames must be even when the VAE uses temporal downsampling")

    if device.type == "cuda":
        log(
            "[encode] CUDA settings: "
            f"batch_frames={args.batch_frames}, min_batch_frames={args.min_batch_frames}, "
            f"autocast={autocast_enabled}, auto_batch_shrink={not args.no_auto_batch_shrink}"
        )

    # Copy metadata files
    if accelerator.is_main_process:
        for meta_name in ["palette.json", "palette_distribution.json", "actions.json", "ram_addresses.json"]:
            src = data_dir / meta_name
            if src.is_file():
                shutil.copy2(src, output_dir / meta_name)

    vae_config_full = load_json(vae_config)
    latent_meta = {
        "source_data_dir": serialize_project_path(data_dir, project_root=PROJECT_ROOT),
        "video_vae_checkpoint": serialize_project_path(vae_checkpoint, project_root=PROJECT_ROOT),
        "video_vae_config_path": serialize_project_path(vae_config, project_root=PROJECT_ROOT),
        "video_vae_config": vae_config_full,
        "num_colors": num_colors,
        "temporal_downsample": int(vae_summary["temporal_downsample"]),
        "latent_temporal_stride": int(2 ** vae_summary["temporal_downsample"]),
        "action_frame_count": int(2 ** vae_summary["temporal_downsample"]),
        "action_downsample": "grouped_frame_actions",
        "latent_stats_version": 2,
        "latent_normalization_scheme": "component_chw_shared_time",
        "posterior_logvar_key": "logvars",
    }
    if accelerator.is_main_process:
        # Save full VAE config alongside latents for exact reproducibility.
        shutil.copy2(vae_config, output_dir / "video_vae_config.json")
        with latent_config_path.open("w") as f:
            json.dump(latent_meta, f, indent=2)
    accelerator.wait_for_everyone()

    # Collect normalized .npz files
    all_npz_files = sorted(p for p in data_dir.iterdir() if p.suffix == ".npz")
    if not all_npz_files:
        raise RuntimeError(f"No .npz files found in {data_dir}")

    with np.load(all_npz_files[0], mmap_mode="r") as first_data:
        first_frames = first_data["frames"]
        expected_source_frame_height = int(first_frames.shape[1])
        expected_source_frame_width = int(first_frames.shape[2])

    log(f"Found {len(all_npz_files)} recordings to encode")

    # Skip already-encoded files unless --overwrite
    if not args.overwrite:
        to_encode = []
        skipped = 0
        for p in all_npz_files:
            if latent_output_is_complete(output_dir / p.name):
                skipped += 1
            else:
                to_encode.append(p)
        if skipped:
            log(f"Skipping {skipped} already-encoded files (use --overwrite to re-encode)")
        all_npz_files = to_encode

    npz_files = shard_paths_for_process(
        all_npz_files,
        process_index=accelerator.process_index,
        num_processes=accelerator.num_processes,
    )
    log(
        f"[accelerate] Rank 0 will encode {len(npz_files)} of {len(all_npz_files)} pending files"
    )

    total_frames_encoded = 0
    start_time = time.time()

    if npz_files:
        with Progress(
            SpinnerColumn(),
            TextColumn("{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            TextColumn("{task.fields[status]}"),
            disable=not accelerator.is_main_process,
            refresh_per_second=2,
        ) as progress:
            task = progress.add_task("Encoding", total=len(npz_files), status="")

            for npz_path in npz_files:
                with np.load(npz_path) as data:
                    frames = np.asarray(data["frames"])
                    actions = np.asarray(data["actions"])

                file_height = int(frames.shape[1])
                file_width = int(frames.shape[2])
                if (file_height, file_width) != (expected_source_frame_height, expected_source_frame_width):
                    raise ValueError(
                        f"{npz_path.name} has frame shape {(file_height, file_width)}; expected "
                        f"{(expected_source_frame_height, expected_source_frame_width)}"
                    )

                frames = resize_palette_frames(
                    frames,
                    target_height=args.frame_size,
                    target_width=args.frame_size,
                )

                num_frames = frames.shape[0]
                progress.update(task, status=f"{npz_path.name} ({num_frames} frames)")

                latents, logvars = encode_file(
                    vae,
                    frames,
                    num_colors=num_colors,
                    batch_frames=args.batch_frames,
                    min_batch_frames=args.min_batch_frames,
                    onehot_dtype=onehot_dtype,
                    device=device,
                    autocast_ctx=make_autocast_ctx(),
                    auto_batch_shrink=not args.no_auto_batch_shrink,
                    require_even_batch_frames=vae_summary["temporal_downsample"] > 0,
                )
                latent_actions = group_actions_by_latent(
                    actions,
                    temporal_downsample=vae_summary["temporal_downsample"],
                )

                out_path = output_dir / npz_path.name
                np.savez_compressed(
                    out_path,
                    latents=latents,
                    logvars=logvars,
                    actions=latent_actions,
                )

                total_frames_encoded += num_frames
                elapsed = max(time.time() - start_time, 1e-6)
                fps = total_frames_encoded / elapsed
                progress.update(task, advance=1, status=f"{fps:.0f} frames/s total")

        elapsed = time.time() - start_time
        local_summary = torch.tensor(
            [total_frames_encoded, len(npz_files)],
            dtype=torch.long,
            device=device,
        )
        global_summary = accelerator.reduce(local_summary, reduction="sum")
        if accelerator.is_main_process:
            global_frames = int(global_summary[0].item())
            global_files = int(global_summary[1].item())
            console.print(
                f"Done. Encoded {global_frames:,} frames from {global_files} files "
                f"in {elapsed:.1f}s ({global_frames / max(elapsed, 1e-6):.0f} frames/s aggregate)"
            )
    else:
        local_summary = torch.zeros(2, dtype=torch.long, device=device)
        accelerator.reduce(local_summary, reduction="sum")
        if all_npz_files:
            log("No files assigned to rank 0; waiting for other ranks before stats.")
        else:
            log("No new files to encode; recomputing latent stats from existing outputs.")

    accelerator.wait_for_everyone()

    if not accelerator.is_main_process:
        accelerator.wait_for_everyone()
        return

    latent_npz_files = sorted(p for p in output_dir.iterdir() if p.suffix == ".npz")
    if not latent_npz_files:
        raise RuntimeError(f"No latent .npz files found in {output_dir}.")

    console.print(f"[stats] Computing latent component stats over {len(latent_npz_files)} files...")
    stats_start = time.time()
    latent_stats = compute_latent_component_stats(latent_npz_files)
    stats_path = output_dir / "latent_stats.json"
    with stats_path.open("w") as f:
        json.dump(latent_stats, f, indent=2)
    stats_elapsed = time.time() - stats_start
    console.print(f"[stats] Wrote {stats_path} in {stats_elapsed:.1f}s")

    latent_meta["latent_stats_file"] = stats_path.name
    latent_meta["latent_stats_path"] = serialize_project_path(stats_path, project_root=PROJECT_ROOT)
    latent_meta["latent_stats_version"] = int(latent_stats["latent_stats_version"])
    latent_meta["latent_normalization_scheme"] = str(latent_stats["normalization_scheme"])
    latent_meta["frame_height"] = int(args.frame_size)
    latent_meta["frame_width"] = int(args.frame_size)
    latent_meta["source_frame_height"] = int(expected_source_frame_height)
    latent_meta["source_frame_width"] = int(expected_source_frame_width)
    latent_meta["latent_channels"] = int(latent_stats["latent_shape"]["channels"])
    latent_meta["latent_height"] = int(latent_stats["latent_shape"]["height"])
    latent_meta["latent_width"] = int(latent_stats["latent_shape"]["width"])
    latent_meta["posterior_logvar_key"] = "logvars"
    with latent_config_path.open("w") as f:
        json.dump(latent_meta, f, indent=2)

    # ── Write dataset index for fast loading ─────────────────────────
    from src.data.dataset_index import build_latent_index, write_index

    ds_index = build_latent_index(output_dir)
    idx_path = write_index(output_dir, ds_index)
    console.print(f"Wrote {idx_path}")

    console.print(f"Output: {output_dir}")
    accelerator.wait_for_everyone()


if __name__ == "__main__":
    main()
