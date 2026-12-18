#!/usr/bin/env python3
"""Train the ViT Video VAE."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
project_root_str = str(PROJECT_ROOT)
if project_root_str not in sys.path:
    sys.path.insert(0, project_root_str)

from scripts.train import video_vae as trainer
from src.models.video_vit_vae import VideoViTVAE, _downsampled_spatial_size


_build_base_model_config = trainer.build_model_config


def add_model_specific_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--vit-hidden-dim",
        type=int,
        default=None,
        help="Transformer width. Defaults to --base-channels * 8.",
    )
    parser.add_argument("--vit-depth", type=int, default=6, help="Number of transformer blocks in encoder and decoder.")
    parser.add_argument("--vit-heads", type=int, default=8, help="Number of attention heads.")
    parser.add_argument("--vit-mlp-ratio", type=float, default=4.0, help="Transformer MLP expansion ratio.")
    parser.add_argument(
        "--vit-temporal-position-encoding",
        type=str,
        default="learned",
        choices=["learned", "rope"],
        help="Temporal position encoding inside causal ViT attention. Learned uses a fixed table sized to --clip-frames; RoPE uses rotary query/key phases.",
    )
    parser.add_argument(
        "--vit-attention-backend",
        type=str,
        default="sdpa",
        choices=["sdpa", "manual"],
        help="Attention implementation for ViT temporal blocks. SDPA uses PyTorch's scaled-dot-product attention fast path.",
    )
    parser.add_argument(
        "--vit-encoder-attention-window",
        type=int,
        default=16,
        help="Number of encoder patch/latent timesteps visible to each timestep, including itself.",
    )
    parser.add_argument(
        "--vit-decoder-attention-window",
        type=int,
        default=None,
        help="Number of decoder latent timesteps visible to each timestep for causal decoder variants. Defaults to --vit-encoder-attention-window.",
    )
    parser.add_argument(
        "--latent-bound",
        type=str,
        default="none",
        choices=["none", "tanh", "rmsnorm"],
        help="Optional bounding nonlinearity applied to posterior mean (none, tanh, rmsnorm).",
    )
    parser.add_argument(
        "--latent-bound-scale",
        type=float,
        default=4.0,
        help="Scale for --latent-bound (tanh outputs in (-scale, +scale); rmsnorm fixes per-token RMS to scale).",
    )
    parser.add_argument(
        "--latent-min-logvar",
        type=float,
        default=-30.0,
        help="Lower clamp on posterior logvar (e.g. -6.0 enforces std >= 0.05).",
    )
    parser.add_argument(
        "--latent-max-logvar",
        type=float,
        default=10.0,
        help="Upper clamp on posterior logvar.",
    )


def validate_model_specific_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    hidden_dim = int(args.vit_hidden_dim or args.base_channels * 8)
    if hidden_dim <= 0:
        parser.error("--vit-hidden-dim must be > 0")
    if args.vit_depth <= 0:
        parser.error("--vit-depth must be > 0")
    if args.vit_heads <= 0:
        parser.error("--vit-heads must be > 0")
    if hidden_dim % args.vit_heads != 0:
        parser.error("--vit-hidden-dim, or --base-channels * 8 by default, must be divisible by --vit-heads")
    if args.vit_mlp_ratio <= 0.0:
        parser.error("--vit-mlp-ratio must be > 0")
    if args.vit_temporal_position_encoding not in {"learned", "rope"}:
        parser.error("--vit-temporal-position-encoding must be 'learned' or 'rope'")
    if args.vit_attention_backend not in {"sdpa", "manual"}:
        parser.error("--vit-attention-backend must be 'sdpa' or 'manual'")
    if args.vit_encoder_attention_window <= 0:
        parser.error("--vit-encoder-attention-window must be > 0")
    if args.vit_decoder_attention_window is not None and args.vit_decoder_attention_window <= 0:
        parser.error("--vit-decoder-attention-window must be > 0")
    if args.latent_bound_scale <= 0.0:
        parser.error("--latent-bound-scale must be > 0")
    if args.latent_min_logvar > args.latent_max_logvar:
        parser.error("--latent-min-logvar must be <= --latent-max-logvar")


def _latent_clip_frames(args: argparse.Namespace) -> int:
    clip_frames = int(args.clip_frames)
    if int(args.temporal_downsample) == 1:
        return (clip_frames + 1) // 2
    return clip_frames


def build_model_kwargs(args: argparse.Namespace, *, num_colors: int) -> dict[str, object]:
    return {
        "num_colors": num_colors,
        "base_channels": args.base_channels,
        "latent_channels": args.latent_channels,
        "temporal_downsample": args.temporal_downsample,
        "latent_grid_size": int(args.latent_grid_size),
        "dropout": args.dropout,
        "hidden_dim": args.vit_hidden_dim,
        "depth": args.vit_depth,
        "num_heads": args.vit_heads,
        "mlp_ratio": args.vit_mlp_ratio,
        "encoder_attention_window": args.vit_encoder_attention_window,
        "decoder_attention_window": args.vit_decoder_attention_window,
        "temporal_position_encoding": args.vit_temporal_position_encoding,
        "max_temporal_positions": _latent_clip_frames(args),
        "attention_backend": args.vit_attention_backend,
        "latent_bound": args.latent_bound,
        "latent_bound_scale": args.latent_bound_scale,
        "latent_min_logvar": args.latent_min_logvar,
        "latent_max_logvar": args.latent_max_logvar,
    }


def build_model_config(
    args: argparse.Namespace,
    *,
    num_parameters: int,
    discriminator_num_parameters: int,
) -> dict[str, object]:
    config = _build_base_model_config(
        args,
        num_parameters=num_parameters,
        discriminator_num_parameters=discriminator_num_parameters,
    )
    latent_grid_size = int(args.latent_grid_size)
    patch_size = 8
    decoder_patch_size = 8
    decoder_stride = 4
    patch_grid_size = 224 // patch_size
    decoder_grid_size = 224 // decoder_stride
    temporal_position_encoding = str(args.vit_temporal_position_encoding)
    temporal_suffix = "rope" if temporal_position_encoding == "rope" else "learned_temporal"
    config.update(
        {
            "architecture": f"hierarchical_overlap_vit_causal_streaming_{temporal_suffix}",
            "vit_architecture": "overlap-causal-stream",
            "vit_patch_size": patch_size,
            "vit_decoder_patch_size": decoder_patch_size,
            "vit_decoder_stride": decoder_stride,
            "vit_patch_merge_factor": patch_grid_size // latent_grid_size,
            "vit_decoder": f"overlapping_8x8_patch_unpatchify_causal_streaming_{temporal_suffix}_decoder",
            "vit_decoder_grid_size": decoder_grid_size,
            "vit_decoder_attention_grid_size": latent_grid_size,
            "vit_decoder_upsample_depth": 1,
            "vit_decoder_temporal_upsample_stage": "feature_grid",
            "vit_logit_refine_depth": 0,
            "vit_full_res_refine_depth": 0,
            "vit_hidden_dim": int(args.vit_hidden_dim or args.base_channels * 8),
            "vit_depth": int(args.vit_depth),
            "vit_heads": int(args.vit_heads),
            "vit_mlp_ratio": float(args.vit_mlp_ratio),
            "vit_max_temporal_positions": _latent_clip_frames(args),
            "vit_encoder_attention_window": int(args.vit_encoder_attention_window),
            "vit_decoder_attention_window": int(args.vit_decoder_attention_window or args.vit_encoder_attention_window),
            "vit_temporal_position_encoding": temporal_position_encoding,
            "vit_attention_backend": str(args.vit_attention_backend),
            "vit_streaming_encoder_context_frames": int(args.vit_depth) * (int(args.vit_encoder_attention_window) - 1),
            "vit_streaming_decoder_context_frames": int(args.vit_depth) * (int(args.vit_decoder_attention_window or args.vit_encoder_attention_window) - 1),
            "latent_bound": str(args.latent_bound),
            "latent_bound_scale": float(args.latent_bound_scale),
            "latent_min_logvar": float(args.latent_min_logvar),
            "latent_max_logvar": float(args.latent_max_logvar),
            "is_frame_local": (
                int(args.temporal_downsample) == 0
                and int(args.vit_encoder_attention_window) == 1
                and int(args.vit_decoder_attention_window or args.vit_encoder_attention_window) == 1
            ),
        }
    )
    return config


def main() -> None:
    trainer.MODEL_NAME = "video_vit_vae"
    trainer.DEFAULT_OUTPUT_PREFIX = "video_vit_vae"
    trainer.MODEL_DESCRIPTION = "Train the ViT Video VAE."
    trainer.MODEL_DISPLAY_NAME = "ViT Video VAE"
    trainer.MODEL_CLS = VideoViTVAE
    trainer.DOWNSAMPLED_SPATIAL_SIZE = _downsampled_spatial_size
    trainer.add_model_specific_args = add_model_specific_args
    trainer.validate_model_specific_args = validate_model_specific_args
    trainer.build_model_kwargs = build_model_kwargs
    trainer.build_model_config = build_model_config
    trainer.main()


if __name__ == "__main__":
    main()
