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

from scripts.train import train_video_vae as trainer
from src.models.video_vit_vae import VideoViTVAE, _downsampled_spatial_size


_build_base_model_config = trainer.build_model_config


def add_model_specific_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--vit-architecture",
        type=str,
        default="hybrid",
        choices=["hybrid", "pure", "original", "swin", "swin-no-conv", "overlap"],
        help="ViT VAE architecture: 'hybrid' uses the ViT encoder plus conv decoder stack; 'pure' uses a ViT decoder plus direct patch-logit refinement; 'original' uses the first direct patchify/unpatchify ViT; 'swin' and 'swin-no-conv' use a hierarchical shifted-window decoder; 'overlap' uses a 56x56 feature grid plus overlapping 8x8 patch decode.",
    )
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
        "--vit-max-temporal-positions",
        type=int,
        default=512,
        help="Learned temporal position table length; longer clips interpolate it.",
    )


def validate_model_specific_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.vit_architecture not in {"hybrid", "pure", "original", "swin", "swin-no-conv", "overlap"}:
        parser.error("--vit-architecture must be 'hybrid', 'pure', 'original', 'swin', 'swin-no-conv', or 'overlap'")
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
    if args.vit_max_temporal_positions <= 0:
        parser.error("--vit-max-temporal-positions must be > 0")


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
        "max_temporal_positions": args.vit_max_temporal_positions,
        "architecture": args.vit_architecture,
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
    original_patch_size = 16 if latent_grid_size == 14 else 32
    patch_size = original_patch_size if args.vit_architecture == "original" else 8
    decoder_patch_size = 4 if args.vit_architecture.startswith("swin") else 8 if args.vit_architecture == "overlap" else patch_size
    decoder_stride = 4 if args.vit_architecture == "overlap" else decoder_patch_size
    patch_grid_size = 224 // patch_size
    decoder_grid_size = 224 // decoder_stride
    architecture_name = {
        "hybrid": "vit_encoder_conv_decoder",
        "pure": "pure_vit",
        "original": "original_vit",
        "swin": "hierarchical_swin_vit",
        "swin-no-conv": "hierarchical_swin_vit_no_full_res_refine",
        "overlap": "hierarchical_overlap_vit",
    }[args.vit_architecture]
    decoder_name = {
        "hybrid": "vit_14x14_upsampler_plus_conv_stack",
        "pure": "direct_patch_logit_refiner",
        "original": "direct_patch_unpatchify",
        "swin": "hierarchical_swin_feature_refiner",
        "swin-no-conv": "hierarchical_swin_direct_4x4_unpatchify",
        "overlap": "overlapping_8x8_patch_unpatchify",
    }[args.vit_architecture]
    config.update(
        {
            "architecture": architecture_name,
            "vit_architecture": str(args.vit_architecture),
            "vit_patch_size": patch_size,
            "vit_decoder_patch_size": decoder_patch_size,
            "vit_decoder_stride": decoder_stride,
            "vit_patch_merge_factor": patch_grid_size // latent_grid_size,
            "vit_decoder": decoder_name,
            "vit_decoder_grid_size": (
                14 if args.vit_architecture == "hybrid" else decoder_grid_size if args.vit_architecture.startswith("swin") or args.vit_architecture == "overlap" else patch_grid_size
            ),
            "vit_decoder_attention_grid_size": (
                14 if args.vit_architecture == "hybrid" else decoder_grid_size if args.vit_architecture == "overlap" else patch_grid_size if args.vit_architecture.startswith("swin") else latent_grid_size
            ),
            "vit_decoder_upsample_depth": 1 if args.vit_architecture in {"hybrid", "swin", "swin-no-conv", "overlap"} else 0,
            "vit_decoder_temporal_upsample_stage": (
                "feature_grid" if args.vit_architecture in {"swin", "swin-no-conv", "overlap"} else "output_head"
            ),
            "vit_logit_refine_depth": 2 if args.vit_architecture == "pure" else 0,
            "vit_full_res_refine_depth": 2 if args.vit_architecture == "swin" else 0,
            "vit_hidden_dim": int(args.vit_hidden_dim or args.base_channels * 8),
            "vit_depth": int(args.vit_depth),
            "vit_heads": int(args.vit_heads),
            "vit_mlp_ratio": float(args.vit_mlp_ratio),
            "vit_max_temporal_positions": int(args.vit_max_temporal_positions),
        }
    )
    return config


def main() -> None:
    trainer.MODEL_NAME = "video_vit_vae"
    trainer.DEFAULT_OUTPUT_PREFIX = "video_vit_vae"
    trainer.MODEL_DESCRIPTION = "Train the ViT Video VAE."
    trainer.MODEL_DISPLAY_NAME = "ViT Video VAE"
    trainer.SCRIPT_NAME = Path(__file__).name
    trainer.MODEL_CLS = VideoViTVAE
    trainer.DOWNSAMPLED_SPATIAL_SIZE = _downsampled_spatial_size
    trainer.add_model_specific_args = add_model_specific_args
    trainer.validate_model_specific_args = validate_model_specific_args
    trainer.build_model_kwargs = build_model_kwargs
    trainer.build_model_config = build_model_config
    trainer.main()


if __name__ == "__main__":
    main()
