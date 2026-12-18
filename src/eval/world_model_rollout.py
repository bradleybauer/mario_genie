"""Fixed rollout evaluation harness and error-attribution utilities.

Evaluates any latent world model checkpoint (deterministic unified/cached/
decoder-only, split encoder-decoder DiT, or unified bidirectional DiT) against
a fixed, frame-anchored benchmark suite, attributing error cleanly across:

1. VAE oracle reconstruction error (all / sprite / background / changed pixels)
2. 1-step teacher-forced dynamics error vs. copy-frame persistence baseline
3. Multi-step open-loop autoregressive rollout drift at fixed horizons
4. Counterfactual action sensitivity (NOOP / LEFT / RIGHT / RIGHT+A / GT)
5. Action-frame temporal alignment (-1 / 0 / +1 shift diagnostic)
6. CUDA-synchronized per-step inference latency (world model vs. VAE decode)
"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from src.data.oam_sprite_mask import (
    NES_SCREEN_HEIGHT,
    NES_SCREEN_WIDTH,
    align_nes_mask_to_normalized_frame,
    resize_mask_nearest,
)
from src.data.video_frames import CANONICAL_FRAME_HEIGHT, CANONICAL_FRAME_WIDTH
from src.models.latent_utils import (
    LatentNormalization,
    denoise_future_segment,
    is_readable,
    load_json,
    load_latent_normalization,
    load_latent_stats_path,
    load_video_vae,
)
from src.models.ram_world_model import RAMWorldModel
from src.models.video_dit import VideoLatentDiTDiffusers
from src.models.video_dit_decoder_only import VideoLatentDiTDecoderOnly
from src.models.video_dit_unified import VideoLatentDiTUnified
from src.models.video_ram_joint import VideoRamJointWorldModel
from src.models.video_world_model import (
    VideoLatentCausalARWorldModel,
    VideoLatentDeterministicWorldModel,
    VideoLatentDeterministicWorldModelCached,
    VideoLatentDeterministicWorldModelDecoderOnly,
)
from src.path_utils import resolve_workspace_path


SUITE_VERSION = 1

# Mesen DataCollector NES controller byte layout:
# UP=0 (1), DOWN=1 (2), LEFT=2 (4), RIGHT=3 (8),
# START=4 (16), SELECT=5 (32), B=6 (64), A=7 (128).
MESEN_ACTION_BYTES: dict[str, int] = {
    "noop": 0,
    "left": 4,
    "right": 8,
    "jump": 128,
    "right_jump": 136,
}

DEFAULT_COUNTERFACTUAL_ACTIONS: tuple[str, ...] = ("noop", "left", "right", "right_jump")
DEFAULT_HORIZONS: tuple[int, ...] = (60, 300, 600, 1800)
NES_FPS = 60.0

VideoWorldModel = (
    VideoLatentDiTDiffusers
    | VideoLatentDiTDecoderOnly
    | VideoLatentDiTUnified
    | VideoRamJointWorldModel
    | VideoLatentCausalARWorldModel
    | VideoLatentDeterministicWorldModel
    | VideoLatentDeterministicWorldModelCached
    | VideoLatentDeterministicWorldModelDecoderOnly
)


@dataclass(frozen=True)
class EvalClipSpec:
    """One fixed, frame-anchored benchmark clip."""

    clip_id: str
    episode: str
    rollout_start_frame: int
    regime: str
    sprite_frac: float
    pixel_change_rate: float
    action_change_rate: float
    noop_frac: float


@dataclass(frozen=True)
class LoadedWorldModel:
    model: VideoWorldModel
    checkpoint_path: Path
    checkpoint_name: str
    step: int | None
    model_config: dict[str, Any]
    run_config: dict[str, Any] | None
    architecture: str
    default_context_latents: int
    action_values: list[int]
    action_frame_count: int
    num_parameters: int
    ram_world_model: RAMWorldModel | None = None
    ram_context_frames: int = 64
    ram_data_dir: Path | None = None


# ---------------------------------------------------------------------------
# Checkpoint resolution & loading (pygame-free)
# ---------------------------------------------------------------------------


def resolve_world_model_checkpoint(checkpoint: str | Path, *, prefer_best: bool = False) -> Path:
    path = Path(checkpoint).resolve()
    if path.is_file() and path.suffix == ".pt":
        return path
    names = ("best.pt", "latest.pt") if prefer_best else ("latest.pt", "best.pt")
    for name in names:
        candidate = path / name
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"No .pt checkpoint found in {path} (looked for best.pt, latest.pt)"
    )


def _is_unified_dit_config(model_config: dict[str, Any]) -> bool:
    return "num_layers" in model_config and "num_encoder_layers" not in model_config


def _is_deterministic_world_model_config(model_config: dict[str, Any]) -> bool:
    return "residual_prediction" in model_config


def is_deterministic_architecture(architecture: str) -> bool:
    return architecture in {
        "deterministic_cached",
        "deterministic_decoder_only",
        "deterministic_causal_ar",
        "deterministic_unified",
    }


def detect_world_model_architecture(model_config: dict[str, Any]) -> str:
    architecture = str(model_config.get("architecture", "")).lower()
    if architecture:
        return architecture
    if _is_deterministic_world_model_config(model_config):
        if "num_encoder_layers" in model_config and "num_decoder_layers" in model_config:
            return "deterministic_cached"
        if _is_unified_dit_config(model_config):
            return "deterministic_unified"
        return "deterministic_unsupported"
    if _is_unified_dit_config(model_config):
        return "unified"
    return "encoder-decoder"


def _infer_action_frame_count(model_config: dict[str, Any], model_state: dict[str, Any]) -> int:
    if "action_frame_count" in model_config:
        return int(model_config["action_frame_count"])
    action_dim = int(model_config.get("action_dim", 32))
    action_to_model = model_state.get("action_to_model.weight")
    if isinstance(action_to_model, torch.Tensor) and action_to_model.ndim == 2:
        input_dim = int(action_to_model.shape[1])
        if input_dim > 0 and input_dim % action_dim == 0:
            return max(1, input_dim // action_dim)
    return 1


def _load_model_state(model: VideoWorldModel, model_state: dict[str, Any]) -> None:
    if any(str(k).startswith("_orig_mod.") for k in model_state):
        model_state = {str(k).removeprefix("_orig_mod."): v for k, v in model_state.items()}
    incompatible = model.load_state_dict(model_state, strict=False)
    allowed_missing = {"action_frame_pos"}
    missing = set(incompatible.missing_keys) - allowed_missing
    unexpected = set(incompatible.unexpected_keys)
    if missing or unexpected:
        raise RuntimeError(
            "World model checkpoint state did not match model: "
            f"missing={sorted(missing)}, unexpected={sorted(unexpected)}"
        )


def infer_default_context_latents(
    model_config: dict[str, Any],
    run_config: dict[str, Any] | None = None,
) -> int:
    max_latents = int(model_config.get("max_latents", 256))
    if run_config is not None:
        for section in ("data", "training"):
            sec = run_config.get(section)
            if isinstance(sec, dict) and sec.get("context_latents") is not None:
                candidate = int(sec["context_latents"])
                if 1 <= candidate <= max_latents - 1:
                    return candidate
    return max(1, max_latents - 1)


def _load_paired_ram_world_model(
    *,
    model_config: dict[str, Any],
    run_config: dict[str, Any] | None,
    ckpt_path: Path,
    device: torch.device,
    compile_model: bool,
) -> tuple[RAMWorldModel | None, int, Path | None]:
    if int(model_config.get("num_ram_tokens", 0)) <= 0:
        return None, 64, None
    project_root = Path(__file__).resolve().parents[2]
    ram_ckpt_raw = (run_config or {}).get("data", {}).get("ram_world_model_checkpoint")
    if not ram_ckpt_raw:
        return None, 64, None
    ram_ckpt_path = resolve_workspace_path(ram_ckpt_raw, project_root=project_root, config_dir=ckpt_path.parent)
    if ram_ckpt_path is None or not ram_ckpt_path.is_file():
        raise FileNotFoundError(
            f"RAM-conditioned checkpoint references ram_world_model_checkpoint={ram_ckpt_raw!r}, "
            f"resolved to {ram_ckpt_path} which does not exist."
        )
    ram_dir = project_root / "data" / "ram"
    if not (ram_dir / "ram_addresses.json").is_file():
        ram_dir = project_root / "data" / "normalized"
    ram_meta = load_json(ram_dir / "ram_addresses.json")
    ram_ckpt = torch.load(ram_ckpt_path, map_location="cpu", weights_only=False)
    rmc = dict(ram_ckpt["model_config"])
    ram_wm = RAMWorldModel(
        values_per_address=ram_meta["values_per_address"],
        num_actions=int(rmc["num_actions"]),
        action_values=rmc.get("action_values"),
        embed_dim=int(rmc.get("embed_dim", 8)),
        use_binary_bits=bool(rmc.get("use_binary_bits", True)),
        d_model=int(rmc["d_model"]),
        num_layers=int(rmc["num_layers"]),
        num_heads=int(rmc["num_heads"]),
        mlp_ratio=float(rmc.get("mlp_ratio", 4.0)),
        dropout=float(rmc.get("dropout", 0.0)),
        action_dim=int(rmc.get("action_dim", 40)),
        num_state_tokens=int(rmc.get("num_state_tokens", 4)),
        state_dim=int(rmc.get("state_dim", 128)),
        head_dim=int(rmc.get("head_dim", 192)),
        stay_gate_init_bias=float(rmc.get("stay_gate_init_bias", 3.0)),
    )
    ram_state = ram_ckpt["model"]
    if any(str(k).startswith("_orig_mod.") for k in ram_state):
        ram_state = {str(k).removeprefix("_orig_mod."): v for k, v in ram_state.items()}
    ram_wm.load_state_dict(ram_state)
    del ram_ckpt, ram_state
    ram_wm.to(device).eval()
    for p in ram_wm.parameters():
        p.requires_grad_(False)
    if compile_model:
        object.__setattr__(ram_wm, "step_cached", torch.compile(ram_wm.step_cached))
    return ram_wm, int(rmc.get("context_frames", 64)), ram_dir


def load_world_model_checkpoint(
    checkpoint: str | Path,
    *,
    device: torch.device,
    prefer_best: bool = False,
    compile_model: bool = False,
) -> LoadedWorldModel:
    ckpt_path = resolve_world_model_checkpoint(checkpoint, prefer_best=prefer_best)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model_config = dict(ckpt["model_config"])
    model_state = ckpt["model"]
    step_raw = ckpt.get("step")
    step = int(step_raw) if step_raw is not None else None
    model_config["action_frame_count"] = _infer_action_frame_count(model_config, model_state)
    architecture = detect_world_model_architecture(model_config)

    init_config = dict(model_config)
    init_config.pop("architecture", None)
    if architecture == "deterministic_cached":
        model: VideoWorldModel = VideoLatentDeterministicWorldModelCached(**init_config)
    elif architecture == "deterministic_decoder_only":
        model = VideoLatentDeterministicWorldModelDecoderOnly(**init_config)
    elif architecture == "deterministic_causal_ar":
        model = VideoLatentCausalARWorldModel(**init_config)
    elif architecture == "deterministic_unified":
        model = VideoLatentDeterministicWorldModel(**init_config)
    elif architecture == "dit_decoder_only":
        model = VideoLatentDiTDecoderOnly(**init_config)
    elif architecture == "video_ram_joint":
        init_config.pop("num_addresses", None)
        values_per_address = ckpt.get("values_per_address")
        if values_per_address is None:
            project_root = Path(__file__).resolve().parents[2]
            ram_dir_fb = project_root / "data" / "ram"
            if not (ram_dir_fb / "ram_addresses.json").is_file():
                ram_dir_fb = project_root / "data" / "normalized"
            values_per_address = load_json(ram_dir_fb / "ram_addresses.json")["values_per_address"]
        model = VideoRamJointWorldModel(values_per_address=values_per_address, **init_config)
    elif architecture == "unified":
        model = VideoLatentDiTUnified(**init_config)
    elif architecture in {"encoder-decoder", "split"}:
        init_config.pop("num_memory_layers", None)
        init_config.pop("history_memory_tokens", None)
        model = VideoLatentDiTDiffusers(**init_config)
        architecture = "encoder-decoder"
    else:
        raise ValueError(f"Unsupported world-model checkpoint architecture: {architecture!r}")

    _load_model_state(model, model_state)
    del ckpt, model_state
    model.to(device).eval()
    for param in model.parameters():
        param.requires_grad_(False)

    run_config: dict[str, Any] | None = None
    sibling_cfg = ckpt_path.parent / "config.json"
    if sibling_cfg.is_file():
        run_config = load_json(sibling_cfg)

    num_params = sum(p.numel() for p in model.parameters())
    if compile_model:
        if hasattr(model, "compile_cached_inference"):
            model.compile_cached_inference()  # type: ignore[union-attr]
        elif hasattr(model, "encode_history") and hasattr(model, "decode_future"):
            object.__setattr__(model, "encode_history", torch.compile(model.encode_history))
            object.__setattr__(model, "decode_future", torch.compile(model.decode_future))
        elif hasattr(model, "encode_history") and hasattr(model, "decode_next"):
            object.__setattr__(model, "encode_history", torch.compile(model.encode_history))
            object.__setattr__(model, "decode_next", torch.compile(model.decode_next))
            if hasattr(model, "decode_next_cached") and hasattr(model, "append_history_cached"):
                object.__setattr__(model, "decode_next_cached", torch.compile(model.decode_next_cached))
                object.__setattr__(model, "append_history_cached", torch.compile(model.append_history_cached))
        elif hasattr(model, "predict_velocity_cached") and hasattr(model, "append_history_cached"):
            object.__setattr__(model, "predict_velocity_cached", torch.compile(model.predict_velocity_cached))
            object.__setattr__(model, "append_history_cached", torch.compile(model.append_history_cached))
        elif hasattr(model, "step_cached") and hasattr(model, "init_rolling_cache"):
            object.__setattr__(model, "step_cached", torch.compile(model.step_cached))
        else:
            model = torch.compile(model)  # type: ignore[assignment]

    action_values = [
        int(v)
        for v in model_config.get("action_values", list(range(int(model_config["num_actions"]))))
    ]

    if architecture == "video_ram_joint":
        ram_wm, ram_ctx = None, 0
        project_root = Path(__file__).resolve().parents[2]
        ram_dir_raw = (run_config or {}).get("data", {}).get("ram_data_dir")
        ram_data_dir = resolve_workspace_path(ram_dir_raw, project_root=project_root, config_dir=ckpt_path.parent) if ram_dir_raw else None
        if ram_data_dir is None or not ram_data_dir.is_dir():
            cand = project_root / "data" / "ram"
            ram_data_dir = cand if (cand / "ram_addresses.json").is_file() else (project_root / "data" / "normalized")
    else:
        ram_wm, ram_ctx, ram_data_dir = _load_paired_ram_world_model(
            model_config=model_config,
            run_config=run_config,
            ckpt_path=ckpt_path,
            device=device,
            compile_model=compile_model,
        )

    return LoadedWorldModel(
        model=model,
        checkpoint_path=ckpt_path,
        checkpoint_name=ckpt_path.parent.name if ckpt_path.stem in {"latest", "best"} else ckpt_path.stem,
        step=step,
        model_config=model_config,
        run_config=run_config,
        architecture=architecture,
        default_context_latents=infer_default_context_latents(model_config, run_config),
        action_values=action_values,
        action_frame_count=int(model_config["action_frame_count"]),
        num_parameters=num_params,
        ram_world_model=ram_wm,
        ram_context_frames=ram_ctx,
        ram_data_dir=ram_data_dir,
    )


def load_eval_environment(
    *,
    data_dir: Path,
    project_root: Path,
    device: torch.device,
    latent_channels: int,
    norm_dir_override: Path | None = None,
) -> dict[str, Any]:
    """Load latent metadata, normalization stats, palette, VAE, and normalized data path."""
    latent_meta_path = data_dir / "latent_config.json"
    latent_meta = load_json(latent_meta_path) if latent_meta_path.is_file() else {}

    latent_height = int(latent_meta.get("latent_height", 7))
    latent_width = int(latent_meta.get("latent_width", 7))
    stats_path = load_latent_stats_path(
        data_dir=data_dir,
        latent_meta=latent_meta,
        project_root=project_root,
    )
    latent_norm: LatentNormalization | None = None
    if stats_path is not None:
        latent_norm = load_latent_normalization(
            stats_path=stats_path,
            latent_channels=latent_channels,
            latent_height=latent_height,
            latent_width=latent_width,
            device=device,
        )

    palette_path = data_dir / "palette.json"
    if not palette_path.is_file():
        raise FileNotFoundError(f"Palette not found: {palette_path}")
    palette_rgb = np.asarray(load_json(palette_path)["colors_rgb"], dtype=np.uint8)
    num_colors = int(palette_rgb.shape[0])

    vae_ckpt = resolve_workspace_path(
        latent_meta.get("video_vae_checkpoint"),
        project_root=project_root,
        config_dir=data_dir,
    )
    vae_cfg = resolve_workspace_path(
        latent_meta.get("video_vae_config_path"),
        project_root=project_root,
        config_dir=data_dir,
    )
    if not is_readable(vae_cfg) and is_readable(vae_ckpt) and vae_ckpt is not None:
        sibling = vae_ckpt.parent / "config.json"
        if sibling.is_file():
            vae_cfg = sibling
    if not is_readable(vae_ckpt) or not is_readable(vae_cfg) or vae_ckpt is None or vae_cfg is None:
        raise FileNotFoundError(f"Cannot resolve VAE checkpoint/config: ckpt={vae_ckpt}, cfg={vae_cfg}")

    vae, vae_info = load_video_vae(
        checkpoint_path=vae_ckpt,
        config_path=vae_cfg,
        num_colors=num_colors,
        device=device,
    )
    temporal_stride = int(
        latent_meta.get("latent_temporal_stride", 2 ** int(vae_info.get("temporal_downsample", 0)))
    )
    frame_height = int(latent_meta.get("frame_height", CANONICAL_FRAME_HEIGHT))
    frame_width = int(latent_meta.get("frame_width", CANONICAL_FRAME_WIDTH))

    if norm_dir_override is not None:
        norm_dir = norm_dir_override.resolve()
    else:
        resolved_norm = resolve_workspace_path(
            latent_meta.get("source_data_dir", "data/normalized"),
            project_root=project_root,
            config_dir=data_dir,
        )
        norm_dir = resolved_norm if resolved_norm is not None else (project_root / "data" / "normalized").resolve()

    return {
        "latent_meta": latent_meta,
        "latent_norm": latent_norm,
        "palette_rgb": palette_rgb,
        "num_colors": num_colors,
        "vae": vae,
        "vae_info": vae_info,
        "vae_checkpoint": str(vae_ckpt),
        "temporal_stride": max(1, temporal_stride),
        "frame_height": frame_height,
        "frame_width": frame_width,
        "norm_dir": norm_dir,
    }


# ---------------------------------------------------------------------------
# Fixed benchmark suite generation & persistence
# ---------------------------------------------------------------------------


def align_sprite_mask_clip(
    mask_clip: np.ndarray,
    target_shape: tuple[int, int],
) -> np.ndarray:
    """Align a (T, H_src, W_src) boolean sprite mask clip to (T, H_tgt, W_tgt)."""
    masks = np.asarray(mask_clip, dtype=bool)
    if masks.ndim != 3:
        raise ValueError(f"Expected 3D sprite mask clip (T, H, W), got {masks.shape}")
    if masks.shape[1:] == target_shape:
        return masks
    aligned = np.empty((masks.shape[0], target_shape[0], target_shape[1]), dtype=bool)
    for idx in range(masks.shape[0]):
        frame_mask = masks[idx]
        if frame_mask.shape == (NES_SCREEN_HEIGHT, NES_SCREEN_WIDTH):
            aligned[idx] = align_nes_mask_to_normalized_frame(frame_mask, target_shape)
        else:
            aligned[idx] = resize_mask_nearest(frame_mask, target_shape)
    return aligned


def _load_sprite_mask_slice(
    norm_dir: Path,
    episode_filename: str,
    start_frame: int,
    end_frame: int,
    target_shape: tuple[int, int],
) -> np.ndarray | None:
    stem = Path(episode_filename).stem
    sidecar = norm_dir / f"{stem}.sprite_mask.npy"
    if sidecar.is_file():
        arr = np.load(sidecar, mmap_mode="r")
        if end_frame <= int(arr.shape[0]):
            return align_sprite_mask_clip(np.asarray(arr[start_frame:end_frame], dtype=bool), target_shape)
    npz_path = norm_dir / episode_filename
    if npz_path.is_file():
        with np.load(npz_path, mmap_mode="r") as npz:
            if "sprite_mask" in npz.files and end_frame <= int(npz["sprite_mask"].shape[0]):
                return align_sprite_mask_clip(
                    np.asarray(npz["sprite_mask"][start_frame:end_frame], dtype=bool),
                    target_shape,
                )
    return None


def build_fixed_eval_suite(
    *,
    latent_dir: Path,
    norm_dir: Path,
    num_clips: int = 16,
    min_rollout_start_frame: int = 260,
    horizon_frames: int = 64,
    candidates_per_episode: int = 6,
    seed: int = 42,
) -> dict[str, Any]:
    """Deterministically select a diverse, stratified fixed benchmark suite.

    Each clip is anchored by ``rollout_start_frame`` so checkpoints with
    different ``context_latents`` or ``temporal_downsample`` evaluate on the
    exact same ground-truth future frames.
    """
    if num_clips < 1:
        raise ValueError("num_clips must be >= 1")
    rng = np.random.default_rng(seed)
    latent_files = sorted(latent_dir.glob("*.npz"))
    if not latent_files:
        raise FileNotFoundError(f"No latent .npz files in {latent_dir}")

    # Spread candidate scanning deterministically across episodes (preferring the
    # tail of sorted episodes as well as uniform stride across the full corpus).
    max_scan_episodes = min(len(latent_files), max(num_clips * 3, 40))
    ep_indices = np.linspace(0, len(latent_files) - 1, num=max_scan_episodes, dtype=int)
    scan_paths = [latent_files[int(i)] for i in dict.fromkeys(ep_indices.tolist())]

    candidates: list[EvalClipSpec] = []
    min_len = min_rollout_start_frame + horizon_frames + 2

    for path in scan_paths:
        norm_path = norm_dir / path.name
        if not norm_path.is_file():
            continue
        with np.load(norm_path, mmap_mode="r") as norm_npz:
            if "frames" not in norm_npz.files or "actions" not in norm_npz.files:
                continue
            frames_arr = norm_npz["frames"]
            actions_arr = norm_npz["actions"]
            total_frames = int(frames_arr.shape[0])
            if total_frames < min_len:
                continue
            target_shape = (int(frames_arr.shape[1]), int(frames_arr.shape[2]))

            max_start = total_frames - horizon_frames - 2
            starts = np.linspace(
                min_rollout_start_frame,
                max_start,
                num=candidates_per_episode,
                dtype=int,
            )
            jitter = rng.integers(-15, 16, size=len(starts))
            starts = np.clip(starts + jitter, min_rollout_start_frame, max_start)

            sidecar = norm_dir / f"{path.stem}.sprite_mask.npy"
            mask_mmap = np.load(sidecar, mmap_mode="r") if sidecar.is_file() else None

            for start_f in sorted(set(int(s) for s in starts)):
                end_f = start_f + horizon_frames
                clip_frames = np.asarray(frames_arr[start_f - 1 : end_f], dtype=np.uint8)
                clip_actions = np.asarray(actions_arr[start_f:end_f], dtype=np.uint8)

                pixel_change = float(np.mean(clip_frames[1:] != clip_frames[:-1]))
                action_change = float(np.mean(clip_actions[1:] != clip_actions[:-1])) if len(clip_actions) > 1 else 0.0
                noop_frac = float(np.mean(clip_actions == 0))

                if mask_mmap is not None and end_f <= int(mask_mmap.shape[0]):
                    aligned_m = align_sprite_mask_clip(
                        np.asarray(mask_mmap[start_f:end_f], dtype=bool),
                        target_shape,
                    )
                    sprite_frac = float(np.mean(aligned_m))
                else:
                    sprite_frac = 0.0

                candidates.append(
                    EvalClipSpec(
                        clip_id="",
                        episode=path.name,
                        rollout_start_frame=start_f,
                        regime="unassigned",
                        sprite_frac=sprite_frac,
                        pixel_change_rate=pixel_change,
                        action_change_rate=action_change,
                        noop_frac=noop_frac,
                    )
                )

    if not candidates:
        raise RuntimeError(
            f"No valid candidate clips found with length >= {min_len} in {norm_dir}"
        )

    # Stratify into 4 balanced gameplay regimes while maximizing episode diversity.
    selected: list[EvalClipSpec] = []
    used_episodes: set[str] = set()
    used_keys: set[tuple[str, int]] = set()

    def _pick_from_ranking(
        ranked: list[EvalClipSpec],
        regime: str,
        quota: int,
    ) -> None:
        picked = 0
        # First pass: distinct episodes
        for pass_distinct in (True, False):
            for spec in ranked:
                if picked >= quota:
                    return
                key = (spec.episode, spec.rollout_start_frame)
                if key in used_keys:
                    continue
                if pass_distinct and spec.episode in used_episodes:
                    continue
                used_keys.add(key)
                used_episodes.add(spec.episode)
                selected.append(
                    EvalClipSpec(
                        clip_id=f"clip_{len(selected):02d}_{regime}",
                        episode=spec.episode,
                        rollout_start_frame=spec.rollout_start_frame,
                        regime=regime,
                        sprite_frac=round(spec.sprite_frac, 6),
                        pixel_change_rate=round(spec.pixel_change_rate, 6),
                        action_change_rate=round(spec.action_change_rate, 6),
                        noop_frac=round(spec.noop_frac, 6),
                    )
                )
                picked += 1

    base_quota = num_clips // 4
    rem = num_clips % 4
    quotas = [base_quota + (1 if i < rem else 0) for i in range(4)]

    # 1) High sprite + active motion (enemies, jumping, busy gameplay)
    active_ranked = sorted(
        candidates,
        key=lambda c: (c.sprite_frac * 2.0 + c.pixel_change_rate) * (1.0 - 0.5 * c.noop_frac),
        reverse=True,
    )
    _pick_from_ranking(active_ranked, "active_sprite", quotas[0])

    # 2) High action inflection (frequent button changes / jump timings)
    inflection_ranked = sorted(
        candidates,
        key=lambda c: c.action_change_rate * (1.0 + 5.0 * c.sprite_frac),
        reverse=True,
    )
    _pick_from_ranking(inflection_ranked, "action_inflection", quotas[1])

    # 3) Steady running/scrolling (low noop, low action change, steady motion)
    steady_ranked = sorted(
        candidates,
        key=lambda c: (1.0 - c.noop_frac) * (1.0 - c.action_change_rate) * (0.2 + c.pixel_change_rate),
        reverse=True,
    )
    _pick_from_ranking(steady_ranked, "steady_scroll", quotas[2])

    # 4) Transitions / sparse / low-motion / menu / death segments
    # Prefer clips with either very high pixel change spikes or high noop/low sprite
    sparse_ranked = sorted(
        candidates,
        key=lambda c: (c.noop_frac + (1.0 - min(c.sprite_frac * 20.0, 1.0)) * 0.5),
        reverse=True,
    )
    _pick_from_ranking(sparse_ranked, "sparse_or_transition", quotas[3])

    # Interleave regimes so any prefix (--max-clips 4, 8, ...) stays stratified.
    by_regime: dict[str, list[EvalClipSpec]] = {}
    for spec in selected:
        by_regime.setdefault(spec.regime, []).append(spec)
    regime_order = ("active_sprite", "action_inflection", "steady_scroll", "sparse_or_transition")
    interleaved: list[EvalClipSpec] = []
    max_bucket = max((len(v) for v in by_regime.values()), default=0)
    for bucket_idx in range(max_bucket):
        for regime in regime_order:
            bucket = by_regime.get(regime, [])
            if bucket_idx < len(bucket):
                spec = bucket[bucket_idx]
                interleaved.append(
                    EvalClipSpec(
                        clip_id=f"clip_{len(interleaved):02d}_{spec.regime}",
                        episode=spec.episode,
                        rollout_start_frame=spec.rollout_start_frame,
                        regime=spec.regime,
                        sprite_frac=spec.sprite_frac,
                        pixel_change_rate=spec.pixel_change_rate,
                        action_change_rate=spec.action_change_rate,
                        noop_frac=spec.noop_frac,
                    )
                )

    return {
        "suite_version": SUITE_VERSION,
        "seed": int(seed),
        "min_rollout_start_frame": int(min_rollout_start_frame),
        "horizon_frames": int(horizon_frames),
        "num_clips": len(interleaved),
        "clips": [asdict(c) for c in interleaved],
    }


def save_eval_suite(suite: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fh:
        json.dump(suite, fh, indent=2)


def load_eval_suite(path: Path) -> dict[str, Any]:
    suite = load_json(path)
    if "clips" not in suite or not isinstance(suite["clips"], list) or not suite["clips"]:
        raise ValueError(f"Invalid or empty eval suite in {path}")
    return suite


# ---------------------------------------------------------------------------
# Single-step prediction & streaming VAE decode helpers
# ---------------------------------------------------------------------------


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def predict_next_latent(
    loaded: LoadedWorldModel,
    *,
    history_latents: torch.Tensor,
    step_actions: torch.Tensor,
    ode_steps: int,
    ode_sampler: str,
    autocast_ctx,
    rng_seed: int | None = None,
    share_noise_across_batch: bool = False,
    ram_tokens: torch.Tensor | None = None,
    seed_ram_plus1: torch.Tensor | None = None,
    cfg_scale: float = 1.0,
    history_timestep: float = 0.0,
    ram_cache_latents: int | None = None,
) -> torch.Tensor:
    """Predict a single next normalized latent ``(B, C, 1, H, W)``."""
    model = loaded.model
    arch = loaded.architecture

    if is_deterministic_architecture(arch):
        with autocast_ctx():
            if arch in {"deterministic_cached", "deterministic_decoder_only"}:
                encoded_history = model.encode_history(history_latents, step_actions[:, :-1])  # type: ignore[union-attr]
                if arch == "deterministic_cached":
                    encoded_history = model.prepare_decode_cache(  # type: ignore[union-attr]
                        encoded_history,
                        height=history_latents.shape[-2],
                        width=history_latents.shape[-1],
                    )
                return model.decode_next(history_latents[:, :, -1:], step_actions, encoded_history)  # type: ignore[union-attr]
            model_input = torch.cat((history_latents, history_latents[:, :, -1:]), dim=2)
            return model(model_input, step_actions)  # type: ignore[operator]

    # Flow-matching DiT (causal decoder-only, split encoder-decoder, or unified)
    batch, channels, _, height, width = history_latents.shape
    noise: torch.Tensor | None = None
    if rng_seed is not None:
        devices = [history_latents.device] if history_latents.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(int(rng_seed))
            if history_latents.device.type == "cuda":
                torch.cuda.manual_seed(int(rng_seed))
            if share_noise_across_batch and batch > 1:
                noise = torch.randn(
                    1, channels, 1, height, width,
                    device=history_latents.device, dtype=history_latents.dtype,
                ).expand(batch, -1, -1, -1, -1).contiguous()
            else:
                noise = torch.randn(
                    batch, channels, 1, height, width,
                    device=history_latents.device, dtype=history_latents.dtype,
                )

    if arch == "video_ram_joint":
        if seed_ram_plus1 is None:
            raise ValueError("video_ram_joint predict_next_latent requires seed_ram_plus1 (B, ctx+1, N_addr)")
        ctx = int(history_latents.shape[2])
        with autocast_ctx():
            cache = model.init_rolling_cache(  # type: ignore[union-attr]
                history_latents,
                seed_ram_plus1[:, :ctx],
                step_actions[:, :ctx],
                seed_ram_plus1[:, ctx : ctx + 1],
                max_cache_latents=ctx,
                max_ram_latents=ram_cache_latents,
                history_timestep=history_timestep,
            )
        pred, _ = model.step_rolling_cache(  # type: ignore[union-attr]
            step_actions[:, ctx : ctx + 1],
            cache,
            ode_steps=ode_steps,
            ode_sampler=ode_sampler,
            autocast_ctx=autocast_ctx,
            initial_noise=noise,
            cfg_scale=cfg_scale,
            history_timestep=history_timestep,
        )
        return pred

    if arch == "dit_decoder_only":
        ctx = int(history_latents.shape[2])
        with autocast_ctx():
            cache = model.init_rolling_cache(  # type: ignore[union-attr]
                history_latents,
                step_actions[:, :ctx],
                max_cache_latents=ctx,
                history_ram_tokens=ram_tokens[:, :ctx] if ram_tokens is not None else None,
            )
        pred, _ = model.step_rolling_cache(  # type: ignore[union-attr]
            step_actions[:, ctx : ctx + 1],
            cache,
            ode_steps=ode_steps,
            ode_sampler=ode_sampler,
            autocast_ctx=autocast_ctx,
            initial_noise=noise,
            next_ram_tokens=ram_tokens[:, ctx : ctx + 1] if ram_tokens is not None else None,
        )
        return pred

    return denoise_future_segment(
        model,
        history_latents=history_latents,
        actions=step_actions,
        ode_steps=ode_steps,
        ode_sampler=ode_sampler,
        autocast_ctx=autocast_ctx,
        initial_noise=noise,
    )


def _uses_streaming_vae(vae: torch.nn.Module) -> bool:
    return (
        getattr(vae, "architecture", None) == "overlap-causal-stream"
        and not getattr(vae, "is_frame_local", False)
        and hasattr(vae, "init_decode_stream_state")
        and hasattr(vae, "decode_stream")
    )


def _clone_stream_value(value: Any, *, batch_size: int | None = None) -> Any:
    if isinstance(value, torch.Tensor):
        cloned = value.clone()
        if batch_size is not None and cloned.ndim >= 1 and cloned.shape[0] == 1 and batch_size > 1:
            return cloned.expand(batch_size, *cloned.shape[1:]).contiguous()
        return cloned
    if isinstance(value, dict):
        return {k: _clone_stream_value(v, batch_size=batch_size) for k, v in value.items()}
    if isinstance(value, list):
        return [_clone_stream_value(v, batch_size=batch_size) for v in value]
    if isinstance(value, tuple):
        return tuple(_clone_stream_value(v, batch_size=batch_size) for v in value)
    return value


def _clone_stream_state(
    state: dict[str, Any] | None,
    *,
    batch_size: int | None = None,
) -> dict[str, Any] | None:
    if state is None:
        return None
    return _clone_stream_value(state, batch_size=batch_size)


@torch.inference_mode()
def prime_vae_decoder_state(
    vae: torch.nn.Module,
    seed_latents_denorm: torch.Tensor,
    *,
    autocast_ctx,
    chunk_latents: int = 16,
) -> dict[str, Any] | None:
    """Prime streaming VAE decoder state on seed latents (returns None if non-streaming)."""
    if not _uses_streaming_vae(vae):
        return None
    state = vae.init_decode_stream_state()  # type: ignore[operator]
    total = int(seed_latents_denorm.shape[2])
    for start in range(0, total, max(1, chunk_latents)):
        chunk = seed_latents_denorm[:, :, start : start + chunk_latents]
        with autocast_ctx():
            _, state = vae.decode_stream(chunk, state, final=False)  # type: ignore[operator]
    return state


@torch.inference_mode()
def decode_future_latents(
    vae: torch.nn.Module,
    *,
    seed_latents_denorm: torch.Tensor,
    future_latents_denorm: torch.Tensor,
    primed_state: dict[str, Any] | None,
    autocast_ctx,
    temporal_stride: int = 1,
    chunk_latents: int = 16,
    step_by_step_timing: bool = False,
    timing_steps: int = 16,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, list[float]]:
    """Decode ``future_latents_denorm`` ``(B, C, H_lat, h, w)`` into logits ``(B, K, T_frames, H, W)``.

    Returns ``(logits_float32, per_step_decode_seconds)``.
    """
    dev = device if device is not None else future_latents_denorm.device
    step_times: list[float] = []
    batch_size = int(future_latents_denorm.shape[0])
    n_latents = int(future_latents_denorm.shape[2])

    if _uses_streaming_vae(vae):
        state = _clone_stream_state(primed_state, batch_size=batch_size)
        if state is None:
            seed_b = (
                seed_latents_denorm.expand(batch_size, -1, -1, -1, -1).contiguous()
                if seed_latents_denorm.shape[0] == 1 and batch_size > 1
                else seed_latents_denorm
            )
            state = prime_vae_decoder_state(
                vae,
                seed_b,
                autocast_ctx=autocast_ctx,
                chunk_latents=chunk_latents,
            )
        logit_chunks: list[torch.Tensor] = []
        timed_end = min(n_latents, max(0, int(timing_steps))) if step_by_step_timing else 0
        for idx in range(timed_end):
            chunk = future_latents_denorm[:, :, idx : idx + 1]
            _sync_device(dev)
            t0 = time.perf_counter()
            with autocast_ctx():
                logits, state = vae.decode_stream(chunk, state, final=False)  # type: ignore[operator]
            _sync_device(dev)
            step_times.append(time.perf_counter() - t0)
            logit_chunks.append(logits.float())
        for start in range(timed_end, n_latents, max(1, chunk_latents)):
            chunk = future_latents_denorm[:, :, start : start + chunk_latents]
            with autocast_ctx():
                logits, state = vae.decode_stream(chunk, state, final=False)  # type: ignore[operator]
            logit_chunks.append(logits.float())
        return torch.cat(logit_chunks, dim=2), step_times

    # Non-streaming Conv3D VideoVAE: decode with a causal context prefix so
    # temporal convolutions see real history, then slice the future frames.
    ctx_keep = min(int(seed_latents_denorm.shape[2]), 16)
    prefix = seed_latents_denorm[:, :, -ctx_keep:]
    if step_by_step_timing:
        # Measure realistic single-step decode cost (matching play_world_model.py)
        pair_prev = prefix[:, :, -1:]
        logit_chunks = []
        for idx in range(n_latents):
            cur = future_latents_denorm[:, :, idx : idx + 1]
            inp = torch.cat((pair_prev, cur), dim=2) if temporal_stride > 1 else cur
            _sync_device(dev)
            t0 = time.perf_counter()
            with autocast_ctx():
                out = vae.decode(inp)  # type: ignore[operator]
            _sync_device(dev)
            step_times.append(time.perf_counter() - t0)
            logit_chunks.append(out[:, :, -temporal_stride:].float())
            pair_prev = cur
        return torch.cat(logit_chunks, dim=2), step_times

    full = torch.cat((prefix, future_latents_denorm), dim=2)
    with autocast_ctx():
        logits = vae.decode(full)  # type: ignore[operator]
    expected_future_frames = n_latents * temporal_stride
    return logits[:, :, -expected_future_frames:].float(), step_times


@torch.inference_mode()
def decode_future_latents_chunked(
    vae: torch.nn.Module,
    *,
    seed_latents_denorm: torch.Tensor,
    future_latents_denorm: torch.Tensor,
    primed_state: dict[str, Any] | None,
    autocast_ctx,
    gt_indices: np.ndarray | None = None,
    temporal_stride: int = 1,
    chunk_latents: int = 16,
    step_by_step_timing: bool = False,
    timing_steps: int = 16,
    device: torch.device | None = None,
) -> tuple[np.ndarray, np.ndarray | None, list[float]]:
    """Memory-bounded decode for long rollouts (e.g. 600+ frames / 10+ seconds).

    Computes ``argmax`` palette indices and optional per-pixel cross-entropy on
    GPU per chunk and immediately frees chunk logits, keeping VRAM O(chunk)
    instead of O(horizon).

    Returns ``(pred_indices_uint8 (T, H, W), ce_map_float32 (T, H, W) | None, step_times_s)``.
    """
    dev = device if device is not None else future_latents_denorm.device
    if int(future_latents_denorm.shape[0]) != 1:
        raise ValueError(
            f"decode_future_latents_chunked expects batch size 1, got {future_latents_denorm.shape[0]}"
        )
    step_times: list[float] = []
    n_latents = int(future_latents_denorm.shape[2])
    pred_chunks: list[np.ndarray] = []
    ce_chunks: list[np.ndarray] = []
    frame_cursor = 0

    def _consume_chunk(logits_chunk: torch.Tensor) -> None:
        nonlocal frame_cursor
        # logits_chunk: (1, K, T_c, H, W)
        t_c = int(logits_chunk.shape[2])
        pred_chunks.append(logits_chunk[0].argmax(dim=0).cpu().numpy().astype(np.uint8))
        if gt_indices is not None:
            logits_t = logits_chunk[0].float().permute(1, 0, 2, 3).contiguous()  # (T_c, K, H, W)
            target_t = torch.from_numpy(
                gt_indices[frame_cursor : frame_cursor + t_c].astype(np.int64)
            ).to(logits_t.device)
            ce_chunks.append(F.cross_entropy(logits_t, target_t, reduction="none").cpu().numpy())
        frame_cursor += t_c

    if _uses_streaming_vae(vae):
        state = _clone_stream_state(primed_state, batch_size=1)
        if state is None:
            state = prime_vae_decoder_state(
                vae,
                seed_latents_denorm,
                autocast_ctx=autocast_ctx,
                chunk_latents=chunk_latents,
            )
        timed_end = min(n_latents, max(0, int(timing_steps))) if step_by_step_timing else 0
        for idx in range(timed_end):
            chunk = future_latents_denorm[:, :, idx : idx + 1]
            _sync_device(dev)
            t0 = time.perf_counter()
            with autocast_ctx():
                logits, state = vae.decode_stream(chunk, state, final=False)  # type: ignore[operator]
            _sync_device(dev)
            step_times.append(time.perf_counter() - t0)
            _consume_chunk(logits)
        for start in range(timed_end, n_latents, max(1, chunk_latents)):
            chunk = future_latents_denorm[:, :, start : start + chunk_latents]
            with autocast_ctx():
                logits, state = vae.decode_stream(chunk, state, final=False)  # type: ignore[operator]
            _consume_chunk(logits)
    else:
        ctx_keep = min(int(seed_latents_denorm.shape[2]), 16)
        full_lat = torch.cat((seed_latents_denorm[:, :, -ctx_keep:], future_latents_denorm), dim=2)
        timed_end = min(n_latents, max(0, int(timing_steps))) if step_by_step_timing else 0
        for idx in range(timed_end):
            cur = future_latents_denorm[:, :, idx : idx + 1]
            if temporal_stride > 1:
                prev = full_lat[:, :, ctx_keep + idx - 1 : ctx_keep + idx]
                inp = torch.cat((prev, cur), dim=2)
            else:
                inp = cur
            _sync_device(dev)
            t0 = time.perf_counter()
            with autocast_ctx():
                out = vae.decode(inp)  # type: ignore[operator]
            _sync_device(dev)
            step_times.append(time.perf_counter() - t0)
            _consume_chunk(out[:, :, -temporal_stride:])
        for start in range(timed_end, n_latents, max(1, chunk_latents)):
            end = min(n_latents, start + chunk_latents)
            win = full_lat[:, :, start : ctx_keep + end]
            with autocast_ctx():
                out = vae.decode(win)  # type: ignore[operator]
            expected_frames = (end - start) * temporal_stride
            _consume_chunk(out[:, :, -expected_frames:])

    pred_all = np.concatenate(pred_chunks, axis=0)
    ce_all = np.concatenate(ce_chunks, axis=0) if ce_chunks else None
    return pred_all, ce_all, step_times


# ---------------------------------------------------------------------------
# Pure metric computation (unit-testable, numpy/torch only)
# ---------------------------------------------------------------------------


def _safe_mean(values: np.ndarray, mask: np.ndarray | None = None) -> float | None:
    if mask is not None:
        count = int(np.sum(mask))
        if count == 0:
            return None
        return float(np.mean(values[mask]))
    if values.size == 0:
        return None
    return float(np.mean(values))


def compute_frame_attribution_metrics(
    *,
    pred_indices: np.ndarray,
    gt_indices: np.ndarray,
    prev_gt_frame: np.ndarray,
    sprite_mask: np.ndarray | None = None,
    oracle_indices: np.ndarray | None = None,
    logits: torch.Tensor | None = None,
    ce_map: np.ndarray | None = None,
) -> dict[str, list[float | None]]:
    """Compute per-frame accuracy/CE/oracle-agreement split by sprite/bg/changed.

    Inputs:
      - ``pred_indices``: ``(T, H, W)`` uint8/int predicted palette indices
      - ``gt_indices``: ``(T, H, W)`` uint8/int ground-truth palette indices
      - ``prev_gt_frame``: ``(H, W)`` ground-truth frame immediately preceding ``t=0``
      - ``sprite_mask``: optional ``(T, H, W)`` bool mask of hardware sprite pixels
      - ``oracle_indices``: optional ``(T, H, W)`` VAE-oracle decoded palette indices
      - ``logits``: optional ``(1, K, T, H, W)`` float tensor for cross-entropy
      - ``ce_map``: optional precomputed ``(T, H, W)`` float32 cross-entropy array
    """
    T = int(gt_indices.shape[0])
    if pred_indices.shape != gt_indices.shape:
        raise ValueError(f"pred shape {pred_indices.shape} != gt shape {gt_indices.shape}")

    correct = pred_indices == gt_indices  # (T, H, W)
    # Per-frame temporal change mask against immediately preceding GT frame
    prev_frames = np.concatenate((prev_gt_frame[None, ...], gt_indices[:-1]), axis=0)
    changed_mask = gt_indices != prev_frames  # (T, H, W)

    oracle_agree = (pred_indices == oracle_indices) if oracle_indices is not None else None

    if ce_map is None and logits is not None:
        # logits: (1, K, T, H, W) -> per-pixel CE (T, H, W)
        logits_t = logits[0].permute(1, 0, 2, 3).contiguous()  # (T, K, H, W)
        target_t = torch.from_numpy(gt_indices.astype(np.int64)).to(logits_t.device)
        ce_map = F.cross_entropy(logits_t, target_t, reduction="none").cpu().numpy()

    out: dict[str, list[float | None]] = {
        "acc_all": [],
        "acc_sprite": [],
        "acc_bg": [],
        "acc_changed": [],
        "ce_all": [],
        "ce_sprite": [],
        "oracle_agree_all": [],
        "oracle_agree_sprite": [],
    }

    for t in range(T):
        c_t = correct[t].astype(np.float32)
        out["acc_all"].append(_safe_mean(c_t))
        out["acc_changed"].append(_safe_mean(c_t, changed_mask[t]))

        if sprite_mask is not None:
            sm_t = sprite_mask[t]
            out["acc_sprite"].append(_safe_mean(c_t, sm_t))
            out["acc_bg"].append(_safe_mean(c_t, ~sm_t))
        else:
            out["acc_sprite"].append(None)
            out["acc_bg"].append(None)

        if ce_map is not None:
            out["ce_all"].append(_safe_mean(ce_map[t]))
            out["ce_sprite"].append(_safe_mean(ce_map[t], sprite_mask[t]) if sprite_mask is not None else None)
        else:
            out["ce_all"].append(None)
            out["ce_sprite"].append(None)

        if oracle_agree is not None:
            oa_t = oracle_agree[t].astype(np.float32)
            out["oracle_agree_all"].append(_safe_mean(oa_t))
            out["oracle_agree_sprite"].append(
                _safe_mean(oa_t, sprite_mask[t]) if sprite_mask is not None else None
            )
        else:
            out["oracle_agree_all"].append(None)
            out["oracle_agree_sprite"].append(None)

    return out


def compute_latent_step_metrics(
    *,
    pred_latents: torch.Tensor,
    gt_latents: torch.Tensor,
    last_seed_latent: torch.Tensor,
) -> dict[str, list[float]]:
    """Compute per-step normalized latent MSE/MAE, copy-baseline skill, norm ratio, delta cosine.

    Inputs have shape ``(1, C, T, H, W)`` (``last_seed_latent`` is ``(1, C, 1, H, W)``).
    """
    T = int(gt_latents.shape[2])
    pred = pred_latents[0].float().cpu()  # (C, T, H, W)
    gt = gt_latents[0].float().cpu()
    seed = last_seed_latent[0, :, 0].float().cpu()  # (C, H, W)

    mse_list: list[float] = []
    mae_list: list[float] = []
    copy_mse_list: list[float] = []
    skill_list: list[float] = []
    norm_ratio_list: list[float] = []
    delta_cos_list: list[float] = []

    for t in range(T):
        p_t = pred[:, t]
        g_t = gt[:, t]
        prev_gt = seed if t == 0 else gt[:, t - 1]

        mse = float(torch.mean((p_t - g_t) ** 2).item())
        mae = float(torch.mean(torch.abs(p_t - g_t)).item())
        # Copy-seed persistence baseline: predicting z_t = last_seed_latent (for rollout)
        copy_mse = float(torch.mean((seed - g_t) ** 2).item())
        skill = 1.0 - (mse / copy_mse) if copy_mse > 1e-8 else 0.0

        gt_norm = float(torch.linalg.vector_norm(g_t).item())
        pred_norm = float(torch.linalg.vector_norm(p_t).item())
        norm_ratio = pred_norm / max(gt_norm, 1e-8)

        d_pred = (p_t - prev_gt).reshape(-1)
        d_gt = (g_t - prev_gt).reshape(-1)
        denom = float(torch.linalg.vector_norm(d_pred).item() * torch.linalg.vector_norm(d_gt).item())
        delta_cos = float(torch.dot(d_pred, d_gt).item() / denom) if denom > 1e-8 else 0.0

        mse_list.append(mse)
        mae_list.append(mae)
        copy_mse_list.append(copy_mse)
        skill_list.append(skill)
        norm_ratio_list.append(norm_ratio)
        delta_cos_list.append(delta_cos)

    return {
        "latent_mse": mse_list,
        "latent_mae": mae_list,
        "copy_baseline_mse": copy_mse_list,
        "skill_vs_copy": skill_list,
        "norm_ratio": norm_ratio_list,
        "delta_cosine": delta_cos_list,
    }


def decompose_pixel_error(
    *,
    vae_oracle_acc: float | None,
    wm_rollout_acc: float | None,
) -> dict[str, float | None]:
    """Decompose total world-model pixel error into VAE error vs. dynamics excess error."""
    if vae_oracle_acc is None or wm_rollout_acc is None:
        return {
            "total_error": None,
            "vae_error": None,
            "dynamics_excess_error": None,
            "dynamics_share": None,
        }
    total_err = max(0.0, 1.0 - wm_rollout_acc)
    vae_err = max(0.0, 1.0 - vae_oracle_acc)
    dyn_err = max(0.0, vae_oracle_acc - wm_rollout_acc)
    dyn_share = (dyn_err / total_err) if total_err > 1e-9 else 0.0
    return {
        "total_error": total_err,
        "vae_error": vae_err,
        "dynamics_excess_error": dyn_err,
        "dynamics_share": dyn_share,
    }


def slice_shifted_actions(
    all_actions: np.ndarray,
    *,
    seed_start: int,
    length: int,
    shift: int,
) -> np.ndarray:
    """Slice ``length`` action steps starting at ``seed_start + shift`` with edge clamping."""
    total = int(all_actions.shape[0])
    indices = np.clip(np.arange(seed_start, seed_start + length) + int(shift), 0, total - 1)
    return all_actions[indices]


# ---------------------------------------------------------------------------
# Visual strip rendering (optional)
# ---------------------------------------------------------------------------


def _render_error_overlay(
    gt_frame: np.ndarray,
    pred_frame: np.ndarray,
    sprite_mask: np.ndarray | None,
    palette_rgb: np.ndarray,
) -> np.ndarray:
    """Dimmed GT frame with background errors in red and sprite errors in bright yellow."""
    base = (palette_rgb[gt_frame].astype(np.float32) * 0.35).astype(np.uint8)
    wrong = pred_frame != gt_frame
    if sprite_mask is not None:
        bg_wrong = wrong & (~sprite_mask)
        sp_wrong = wrong & sprite_mask
        base[bg_wrong] = np.array([220, 45, 45], dtype=np.uint8)
        base[sp_wrong] = np.array([255, 230, 40], dtype=np.uint8)
    else:
        base[wrong] = np.array([220, 45, 45], dtype=np.uint8)
    return base


def save_rollout_attribution_strip(
    path: Path,
    *,
    gt_frames: np.ndarray,
    oracle_frames: np.ndarray,
    rollout_frames: np.ndarray,
    sprite_mask: np.ndarray | None,
    palette_rgb: np.ndarray,
    horizons: tuple[int, ...],
) -> None:
    """Save a grid: rows = horizons, cols = [GT | VAE Oracle | WM Rollout | Error Overlay]."""
    T = int(gt_frames.shape[0])
    valid_h = [h for h in horizons if 1 <= h <= T]
    if not valid_h:
        return
    rows = []
    for h in valid_h:
        idx = h - 1
        sm = sprite_mask[idx] if sprite_mask is not None else None
        gt_rgb = palette_rgb[gt_frames[idx]]
        ora_rgb = palette_rgb[oracle_frames[idx]]
        wm_rgb = palette_rgb[rollout_frames[idx]]
        err_rgb = _render_error_overlay(gt_frames[idx], rollout_frames[idx], sm, palette_rgb)
        rows.append(np.concatenate([gt_rgb, ora_rgb, wm_rgb, err_rgb], axis=1))
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate(rows, axis=0)).save(path)


def save_counterfactual_strip(
    path: Path,
    *,
    frames_by_label: dict[str, np.ndarray],
    palette_rgb: np.ndarray,
    step_index: int = -1,
) -> None:
    """Save a single horizontal strip comparing counterfactual actions at ``step_index``."""
    if not frames_by_label:
        return
    panels = [palette_rgb[arr[step_index]] for arr in frames_by_label.values()]
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate(panels, axis=1)).save(path)


# ---------------------------------------------------------------------------
# Full clip & suite evaluation
# ---------------------------------------------------------------------------


def _mean_non_null(values: list[float | None]) -> float | None:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not clean:
        return None
    return float(sum(clean) / len(clean))


@torch.inference_mode()
def _compute_seed_ram_tokens_and_cache(
    ram_wm: RAMWorldModel,
    *,
    seed_ram_plus1: torch.Tensor,
    seed_actions_plus1: torch.Tensor,
    max_cache_frames: int,
    autocast_ctx,
    keep_last: int | None = None,
) -> tuple[torch.Tensor, Any]:
    """Compute causal RAM state_tokens for a seed window and initialize open-loop RAM cache.

    ``seed_ram_plus1`` has shape ``(B, W + 1, N_addr)`` ending at ``rollout_start - 1``
    (optionally including extra causal warm-up frames before ``seed_start - 1``).
    ``seed_actions_plus1`` has shape ``(B, W + 1)`` aligned to those same frames.
    Returns ``(seed_ram_tokens (B, keep_last or W, S, D), ram_rolling_cache)`` where
    the last ``ctx`` entries are the causal belief states for ``[seed_start .. rollout_start - 1]``.
    """
    with autocast_ctx():
        # Transitions (t-1, action_t) -> belief state for frame t.
        prev_ram = seed_ram_plus1[:, :-1]
        next_act = seed_actions_plus1[:, 1:]
        if prev_ram.shape[1] <= max_cache_frames:
            seed_tokens = ram_wm(prev_ram, next_act).state_tokens
        else:
            # Sliding causal window matching encode_ram_tokens.py
            total = int(prev_ram.shape[1])
            stride = max(1, max_cache_frames // 2)
            chunks: list[torch.Tensor] = [ram_wm(prev_ram[:, :max_cache_frames], next_act[:, :max_cache_frames]).state_tokens]
            written = max_cache_frames
            while written < total:
                we = min(total, written + stride)
                ws = max(0, we - max_cache_frames)
                st = ram_wm(prev_ram[:, ws:we], next_act[:, ws:we]).state_tokens
                chunks.append(st[:, written - ws :])
                written = we
            seed_tokens = torch.cat(chunks, dim=1)

        if keep_last is not None and seed_tokens.shape[1] > keep_last:
            seed_tokens = seed_tokens[:, -keep_last:]

        # Initialize open-loop RAM rolling cache on the tail ending at rollout_start - 1.
        tail_len = min(int(seed_ram_plus1.shape[1]), max_cache_frames + 1)
        ram_cache = ram_wm.init_rolling_cache(
            seed_ram_plus1[:, -tail_len:],
            seed_actions_plus1[:, -tail_len:],
            max_cache_frames=max_cache_frames,
        )
    return seed_tokens.float(), ram_cache


@torch.inference_mode()
def _run_open_loop_rollout(
    loaded: LoadedWorldModel,
    *,
    seed_latents: torch.Tensor,
    actions: torch.Tensor,
    horizon: int,
    ode_steps: int,
    ode_sampler: str,
    autocast_ctx,
    device: torch.device,
    base_rng_seed: int,
    record_timing: bool = False,
    share_noise_across_batch: bool = False,
    seed_ram_plus1: torch.Tensor | None = None,
    seed_ram_actions_plus1: torch.Tensor | None = None,
    cfg_scale: float = 1.0,
    history_timestep: float = 0.0,
    ram_cache_latents: int | None = None,
) -> tuple[torch.Tensor, list[float]]:
    """Run ``horizon`` autoregressive latent steps. Returns ``(pred_latents, step_times_s)``."""
    context_latents = int(seed_latents.shape[2])
    preds: list[torch.Tensor] = []
    step_times: list[float] = []

    use_rolling_kv = (
        loaded.architecture in {"deterministic_decoder_only", "deterministic_causal_ar", "dit_decoder_only", "video_ram_joint"}
        and getattr(loaded.model, "position_encoding", "learned") == "temporal_rope"
        and hasattr(loaded.model, "init_rolling_cache")
        and hasattr(loaded.model, "step_rolling_cache")
    )
    if use_rolling_kv:
        is_joint_kv = loaded.architecture == "video_ram_joint"
        is_dit_kv = loaded.architecture == "dit_decoder_only"
        use_live_ram = is_dit_kv and loaded.ram_world_model is not None and seed_ram_plus1 is not None and seed_ram_actions_plus1 is not None
        ram_cache = None
        seed_ram_tokens: torch.Tensor | None = None
        if use_live_ram:
            assert loaded.ram_world_model is not None
            seed_ram_tokens, ram_cache = _compute_seed_ram_tokens_and_cache(
                loaded.ram_world_model,
                seed_ram_plus1=seed_ram_plus1,
                seed_actions_plus1=seed_ram_actions_plus1,
                max_cache_frames=loaded.ram_context_frames,
                autocast_ctx=autocast_ctx,
                keep_last=context_latents,
            )

        with autocast_ctx():
            if is_joint_kv:
                if seed_ram_plus1 is None:
                    raise ValueError("video_ram_joint rollout requires seed_ram_plus1 (B, ctx+1, N_addr)")
                cache = loaded.model.init_rolling_cache(  # type: ignore[union-attr]
                    seed_latents,
                    seed_ram_plus1[:, :context_latents],
                    actions[:, :context_latents],
                    seed_ram_plus1[:, context_latents : context_latents + 1],
                    max_cache_latents=context_latents,
                    max_ram_latents=ram_cache_latents,
                    history_timestep=history_timestep,
                )
            elif is_dit_kv:
                cache = loaded.model.init_rolling_cache(  # type: ignore[union-attr]
                    seed_latents,
                    actions[:, :context_latents],
                    max_cache_latents=context_latents,
                    history_ram_tokens=seed_ram_tokens,
                )
            else:
                cache = loaded.model.init_rolling_cache(  # type: ignore[union-attr]
                    seed_latents,
                    actions[:, :context_latents],
                    max_cache_latents=context_latents,
                )
        batch, channels, _, height, width = seed_latents.shape
        for offset in range(horizon):
            next_action = actions[:, context_latents + offset : context_latents + offset + 1]
            noise: torch.Tensor | None = None
            if is_dit_kv or is_joint_kv:
                devices = [seed_latents.device] if seed_latents.device.type == "cuda" else []
                with torch.random.fork_rng(devices=devices):
                    torch.manual_seed(int(base_rng_seed + offset))
                    if seed_latents.device.type == "cuda":
                        torch.cuda.manual_seed(int(base_rng_seed + offset))
                    if share_noise_across_batch and batch > 1:
                        noise = torch.randn(
                            1, channels, 1, height, width,
                            device=seed_latents.device, dtype=seed_latents.dtype,
                        ).expand(batch, -1, -1, -1, -1).contiguous()
                    else:
                        noise = torch.randn(
                            batch, channels, 1, height, width,
                            device=seed_latents.device, dtype=seed_latents.dtype,
                        )
            if record_timing:
                _sync_device(device)
                t0 = time.perf_counter()
            if is_joint_kv:
                pred, cache = loaded.model.step_rolling_cache(  # type: ignore[union-attr]
                    next_action,
                    cache,
                    ode_steps=ode_steps,
                    ode_sampler=ode_sampler,
                    autocast_ctx=autocast_ctx,
                    initial_noise=noise,
                    cfg_scale=cfg_scale,
                    history_timestep=history_timestep,
                )
            elif is_dit_kv:
                next_ram_tok: torch.Tensor | None = None
                if use_live_ram and ram_cache is not None:
                    assert loaded.ram_world_model is not None
                    ram_act = next_action.squeeze(-1) if next_action.ndim == 3 else next_action
                    with autocast_ctx():
                        _, next_ram_tok, ram_cache = loaded.ram_world_model.step_rolling_cache(
                            ram_act,
                            ram_cache,
                        )
                pred, cache = loaded.model.step_rolling_cache(  # type: ignore[union-attr]
                    next_action,
                    cache,
                    ode_steps=ode_steps,
                    ode_sampler=ode_sampler,
                    autocast_ctx=autocast_ctx,
                    initial_noise=noise,
                    next_ram_tokens=next_ram_tok,
                )
            else:
                with autocast_ctx():
                    pred, cache = loaded.model.step_rolling_cache(next_action, cache)  # type: ignore[union-attr]
            if record_timing:
                _sync_device(device)
                step_times.append(time.perf_counter() - t0)
            preds.append(pred)
        return torch.cat(preds, dim=2), step_times

    generated = seed_latents
    for offset in range(horizon):
        history = generated[:, :, -context_latents:]
        step_actions = actions[:, offset : offset + context_latents + 1]
        if record_timing:
            _sync_device(device)
            t0 = time.perf_counter()
        pred = predict_next_latent(
            loaded,
            history_latents=history,
            step_actions=step_actions,
            ode_steps=ode_steps,
            ode_sampler=ode_sampler,
            autocast_ctx=autocast_ctx,
            rng_seed=base_rng_seed + offset,
            share_noise_across_batch=share_noise_across_batch,
        )
        if record_timing:
            _sync_device(device)
            step_times.append(time.perf_counter() - t0)
        preds.append(pred)
        generated = torch.cat((generated, pred), dim=2)

    return torch.cat(preds, dim=2), step_times


def evaluate_clip(
    *,
    clip_spec: dict[str, Any],
    loaded: LoadedWorldModel,
    env: dict[str, Any],
    latent_dir: Path,
    context_latents: int,
    horizon_latents: int,
    horizons: tuple[int, ...],
    ode_steps: int,
    ode_sampler: str,
    device: torch.device,
    autocast_ctx,
    cf_horizon: int,
    run_counterfactual: bool,
    check_action_alignment: bool,
    alignment_horizon: int,
    tf_anchor_stride: int,
    seed: int,
    strip_dir: Path | None = None,
    cfg_scale: float = 1.0,
    history_timestep: float = 0.0,
    ram_cache_latents: int | None = None,
) -> dict[str, Any]:
    """Run full error attribution for one clip in the fixed suite."""
    episode = str(clip_spec["episode"])
    temporal_stride = int(env["temporal_stride"])
    rollout_start_frame = int(clip_spec["rollout_start_frame"])
    rollout_start_lat = rollout_start_frame // temporal_stride
    seed_start_lat = rollout_start_lat - context_latents
    if seed_start_lat < 1:
        raise ValueError(
            f"Clip {clip_spec['clip_id']} ({episode}) has rollout_start_lat={rollout_start_lat}, "
            f"which is too early for context_latents={context_latents} (need >= {context_latents + 1})."
        )

    lat_path = latent_dir / episode
    norm_path = Path(env["norm_dir"]) / episode
    latent_norm: LatentNormalization | None = env["latent_norm"]
    vae: torch.nn.Module = env["vae"]
    palette_rgb: np.ndarray = env["palette_rgb"]
    target_shape = (int(env["frame_height"]), int(env["frame_width"]))

    with np.load(lat_path, mmap_mode="r") as lat_npz:
        all_latents = lat_npz["latents"]  # (C, T, H, W)
        all_actions = lat_npz["actions"]  # (T, action_frame_count)
        total_lat = int(all_latents.shape[1])
        end_lat = rollout_start_lat + horizon_latents
        if end_lat + 1 > total_lat:
            raise ValueError(
                f"Episode {episode} has {total_lat} latents, need at least {end_lat + 1}"
            )
        seed_np = np.asarray(all_latents[:, seed_start_lat:rollout_start_lat], dtype=np.float32)
        gt_fut_np = np.asarray(all_latents[:, rollout_start_lat:end_lat], dtype=np.float32)
        actions_window_np = np.asarray(all_actions[seed_start_lat:end_lat], dtype=np.int64)
        # Keep a +/-1 padded action slice for alignment checks
        actions_padded_np = np.asarray(
            slice_shifted_actions(all_actions, seed_start=seed_start_lat - 1, length=(end_lat - seed_start_lat + 2), shift=0),
            dtype=np.int64,
        )

    horizon_frames = horizon_latents * temporal_stride
    frame_start = rollout_start_lat * temporal_stride
    frame_end = frame_start + horizon_frames
    with np.load(norm_path, mmap_mode="r") as norm_npz:
        frames_arr = norm_npz["frames"]
        gt_frames = np.asarray(frames_arr[frame_start:frame_end], dtype=np.uint8)
        prev_gt_frame = np.asarray(frames_arr[max(0, frame_start - 1)], dtype=np.uint8)

    sprite_mask = _load_sprite_mask_slice(
        Path(env["norm_dir"]),
        episode,
        frame_start,
        frame_end,
        target_shape,
    )

    seed_lat_raw = torch.from_numpy(seed_np).unsqueeze(0).to(device)
    gt_fut_raw = torch.from_numpy(gt_fut_np).unsqueeze(0).to(device)
    seed_lat = latent_norm.normalize(seed_lat_raw) if latent_norm is not None else seed_lat_raw
    gt_fut = latent_norm.normalize(gt_fut_raw) if latent_norm is not None else gt_fut_raw
    actions_t = torch.from_numpy(actions_window_np).unsqueeze(0).to(device)

    # Optional live RAM inputs (real seed RAM only; future RAM is rolled out open-loop!)
    seed_ram_plus1_t: torch.Tensor | None = None
    seed_ram_actions_plus1_t: torch.Tensor | None = None
    full_gt_ram_tokens_t: torch.Tensor | None = None
    full_gt_raw_ram_t: torch.Tensor | None = None
    if loaded.architecture == "video_ram_joint":
        ram_src_dir = loaded.ram_data_dir if loaded.ram_data_dir is not None else Path(env["norm_dir"])
        ram_ep_path = ram_src_dir / episode
        with np.load(ram_ep_path, mmap_mode="r") as ram_npz:
            ram_full_slice = np.asarray(
                ram_npz["ram"][(seed_start_lat - 1) * temporal_stride : end_lat * temporal_stride : temporal_stride],
                dtype=np.uint8,
            )
        full_gt_raw_ram_t = torch.from_numpy(ram_full_slice).unsqueeze(0).to(device)
        seed_ram_plus1_t = full_gt_raw_ram_t[:, : context_latents + 1].contiguous()
    elif loaded.ram_world_model is not None:
        ram_src_dir = loaded.ram_data_dir if loaded.ram_data_dir is not None else Path(env["norm_dir"])
        ram_ep_path = ram_src_dir / episode
        # Include up to ram_context_frames of extra pre-seed history so early seed frames
        # have full causal RAM context matching encode_ram_tokens.py (still strictly < rollout_start).
        ram_warmup_start_lat = max(0, seed_start_lat - 1 - loaded.ram_context_frames)
        warmup_extra = (seed_start_lat - 1) - ram_warmup_start_lat
        with np.load(ram_ep_path, mmap_mode="r") as ram_npz:
            ram_full_slice = np.asarray(
                ram_npz["ram"][ram_warmup_start_lat * temporal_stride : end_lat * temporal_stride : temporal_stride],
                dtype=np.uint8,
            )
            act_full_slice = np.asarray(
                ram_npz["actions"][ram_warmup_start_lat * temporal_stride : end_lat * temporal_stride : temporal_stride],
                dtype=np.int64,
            )
        ram_full_t = torch.from_numpy(ram_full_slice).unsqueeze(0).to(device)
        act_full_t = torch.from_numpy(act_full_slice).unsqueeze(0).to(device)
        seed_end_in_full = warmup_extra + context_latents + 1
        seed_ram_plus1_t = ram_full_t[:, :seed_end_in_full].contiguous()
        seed_ram_actions_plus1_t = act_full_t[:, :seed_end_in_full].contiguous()
        # Teacher-forced 1-step anchors only (never used in open-loop rollout!)
        full_gt_ram_tokens_t, _ = _compute_seed_ram_tokens_and_cache(
            loaded.ram_world_model,
            seed_ram_plus1=ram_full_t,
            seed_actions_plus1=act_full_t,
            max_cache_frames=loaded.ram_context_frames,
            autocast_ctx=autocast_ctx,
            keep_last=context_latents + horizon_latents,
        )

    # Prime streaming VAE decoder state ONCE on seed context and reuse snapshots.
    primed_vae_state = prime_vae_decoder_state(
        vae,
        seed_lat_raw,
        autocast_ctx=autocast_ctx,
    )

    # 1) VAE Oracle baseline (chunked decode GT future latents -> compare to GT frames)
    oracle_indices, oracle_ce_map, _ = decode_future_latents_chunked(
        vae,
        seed_latents_denorm=seed_lat_raw,
        future_latents_denorm=gt_fut_raw,
        primed_state=primed_vae_state,
        autocast_ctx=autocast_ctx,
        gt_indices=gt_frames,
        temporal_stride=temporal_stride,
        device=device,
    )
    oracle_metrics = compute_frame_attribution_metrics(
        pred_indices=oracle_indices,
        gt_indices=gt_frames,
        prev_gt_frame=prev_gt_frame,
        sprite_mask=sprite_mask,
        ce_map=oracle_ce_map,
    )

    # 2) Multi-step open-loop autoregressive rollout (timed step-by-step)
    rollout_pred, wm_step_times = _run_open_loop_rollout(
        loaded,
        seed_latents=seed_lat,
        actions=actions_t,
        horizon=horizon_latents,
        ode_steps=ode_steps,
        ode_sampler=ode_sampler,
        autocast_ctx=autocast_ctx,
        device=device,
        base_rng_seed=seed,
        record_timing=True,
        seed_ram_plus1=seed_ram_plus1_t,
        seed_ram_actions_plus1=seed_ram_actions_plus1_t,
        cfg_scale=cfg_scale,
        history_timestep=history_timestep,
        ram_cache_latents=ram_cache_latents,
    )
    rollout_pred_raw = latent_norm.denormalize(rollout_pred) if latent_norm is not None else rollout_pred
    rollout_indices, rollout_ce_map, vae_step_times = decode_future_latents_chunked(
        vae,
        seed_latents_denorm=seed_lat_raw,
        future_latents_denorm=rollout_pred_raw,
        primed_state=primed_vae_state,
        autocast_ctx=autocast_ctx,
        gt_indices=gt_frames,
        temporal_stride=temporal_stride,
        step_by_step_timing=True,
        device=device,
    )
    rollout_latent_metrics = compute_latent_step_metrics(
        pred_latents=rollout_pred,
        gt_latents=gt_fut,
        last_seed_latent=seed_lat[:, :, -1:],
    )
    rollout_frame_metrics = compute_frame_attribution_metrics(
        pred_indices=rollout_indices,
        gt_indices=gt_frames,
        prev_gt_frame=prev_gt_frame,
        sprite_mask=sprite_mask,
        oracle_indices=oracle_indices,
        ce_map=rollout_ce_map,
    )

    # 3) Teacher-forced 1-step predictions sampled across the clip
    full_gt_lat = torch.cat((seed_lat, gt_fut), dim=2)
    tf_offsets = list(range(0, horizon_latents, max(1, tf_anchor_stride)))
    tf_mses: list[float] = []
    tf_maes: list[float] = []
    tf_copy_mses: list[float] = []
    tf_delta_cos: list[float] = []
    for off in tf_offsets:
        if off == 0:
            # Reuse step 0 of open-loop rollout (identical GT history!)
            p1 = rollout_pred[:, :, 0:1]
        else:
            hist = full_gt_lat[:, :, off : off + context_latents]
            act = actions_t[:, off : off + context_latents + 1]
            tf_ram = (
                full_gt_ram_tokens_t[:, off : off + context_latents + 1]
                if full_gt_ram_tokens_t is not None
                else None
            )
            tf_raw_ram = (
                full_gt_raw_ram_t[:, off : off + context_latents + 1]
                if full_gt_raw_ram_t is not None
                else None
            )
            p1 = predict_next_latent(
                loaded,
                history_latents=hist,
                step_actions=act,
                ode_steps=ode_steps,
                ode_sampler=ode_sampler,
                autocast_ctx=autocast_ctx,
                rng_seed=seed + 10000 + off,
                ram_tokens=tf_ram,
                seed_ram_plus1=tf_raw_ram,
                cfg_scale=cfg_scale,
                history_timestep=history_timestep,
                ram_cache_latents=ram_cache_latents,
            )
        m1 = compute_latent_step_metrics(
            pred_latents=p1,
            gt_latents=gt_fut[:, :, off : off + 1],
            last_seed_latent=full_gt_lat[:, :, off + context_latents - 1 : off + context_latents],
        )
        tf_mses.append(m1["latent_mse"][0])
        tf_maes.append(m1["latent_mae"][0])
        tf_copy_mses.append(m1["copy_baseline_mse"][0])
        tf_delta_cos.append(m1["delta_cosine"][0])

    tf_mean_mse = float(np.mean(tf_mses))
    tf_mean_copy = float(np.mean(tf_copy_mses))
    tf_summary = {
        "num_anchors": len(tf_offsets),
        "latent_mse": tf_mean_mse,
        "latent_mae": float(np.mean(tf_maes)),
        "copy_baseline_mse": tf_mean_copy,
        "skill_vs_copy": 1.0 - (tf_mean_mse / tf_mean_copy) if tf_mean_copy > 1e-8 else 0.0,
        "delta_cosine": float(np.mean(tf_delta_cos)),
        "step1_acc_all": rollout_frame_metrics["acc_all"][0],
        "step1_acc_sprite": rollout_frame_metrics["acc_sprite"][0],
        "step1_acc_bg": rollout_frame_metrics["acc_bg"][0],
        "step1_oracle_agree_all": rollout_frame_metrics["oracle_agree_all"][0],
        "step1_oracle_agree_sprite": rollout_frame_metrics["oracle_agree_sprite"][0],
    }

    # 4) Counterfactual action sensitivity probe (batched across all counterfactual actions)
    cf_result: dict[str, Any] | None = None
    cf_frames_by_label: dict[str, np.ndarray] = {}
    if run_counterfactual and cf_horizon >= 1:
        cf_h = min(cf_horizon, horizon_latents)
        byte_to_idx = {v: i for i, v in enumerate(loaded.action_values)}
        noop_idx = int(byte_to_idx.get(0, 0))

        cf_latents: dict[str, torch.Tensor] = {"gt": rollout_pred[:, :, :cf_h]}
        cf_frames_by_label["gt"] = rollout_indices[: cf_h * temporal_stride]

        cf_labels = list(DEFAULT_COUNTERFACTUAL_ACTIONS)
        cf_action_rows = []
        for label in cf_labels:
            byte_val = MESEN_ACTION_BYTES[label]
            act_idx = int(byte_to_idx.get(byte_val, noop_idx))
            row = actions_t[:, : context_latents + cf_h].clone()
            row[:, context_latents:] = act_idx
            cf_action_rows.append(row)
        cf_actions_batch = torch.cat(cf_action_rows, dim=0)
        cf_seed_batch = seed_lat.expand(len(cf_labels), -1, -1, -1, -1).contiguous()
        cf_seed_ram = (
            seed_ram_plus1_t.expand(len(cf_labels), -1, -1).contiguous()
            if seed_ram_plus1_t is not None
            else None
        )
        cf_seed_ram_act = (
            seed_ram_actions_plus1_t.expand(len(cf_labels), -1).contiguous()
            if seed_ram_actions_plus1_t is not None
            else None
        )

        cf_pred_batch, _ = _run_open_loop_rollout(
            loaded,
            seed_latents=cf_seed_batch,
            actions=cf_actions_batch,
            horizon=cf_h,
            ode_steps=ode_steps,
            ode_sampler=ode_sampler,
            autocast_ctx=autocast_ctx,
            device=device,
            base_rng_seed=seed,  # SAME noise trajectory as GT for clean counterfactual contrast!
            record_timing=False,
            share_noise_across_batch=True,
            seed_ram_plus1=cf_seed_ram,
            seed_ram_actions_plus1=cf_seed_ram_act,
            cfg_scale=cfg_scale,
            history_timestep=history_timestep,
            ram_cache_latents=ram_cache_latents,
        )
        cf_raw_batch = latent_norm.denormalize(cf_pred_batch) if latent_norm is not None else cf_pred_batch
        cf_logits_batch, _ = decode_future_latents(
            vae,
            seed_latents_denorm=seed_lat_raw,
            future_latents_denorm=cf_raw_batch,
            primed_state=primed_vae_state,
            autocast_ctx=autocast_ctx,
            temporal_stride=temporal_stride,
            device=device,
        )
        cf_indices_batch = cf_logits_batch.argmax(dim=1).cpu().numpy().astype(np.uint8)
        for idx, label in enumerate(cf_labels):
            cf_latents[label] = cf_pred_batch[idx : idx + 1]
            cf_frames_by_label[label] = cf_indices_batch[idx]

        gt_cf_target = gt_fut[:, :, :cf_h]
        gt_mse_cf = float(torch.mean((cf_latents["gt"] - gt_cf_target) ** 2).item())
        noop_mse_cf = float(torch.mean((cf_latents["noop"] - gt_cf_target) ** 2).item())
        gt_actions_future = actions_window_np[context_latents : context_latents + cf_h]
        has_non_noop_gt = bool(np.any(gt_actions_future != noop_idx))

        cf_sm = sprite_mask[: cf_h * temporal_stride] if sprite_mask is not None else None

        def _pair_divergence(a: str, b: str) -> dict[str, float | None]:
            lat_rms = float(torch.sqrt(torch.mean((cf_latents[a] - cf_latents[b]) ** 2)).item())
            diff = (cf_frames_by_label[a] != cf_frames_by_label[b]).astype(np.float32)
            return {
                "latent_rms": lat_rms,
                "pixel_diff_all": _safe_mean(diff),
                "pixel_diff_sprite": _safe_mean(diff, cf_sm) if cf_sm is not None else None,
                "pixel_diff_bg": _safe_mean(diff, ~cf_sm) if cf_sm is not None else None,
            }

        cf_result = {
            "horizon": cf_h,
            "has_non_noop_gt": has_non_noop_gt,
            "gt_rollout_mse": gt_mse_cf,
            "noop_rollout_mse": noop_mse_cf,
            "gt_vs_noop_mse_gain": noop_mse_cf - gt_mse_cf,
            "gt_beats_noop": bool(gt_mse_cf < noop_mse_cf) if has_non_noop_gt else None,
            "right_vs_noop": _pair_divergence("right", "noop"),
            "right_vs_left": _pair_divergence("right", "left"),
            "right_jump_vs_right": _pair_divergence("right_jump", "right"),
        }

    # 5) Action temporal alignment check (shift -1, 0, +1; batch -1 & +1 together)
    alignment_result: dict[str, Any] | None = None
    if check_action_alignment and alignment_horizon >= 1:
        al_h = min(alignment_horizon, horizon_latents)
        win_len = context_latents + al_h
        # actions_padded_np starts at seed_start_lat - 1, so:
        # shift=-1 -> slice [0 : win_len]   (action[t-1] predicts latent[t])
        # shift= 0 -> slice [1 : 1+win_len] (action[t]   predicts latent[t])
        # shift=+1 -> slice [2 : 2+win_len] (action[t+1] predicts latent[t])
        future_acts_0 = actions_padded_np[1 + context_latents : 1 + win_len]
        has_action_transition = bool(
            al_h > 1 and np.any(future_acts_0[1:] != future_acts_0[:-1])
        ) or bool(np.any(future_acts_0 != actions_padded_np[context_latents : context_latents + 1]))

        act_neg = torch.from_numpy(actions_padded_np[0:win_len]).unsqueeze(0).to(device)
        act_pos = torch.from_numpy(actions_padded_np[2 : 2 + win_len]).unsqueeze(0).to(device)
        al_actions_batch = torch.cat((act_neg, act_pos), dim=0)
        al_seed_batch = seed_lat.expand(2, -1, -1, -1, -1).contiguous()
        al_seed_ram = (
            seed_ram_plus1_t.expand(2, -1, -1).contiguous()
            if seed_ram_plus1_t is not None
            else None
        )
        al_seed_ram_act = (
            seed_ram_actions_plus1_t.expand(2, -1).contiguous()
            if seed_ram_actions_plus1_t is not None
            else None
        )
        al_pred_batch, _ = _run_open_loop_rollout(
            loaded,
            seed_latents=al_seed_batch,
            actions=al_actions_batch,
            horizon=al_h,
            ode_steps=ode_steps,
            ode_sampler=ode_sampler,
            autocast_ctx=autocast_ctx,
            device=device,
            base_rng_seed=seed,
            record_timing=False,
            share_noise_across_batch=True,
            seed_ram_plus1=al_seed_ram,
            seed_ram_actions_plus1=al_seed_ram_act,
            cfg_scale=cfg_scale,
            history_timestep=history_timestep,
            ram_cache_latents=ram_cache_latents,
        )
        gt_al = gt_fut[:, :, :al_h]
        shift_mses = {
            "-1": float(torch.mean((al_pred_batch[0:1] - gt_al) ** 2).item()),
            "0": float(torch.mean((rollout_pred[:, :, :al_h] - gt_al) ** 2).item()),
            "1": float(torch.mean((al_pred_batch[1:2] - gt_al) ** 2).item()),
        }

        best_shift = min((-1, 0, 1), key=lambda s: shift_mses[str(s)])
        alignment_result = {
            "horizon": al_h,
            "has_action_transition": has_action_transition,
            "mse_by_shift": shift_mses,
            "best_shift": best_shift,
        }

    # Optional visual strips
    if strip_dir is not None:
        clip_id = str(clip_spec["clip_id"])
        save_rollout_attribution_strip(
            strip_dir / f"{clip_id}_rollout.png",
            gt_frames=gt_frames,
            oracle_frames=oracle_indices,
            rollout_frames=rollout_indices,
            sprite_mask=sprite_mask,
            palette_rgb=palette_rgb,
            horizons=tuple(h * temporal_stride for h in horizons),
        )
        if cf_frames_by_label:
            ordered = {k: cf_frames_by_label[k] for k in ("noop", "left", "right", "right_jump", "gt") if k in cf_frames_by_label}
            save_counterfactual_strip(
                strip_dir / f"{clip_id}_counterfactual.png",
                frames_by_label=ordered,
                palette_rgb=palette_rgb,
                step_index=-1,
            )

    # Summarize per-horizon metrics for this clip
    horizon_summary: dict[str, dict[str, float | None]] = {}
    mse_step1 = rollout_latent_metrics["latent_mse"][0]
    for h in horizons:
        if h > horizon_latents:
            continue
        l_idx = h - 1
        f_idx = min(h * temporal_stride - 1, horizon_frames - 1)
        mse_h = rollout_latent_metrics["latent_mse"][l_idx]
        ora_all = oracle_metrics["acc_all"][f_idx]
        wm_all = rollout_frame_metrics["acc_all"][f_idx]
        ora_sp = oracle_metrics["acc_sprite"][f_idx]
        wm_sp = rollout_frame_metrics["acc_sprite"][f_idx]
        attr_all = decompose_pixel_error(vae_oracle_acc=ora_all, wm_rollout_acc=wm_all)
        attr_sp = decompose_pixel_error(vae_oracle_acc=ora_sp, wm_rollout_acc=wm_sp)

        horizon_summary[str(h)] = {
            "latent_mse": mse_h,
            "latent_mae": rollout_latent_metrics["latent_mae"][l_idx],
            "copy_baseline_mse": rollout_latent_metrics["copy_baseline_mse"][l_idx],
            "skill_vs_copy": rollout_latent_metrics["skill_vs_copy"][l_idx],
            "norm_ratio": rollout_latent_metrics["norm_ratio"][l_idx],
            "drift_ratio": mse_h / max(mse_step1, 1e-8),
            "vae_oracle_acc_all": ora_all,
            "vae_oracle_acc_sprite": ora_sp,
            "rollout_acc_all": wm_all,
            "rollout_acc_sprite": wm_sp,
            "rollout_acc_bg": rollout_frame_metrics["acc_bg"][f_idx],
            "rollout_acc_changed": rollout_frame_metrics["acc_changed"][f_idx],
            "oracle_agree_all": rollout_frame_metrics["oracle_agree_all"][f_idx],
            "oracle_agree_sprite": rollout_frame_metrics["oracle_agree_sprite"][f_idx],
            "vae_error_all": attr_all["vae_error"],
            "dynamics_excess_error_all": attr_all["dynamics_excess_error"],
            "dynamics_share_all": attr_all["dynamics_share"],
            "vae_error_sprite": attr_sp["vae_error"],
            "dynamics_excess_error_sprite": attr_sp["dynamics_excess_error"],
            "dynamics_share_sprite": attr_sp["dynamics_share"],
        }

    return {
        "clip_id": clip_spec["clip_id"],
        "episode": episode,
        "regime": clip_spec.get("regime", "unknown"),
        "rollout_start_frame": rollout_start_frame,
        "rollout_start_latent": rollout_start_lat,
        "has_sprite_mask": sprite_mask is not None,
        "vae_oracle": {
            "mean_acc_all": _mean_non_null(oracle_metrics["acc_all"]),
            "mean_acc_sprite": _mean_non_null(oracle_metrics["acc_sprite"]),
            "mean_acc_bg": _mean_non_null(oracle_metrics["acc_bg"]),
            "mean_acc_changed": _mean_non_null(oracle_metrics["acc_changed"]),
            "mean_ce_all": _mean_non_null(oracle_metrics["ce_all"]),
            "mean_ce_sprite": _mean_non_null(oracle_metrics["ce_sprite"]),
        },
        "teacher_forced_1step": tf_summary,
        "rollout_mean": {
            "latent_mse": float(np.mean(rollout_latent_metrics["latent_mse"])),
            "latent_mae": float(np.mean(rollout_latent_metrics["latent_mae"])),
            "copy_baseline_mse": float(np.mean(rollout_latent_metrics["copy_baseline_mse"])),
            "norm_ratio": float(np.mean(rollout_latent_metrics["norm_ratio"])),
            "acc_all": _mean_non_null(rollout_frame_metrics["acc_all"]),
            "acc_sprite": _mean_non_null(rollout_frame_metrics["acc_sprite"]),
            "acc_bg": _mean_non_null(rollout_frame_metrics["acc_bg"]),
            "acc_changed": _mean_non_null(rollout_frame_metrics["acc_changed"]),
            "oracle_agree_all": _mean_non_null(rollout_frame_metrics["oracle_agree_all"]),
            "oracle_agree_sprite": _mean_non_null(rollout_frame_metrics["oracle_agree_sprite"]),
        },
        "horizons": horizon_summary,
        "counterfactual": cf_result,
        "action_alignment": alignment_result,
        "timing": {
            "wm_step_ms": 1000.0 * float(np.mean(wm_step_times)) if wm_step_times else 0.0,
            "vae_decode_step_ms": 1000.0 * float(np.mean(vae_step_times)) if vae_step_times else 0.0,
            "num_steps": len(wm_step_times),
        },
    }


def aggregate_suite_results(
    *,
    clip_results: list[dict[str, Any]],
    horizons: tuple[int, ...],
    temporal_stride: int,
) -> dict[str, Any]:
    """Aggregate per-clip metrics into a clean summary report."""
    if not clip_results:
        raise ValueError("clip_results cannot be empty")

    vae_oracle = {
        k: _mean_non_null([c["vae_oracle"][k] for c in clip_results])
        for k in ("mean_acc_all", "mean_acc_sprite", "mean_acc_bg", "mean_acc_changed", "mean_ce_all", "mean_ce_sprite")
    }

    tf_keys = (
        "latent_mse",
        "latent_mae",
        "copy_baseline_mse",
        "delta_cosine",
        "step1_acc_all",
        "step1_acc_sprite",
        "step1_acc_bg",
        "step1_oracle_agree_all",
        "step1_oracle_agree_sprite",
    )
    teacher_forced = {
        k: _mean_non_null([c["teacher_forced_1step"][k] for c in clip_results])
        for k in tf_keys
    }
    if teacher_forced["latent_mse"] is not None and teacher_forced["copy_baseline_mse"]:
        teacher_forced["skill_vs_copy"] = 1.0 - (
            teacher_forced["latent_mse"] / teacher_forced["copy_baseline_mse"]
        )
    else:
        teacher_forced["skill_vs_copy"] = None

    rollout_mean = {
        k: _mean_non_null([c["rollout_mean"][k] for c in clip_results])
        for k in (
            "latent_mse",
            "latent_mae",
            "copy_baseline_mse",
            "norm_ratio",
            "acc_all",
            "acc_sprite",
            "acc_bg",
            "acc_changed",
            "oracle_agree_all",
            "oracle_agree_sprite",
        )
    }
    mean_attr_all = decompose_pixel_error(
        vae_oracle_acc=vae_oracle["mean_acc_all"],
        wm_rollout_acc=rollout_mean["acc_all"],
    )
    mean_attr_sp = decompose_pixel_error(
        vae_oracle_acc=vae_oracle["mean_acc_sprite"],
        wm_rollout_acc=rollout_mean["acc_sprite"],
    )
    rollout_mean["vae_error_all"] = mean_attr_all["vae_error"]
    rollout_mean["dynamics_excess_error_all"] = mean_attr_all["dynamics_excess_error"]
    rollout_mean["dynamics_share_all"] = mean_attr_all["dynamics_share"]
    rollout_mean["vae_error_sprite"] = mean_attr_sp["vae_error"]
    rollout_mean["dynamics_excess_error_sprite"] = mean_attr_sp["dynamics_excess_error"]
    rollout_mean["dynamics_share_sprite"] = mean_attr_sp["dynamics_share"]

    horizons_agg: dict[str, dict[str, float | None]] = {}
    for h in horizons:
        hk = str(h)
        present = [c["horizons"][hk] for c in clip_results if hk in c["horizons"]]
        if not present:
            continue
        agg_h: dict[str, float | None] = {}
        for key in present[0].keys():
            agg_h[key] = _mean_non_null([entry[key] for entry in present])
        # Compute ratio-of-means skill and attribution cleanly at the aggregate level
        if agg_h.get("latent_mse") is not None and agg_h.get("copy_baseline_mse"):
            agg_h["skill_vs_copy"] = 1.0 - (
                float(agg_h["latent_mse"]) / float(agg_h["copy_baseline_mse"])
            )
        attr_a = decompose_pixel_error(
            vae_oracle_acc=agg_h.get("vae_oracle_acc_all"),
            wm_rollout_acc=agg_h.get("rollout_acc_all"),
        )
        attr_s = decompose_pixel_error(
            vae_oracle_acc=agg_h.get("vae_oracle_acc_sprite"),
            wm_rollout_acc=agg_h.get("rollout_acc_sprite"),
        )
        agg_h["vae_error_all"] = attr_a["vae_error"]
        agg_h["dynamics_excess_error_all"] = attr_a["dynamics_excess_error"]
        agg_h["dynamics_share_all"] = attr_a["dynamics_share"]
        agg_h["vae_error_sprite"] = attr_s["vae_error"]
        agg_h["dynamics_excess_error_sprite"] = attr_s["dynamics_excess_error"]
        agg_h["dynamics_share_sprite"] = attr_s["dynamics_share"]
        horizons_agg[hk] = agg_h

    # Aggregate counterfactual action controllability
    cf_entries = [c["counterfactual"] for c in clip_results if c.get("counterfactual") is not None]
    cf_agg: dict[str, Any] | None = None
    if cf_entries:
        active_cf = [e for e in cf_entries if e["has_non_noop_gt"]]
        beats = [1.0 if e["gt_beats_noop"] else 0.0 for e in active_cf if e["gt_beats_noop"] is not None]

        def _agg_pair(pair_key: str) -> dict[str, float | None]:
            return {
                sub: _mean_non_null([e[pair_key][sub] for e in cf_entries])
                for sub in ("latent_rms", "pixel_diff_all", "pixel_diff_sprite", "pixel_diff_bg")
            }

        cf_agg = {
            "horizon": cf_entries[0]["horizon"],
            "num_clips": len(cf_entries),
            "num_non_noop_clips": len(active_cf),
            "gt_rollout_mse": _mean_non_null([e["gt_rollout_mse"] for e in active_cf]),
            "noop_rollout_mse": _mean_non_null([e["noop_rollout_mse"] for e in active_cf]),
            "gt_vs_noop_mse_gain": _mean_non_null([e["gt_vs_noop_mse_gain"] for e in active_cf]),
            "gt_beats_noop_rate": _mean_non_null(beats),
            "right_vs_noop": _agg_pair("right_vs_noop"),
            "right_vs_left": _agg_pair("right_vs_left"),
            "right_jump_vs_right": _agg_pair("right_jump_vs_right"),
        }

    # Aggregate action temporal alignment diagnostic
    al_entries = [c["action_alignment"] for c in clip_results if c.get("action_alignment") is not None]
    al_agg: dict[str, Any] | None = None
    if al_entries:
        transition_entries = [e for e in al_entries if e["has_action_transition"]]
        pool = transition_entries if transition_entries else al_entries
        mean_by_shift = {
            str(s): _mean_non_null([e["mse_by_shift"][str(s)] for e in pool])
            for s in (-1, 0, 1)
        }
        best_overall = min(
            (-1, 0, 1),
            key=lambda s: float(mean_by_shift[str(s)]) if mean_by_shift[str(s)] is not None else float("inf"),
        )
        al_agg = {
            "horizon": al_entries[0]["horizon"],
            "num_clips_with_transitions": len(transition_entries),
            "mse_by_shift": mean_by_shift,
            "best_shift": best_overall,
            "shift0_win_rate": _mean_non_null([1.0 if e["best_shift"] == 0 else 0.0 for e in pool]),
        }

    # Aggregate timing (skip first clip if warmup was done separately, otherwise mean all)
    wm_ms = _mean_non_null([c["timing"]["wm_step_ms"] for c in clip_results]) or 0.0
    vae_ms = _mean_non_null([c["timing"]["vae_decode_step_ms"] for c in clip_results]) or 0.0
    total_ms = wm_ms + vae_ms
    fps = (1000.0 * temporal_stride / total_ms) if total_ms > 0.0 else 0.0
    timing_agg = {
        "wm_step_ms": wm_ms,
        "vae_decode_step_ms": vae_ms,
        "total_step_ms": total_ms,
        "fps": fps,
        "wm_share_pct": (100.0 * wm_ms / total_ms) if total_ms > 0.0 else 0.0,
        "vae_share_pct": (100.0 * vae_ms / total_ms) if total_ms > 0.0 else 0.0,
    }

    return {
        "vae_oracle": vae_oracle,
        "teacher_forced_1step": teacher_forced,
        "rollout_mean": rollout_mean,
        "horizons": horizons_agg,
        "counterfactual": cf_agg,
        "action_alignment": al_agg,
        "timing": timing_agg,
    }
