#!/usr/bin/env python3
"""Play NES through a latent world model, seeded from the latent dataset.

A random episode (or a specific one) is loaded from the latent dataset.
The first ``context_latents`` frames are used as context, then the world model
takes over — predicting the next frame autoregressively from your controller
input.  No emulator or ROM required.

Usage examples:
    python scripts/eval/play_world_model.py --dit-checkpoint checkpoints/video_latent_dit_20260412_201206
    python scripts/eval/play_world_model.py --world-model-checkpoint checkpoints/video_world_model_20260525_220000
    python scripts/eval/play_world_model.py --dit-checkpoint checkpoints/video_latent_dit_20260412_201206 --ode-steps 4
    python scripts/eval/play_world_model.py --dit-checkpoint checkpoints/video_latent_dit_20260412_201206 --episode 0 --start 100
    python scripts/eval/play_world_model.py --dit-checkpoint checkpoints/video_latent_dit_20260412_201206 --record-gif run.gif
"""
from __future__ import annotations

import argparse
from collections import deque
from contextlib import contextmanager
import math
import queue
import random
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pygame
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
project_root_str = str(PROJECT_ROOT)
if project_root_str not in sys.path:
    sys.path.insert(0, project_root_str)

from src.eval.world_model_rollout import (
    _compute_seed_ram_tokens_and_cache,
    _load_paired_ram_world_model,
)
from src.models.latent_utils import (
    FLOW_SAMPLERS,
    LatentNormalization,
    denoise_future_segment,
    is_readable as _is_readable,
    load_json as _load_json,
    load_latent_normalization,
    load_latent_stats_path,
    load_video_vae,
)
from src.models.video_dit import VideoLatentDiTDiffusers
from src.models.video_dit_decoder_only import VideoLatentDiTDecoderOnly
from src.models.video_dit_unified import VideoLatentDiTUnified
from src.models.video_ram_joint import VideoRamJointWorldModel
from src.models.video_vae import VideoVAE
from src.models.video_world_model import (
    VideoLatentCausalARWorldModel,
    VideoLatentDeterministicWorldModel,
    VideoLatentDeterministicWorldModelCached,
    VideoLatentDeterministicWorldModelDecoderOnly,
)
from src.path_utils import resolve_workspace_path
from src.data.video_frames import CANONICAL_FRAME_HEIGHT, CANONICAL_FRAME_WIDTH

from scripts.eval.play_nes import GamepadController, BUTTON_BITS

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# play_nes.py byte layout:   A=0, B=1, SELECT=2, START=3, UP=4, DOWN=5, LEFT=6, RIGHT=7
# Mesen DataCollector layout: UP=0, DOWN=1, LEFT=2, RIGHT=3, START=4, SELECT=5, B=6, A=7
# The model was trained on Mesen-format bytes; GamepadController returns play_nes bytes.
_MESEN_BITS = {'UP': 0, 'DOWN': 1, 'LEFT': 2, 'RIGHT': 3, 'START': 4, 'SELECT': 5, 'B': 6, 'A': 7}

# Build a 256-entry lookup table: play_nes byte -> Mesen byte
_PLAYNES_TO_MESEN = np.zeros(256, dtype=np.uint8)
for _i in range(256):
    _m = 0
    for _name, _pbit in BUTTON_BITS.items():
        if _i & (1 << _pbit):
            _m |= (1 << _MESEN_BITS[_name])
    _PLAYNES_TO_MESEN[_i] = _m
DEFAULT_SCALE = 6
DEFAULT_ODE_STEPS = 8
DEFAULT_ODE_SAMPLER = "euler"
DEFAULT_RECORD_FPS = 20
GENERATIVE_FPS = 60
DEFAULT_DECODE_STREAM_CHUNK_LATENTS = 16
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


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Play NES through a latent world model.")
    parser.add_argument(
        "--dit-checkpoint",
        "--world-model-checkpoint",
        dest="dit_checkpoint",
        type=str,
        required=True,
        help="Path to a world-model checkpoint directory or .pt file.",
    )
    parser.add_argument("--best", action="store_true",
                        help="Prefer best/ over latest/ when resolving checkpoint directory")
    parser.add_argument("--data-dir", type=str, default=None,
                        help="Latent data directory (default: data/latents)")
    parser.add_argument("--scale", type=int, default=DEFAULT_SCALE,
                        help=f"Display scale factor (default: {DEFAULT_SCALE})")
    parser.add_argument("--ode-steps", type=int, default=DEFAULT_ODE_STEPS,
                        help=f"ODE integration steps for denoising (default: {DEFAULT_ODE_STEPS})")
    parser.add_argument(
        "--ode-sampler",
        type=str,
        choices=FLOW_SAMPLERS,
        default=DEFAULT_ODE_SAMPLER,
        help=f"Flow ODE sampler used during denoising (default: {DEFAULT_ODE_SAMPLER})",
    )
    parser.add_argument("--context-latents", type=int, default=None,
                        help="Context window size (default: model max_latents - 1)")
    parser.add_argument("--ram-cache-latents", type=int, default=None,
                        help="Optional asymmetric RAM KV cache window >= context_latents for video_ram_joint")
    parser.add_argument("--cfg-scale", type=float, default=1.0,
                        help="Action CFG scale for models trained with action dropout (default: 1.0 = off)")
    parser.add_argument("--history-timestep", type=float, default=0.0,
                        help="History timestep committed during KV rollout for video_ram_joint (default: 0.0)")
    parser.add_argument("--episode", type=int, default=None,
                        help="Episode index to seed from (default: random)")
    parser.add_argument("--start", type=int, default=0,
                        help="Starting latent index within the episode (default: 0)")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"],
                        help="Execution device (default: auto)")
    parser.add_argument("--record-gif", type=str, default=None,
                        help="Optional output GIF path. Records the rendered window until quit.")
    parser.add_argument("--record-fps", type=int, default=DEFAULT_RECORD_FPS,
                        help=(
                            f"GIF playback FPS in generative time (default: {DEFAULT_RECORD_FPS}). "
                            "Recording is based on 60 generated frames/sec, not wall-clock runtime."
                        ))
    parser.add_argument(
        "--decode-stream-chunk-latents",
        type=int,
        default=DEFAULT_DECODE_STREAM_CHUNK_LATENTS,
        help=(
            "Latent chunk size used to prime streaming VAE decoder state from "
            f"the seed context (default: {DEFAULT_DECODE_STREAM_CHUNK_LATENTS})."
        ),
    )
    parser.add_argument(
        "--no-compile",
        dest="compile",
        action="store_false",
        help="Disable torch.compile for the world model.",
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="Print CUDA-synchronized timing totals for DiT/world-model and VAE/VIT decode stages.",
    )
    parser.add_argument(
        "--profile-report-every",
        type=int,
        default=10,
        help="When profiling, print an intermediate summary every N generated latents (default: 10; 0 disables).",
    )
    parser.add_argument(
        "--profile-headless-latents",
        type=int,
        default=0,
        help="Generate this many latents without opening pygame, then print the profile summary and exit.",
    )
    parser.add_argument(
        "--profile-warmup-latents",
        type=int,
        default=1,
        help="In headless profiling, generate this many latents before resetting timings (default: 1).",
    )
    args = parser.parse_args()
    if args.decode_stream_chunk_latents < 1:
        parser.error("--decode-stream-chunk-latents must be >= 1")
    if args.profile_report_every < 0:
        parser.error("--profile-report-every must be >= 0")
    if args.profile_headless_latents < 0:
        parser.error("--profile-headless-latents must be >= 0")
    if args.profile_warmup_latents < 0:
        parser.error("--profile-warmup-latents must be >= 0")
    if args.profile_headless_latents > 0:
        args.profile = True
    return args


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _resolve_device(choice: str) -> torch.device:
    if choice == "cpu":
        return torch.device("cpu")
    if choice == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("--device cuda requested but CUDA is not available")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _resolve_path(value: str | None, *, config_dir: Path | None = None) -> Path | None:
    return resolve_workspace_path(value, project_root=PROJECT_ROOT, config_dir=config_dir)


def _progress(message: str) -> None:
    print(message, flush=True)


def _resolve_dit_checkpoint(checkpoint: str, *, prefer_best: bool = False) -> Path:
    path = Path(checkpoint).resolve()
    # Direct .pt file
    if path.is_file() and path.suffix == ".pt":
        return path
    # Directory — look for best.pt / latest.pt
    names = ("best.pt", "latest.pt") if prefer_best else ("latest.pt", "best.pt")
    for name in names:
        candidate = path / name
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"No .pt checkpoint found in {path} (looked for best.pt, latest.pt)"
    )


def _compile_world_model(model: VideoWorldModel) -> VideoWorldModel:
    if hasattr(model, "compile_cached_inference"):
        _progress("[compile] Compiling unified joint Video+RAM cached methods with torch.compile() ...")
        model.compile_cached_inference()  # type: ignore[union-attr]
        return model
    if hasattr(model, "encode_history") and hasattr(model, "decode_future"):
        _progress("[compile] Compiling split world-model encode/decode methods with torch.compile() ...")
        object.__setattr__(
            model,
            "encode_history",
            torch.compile(model.encode_history),
        )
        object.__setattr__(
            model,
            "decode_future",
            torch.compile(model.decode_future),
        )
        return model
    if hasattr(model, "encode_history") and hasattr(model, "decode_next"):
        _progress("[compile] Compiling cached world-model encode/decode methods with torch.compile() ...")
        object.__setattr__(
            model,
            "encode_history",
            torch.compile(model.encode_history),
        )
        object.__setattr__(
            model,
            "decode_next",
            torch.compile(model.decode_next),
        )
        if hasattr(model, "decode_next_cached") and hasattr(model, "append_history_cached"):
            object.__setattr__(
                model,
                "decode_next_cached",
                torch.compile(model.decode_next_cached),
            )
            object.__setattr__(
                model,
                "append_history_cached",
                torch.compile(model.append_history_cached),
            )
        return model
    if hasattr(model, "predict_velocity_cached") and hasattr(model, "append_history_cached"):
        _progress("[compile] Compiling decoder-only DiT cached velocity/append methods with torch.compile() ...")
        object.__setattr__(
            model,
            "predict_velocity_cached",
            torch.compile(model.predict_velocity_cached),
        )
        object.__setattr__(
            model,
            "append_history_cached",
            torch.compile(model.append_history_cached),
        )
        return model
    if hasattr(model, "step_cached") and hasattr(model, "init_rolling_cache"):
        _progress("[compile] Compiling causal AR world-model step_cached with torch.compile() ...")
        object.__setattr__(
            model,
            "step_cached",
            torch.compile(model.step_cached),
        )
        return model
    _progress("[compile] Compiling world model with torch.compile() ...")
    return torch.compile(model)


class StageProfiler:
    """Small wall-clock profiler for coarse interactive inference stages."""

    def __init__(self, *, enabled: bool, device: torch.device) -> None:
        self.enabled = bool(enabled)
        self.device = device
        self.totals: dict[str, float] = {}
        self.counts: dict[str, int] = {}

    def _sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @contextmanager
    def measure(self, name: str):
        if not self.enabled:
            yield
            return
        self._sync()
        started = time.perf_counter()
        try:
            yield
        finally:
            self._sync()
            elapsed = time.perf_counter() - started
            self.totals[name] = self.totals.get(name, 0.0) + elapsed
            self.counts[name] = self.counts.get(name, 0) + 1

    def reset(self) -> None:
        self.totals.clear()
        self.counts.clear()

    def print_summary(self, *, title: str = "[profile] Summary") -> None:
        if not self.enabled or not self.totals:
            return
        total = sum(self.totals.values())
        print(title)
        for name, elapsed in sorted(self.totals.items(), key=lambda item: item[1], reverse=True):
            count = self.counts.get(name, 0)
            avg_ms = 1000.0 * elapsed / max(count, 1)
            pct = 100.0 * elapsed / total if total > 0.0 else 0.0
            print(f"  {name:18s} total={elapsed:8.3f}s avg={avg_ms:8.1f}ms count={count:4d} share={pct:5.1f}%")


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def _is_unified_dit_config(model_config: dict) -> bool:
    return "num_layers" in model_config and "num_encoder_layers" not in model_config


def _is_deterministic_world_model_config(model_config: dict) -> bool:
    return "residual_prediction" in model_config


def _is_deterministic_architecture(architecture: str) -> bool:
    return architecture in {
        "deterministic_cached",
        "deterministic_decoder_only",
        "deterministic_causal_ar",
        "deterministic_unified",
    }


def _dit_architecture(model_config: dict) -> str:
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
    return "split"


def _infer_action_frame_count(model_config: dict, model_state: dict) -> int:
    if "action_frame_count" in model_config:
        return int(model_config["action_frame_count"])
    action_dim = int(model_config.get("action_dim", 32))
    action_to_model = model_state.get("action_to_model.weight")
    if isinstance(action_to_model, torch.Tensor) and action_to_model.ndim == 2:
        input_dim = int(action_to_model.shape[1])
        if input_dim > 0 and input_dim % action_dim == 0:
            return max(1, input_dim // action_dim)
    return 1


def _load_dit_state(model: VideoWorldModel, model_state: dict) -> None:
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


def load_dit_model(checkpoint_path: Path, *, device: torch.device) -> tuple[VideoWorldModel, dict, str]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model_config = dict(checkpoint["model_config"])
    model_state = checkpoint["model"]
    model_config["action_frame_count"] = _infer_action_frame_count(model_config, model_state)
    architecture = _dit_architecture(model_config)
    init_config = dict(model_config)
    init_config.pop("architecture", None)
    if architecture == "deterministic_cached":
        model = VideoLatentDeterministicWorldModelCached(**init_config)
        architecture = "deterministic_cached"
    elif architecture == "deterministic_decoder_only":
        model = VideoLatentDeterministicWorldModelDecoderOnly(**init_config)
        architecture = "deterministic_decoder_only"
    elif architecture == "deterministic_causal_ar":
        model = VideoLatentCausalARWorldModel(**init_config)
        architecture = "deterministic_causal_ar"
    elif architecture == "deterministic_unified":
        model = VideoLatentDeterministicWorldModel(**init_config)
        architecture = "deterministic_unified"
    elif architecture in {"deterministic", "deterministic_unsupported"} or architecture.startswith("deterministic_factorized"):
        raise ValueError(
            f"Checkpoint architecture '{architecture}' uses a removed deterministic world model path"
        )
    elif architecture == "dit_decoder_only":
        model = VideoLatentDiTDecoderOnly(**init_config)
        architecture = "dit_decoder_only"
    elif architecture == "video_ram_joint":
        init_config.pop("num_addresses", None)
        values_per_address = checkpoint.get("values_per_address")
        if values_per_address is None:
            ram_dir_fb = PROJECT_ROOT / "data" / "ram"
            if not (ram_dir_fb / "ram_addresses.json").is_file():
                ram_dir_fb = PROJECT_ROOT / "data" / "normalized"
            values_per_address = _load_json(ram_dir_fb / "ram_addresses.json")["values_per_address"]
        model = VideoRamJointWorldModel(values_per_address=values_per_address, **init_config)
        architecture = "video_ram_joint"
    elif architecture == "unified":
        model = VideoLatentDiTUnified(**init_config)
        architecture = "unified"
    else:
        init_config.pop("num_memory_layers", None)
        init_config.pop("history_memory_tokens", None)
        model = VideoLatentDiTDiffusers(**init_config)
        architecture = "encoder-decoder"
    _load_dit_state(model, model_state)
    del checkpoint, model_state
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, model_config, architecture


def _format_dit_summary(model: VideoWorldModel, model_config: dict, architecture: str) -> str:
    if architecture == "deterministic_cached":
        layer_desc = (
            f"layers={model_config['num_encoder_layers']}+{model_config['num_decoder_layers']}, "
            f"residual={bool(model_config.get('residual_prediction', True))}"
        )
    elif architecture in {"deterministic_decoder_only", "deterministic_causal_ar"}:
        layer_desc = (
            f"layers={model_config['num_layers']}, "
            f"residual={bool(model_config.get('residual_prediction', True))}"
        )
    elif architecture == "deterministic_unified":
        layer_desc = (
            f"layers={model_config['num_layers']}, "
            f"residual={bool(model_config.get('residual_prediction', True))}"
        )
    elif architecture in {"unified", "dit_decoder_only", "video_ram_joint"}:
        layer_desc = f"layers={model_config['num_layers']}"
    else:
        layer_desc = (
            f"layers={model_config['num_encoder_layers']}+"
            f"{model_config['num_decoder_layers']}"
        )
    params = sum(p.numel() for p in model.parameters())
    action_position_encoding = model_config.get(
        "action_position_encoding",
        model_config.get("position_encoding", "learned"),
    )
    return (
        f"  architecture={architecture}, d_model={model_config['d_model']}, "
        f"{layer_desc}, position_encoding={model_config.get('position_encoding', 'learned')}, "
        f"spatial_position_encoding={model_config.get('spatial_position_encoding', 'learned')}, "
        f"action_position_encoding={action_position_encoding}, "
        f"params={params:,}"
    )


# ---------------------------------------------------------------------------
# Dataset seed loading
# ---------------------------------------------------------------------------

def discover_episodes(data_dir: Path) -> list[Path]:
    _progress(f"Scanning latent episodes in {data_dir} ...")
    episodes = sorted(data_dir.glob("*.npz"))
    _progress(f"  Found {len(episodes)} episode files")
    return episodes


def _episode_latent_count(path: Path) -> int:
    with np.load(path) as data:
        return int(data["latents"].shape[1])


def _select_seed_episode(
    episodes: list[Path],
    *,
    requested_episode: int | None,
    required_latents: int,
) -> Path:
    if requested_episode is not None:
        if requested_episode < 0 or requested_episode >= len(episodes):
            raise SystemExit(f"--episode {requested_episode} out of range (0-{len(episodes)-1})")
        episode_path = episodes[requested_episode]
        _progress(
            f"Checking requested episode {requested_episode}: {episode_path.name} "
            f"for at least {required_latents} context latents ..."
        )
        latent_count = _episode_latent_count(episode_path)
        if latent_count < required_latents:
            raise SystemExit(
                f"Episode {episode_path.name} has only {latent_count} latents; "
                f"need a full real context window of {required_latents}."
            )
        _progress(f"  Requested episode is usable ({latent_count} latents)")
        return episode_path

    _progress(
        f"Selecting a random episode with at least {required_latents} latents "
        f"from {len(episodes)} candidates ..."
    )
    shuffled_episodes = random.sample(episodes, k=len(episodes))
    for idx, path in enumerate(shuffled_episodes, start=1):
        latent_count = _episode_latent_count(path)
        if latent_count >= required_latents:
            _progress(
                f"  Chose seed episode after {idx} check"
                f"{'s' if idx != 1 else ''}: {path.name} ({latent_count} latents)"
            )
            return path
        if idx == len(episodes) or (idx % 25) == 0:
            _progress(
                f"  Checked {idx}/{len(episodes)} episodes; "
                f"still looking for one with at least {required_latents} latents"
            )
    raise SystemExit(
        f"No episodes in the latent dataset contain the required full real "
        f"context window of {required_latents} latents."
    )


def load_seed_from_episode(
    path: Path,
    *,
    seed_latents: int,
    start: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, str, int, int]:
    """Load a chunk of pre-encoded latents and actions from a .npz episode.

        Returns (latents, actions, episode_name, start, end) where:
      latents: (1, C, seed_latents, H, W) float32
            actions: (seed_latents, action_frame_count) int64
    """
    _progress(f"Loading seed arrays from {path.name} ...")
    data = np.load(path)
    all_latents = data["latents"]   # (C, T, H, W)
    all_actions = data["actions"]   # (T, action_frame_count)
    T = all_latents.shape[1]

    if start + seed_latents > T:
        requested_start = start
        start = max(0, T - seed_latents)
        _progress(
            f"  Requested start {requested_start} exceeds episode length; "
            f"using trailing window starting at {start} instead"
        )
    end = start + seed_latents
    if end > T:
        raise ValueError(f"Episode {path.name} has {T} latents, need {seed_latents} from index {start}")

    _progress(f"  Extracting latent window [{start}:{end}) from {T} total latents")

    latents = torch.from_numpy(all_latents[:, start:end].astype(np.float32)).unsqueeze(0).to(device)
    actions = torch.from_numpy(all_actions[start:end].astype(np.int64)).to(device)
    name = path.stem
    return latents, actions, name, start, end


# ---------------------------------------------------------------------------
# World model player
# ---------------------------------------------------------------------------

class WorldModelPlayer:
    """Drives the world model from controller input, seeded from the dataset."""

    def __init__(
        self,
        *,
        dit_model: VideoWorldModel,
        model_architecture: str,
        vae: VideoVAE,
        palette_rgb: np.ndarray,
        latent_normalization: LatentNormalization | None,
        action_values: list[int],
        default_action_index: int,
        context_latents: int,
        latent_frame_stride: int,
        ode_steps: int,
        ode_sampler: str,
        device: torch.device,
        autocast_dtype: torch.dtype,
        decode_stream_chunk_latents: int = DEFAULT_DECODE_STREAM_CHUNK_LATENTS,
        profiler: StageProfiler | None = None,
        profile_report_every: int = 0,
        vae_profile_prefix: str = "vae",
        ram_world_model: object | None = None,
        ram_context_frames: int = 64,
        ram_kept_addresses: list[int] | None = None,
        ram_cache_latents: int | None = None,
        cfg_scale: float = 1.0,
        history_timestep: float = 0.0,
    ) -> None:
        self.dit = dit_model
        self.model_architecture = model_architecture
        self.vae = vae
        self.ram_wm = ram_world_model
        self.ram_context_frames = int(ram_context_frames)
        self.ram_addr_to_col: dict[int, int] = (
            {int(a): i for i, a in enumerate(ram_kept_addresses)}
            if ram_kept_addresses is not None
            else {}
        )
        self._current_ram: np.ndarray | None = None
        self._prev_ram: np.ndarray | None = None
        self.ram_cache_latents = ram_cache_latents
        self.cfg_scale = float(cfg_scale)
        self.history_timestep = float(history_timestep)
        self._ram_rolling_cache: object | None = None
        self.palette_rgb = palette_rgb
        self.latent_norm = latent_normalization
        self.action_values = action_values
        self.default_action_index = default_action_index
        self.context_latents = context_latents
        self.latent_frame_stride = max(1, int(latent_frame_stride))
        self.ode_steps = ode_steps
        self.ode_sampler = ode_sampler
        self.device = device
        self.autocast_dtype = autocast_dtype
        self.decode_stream_chunk_latents = max(1, int(decode_stream_chunk_latents))
        self.profiler = profiler if profiler is not None else StageProfiler(enabled=False, device=device)
        self.profile_report_every = int(profile_report_every)
        self.vae_profile_prefix = vae_profile_prefix
        self.use_streaming_decoder = (
            getattr(vae, "architecture", None) == "overlap-causal-stream"
            and not getattr(vae, "is_frame_local", False)
            and hasattr(vae, "init_decode_stream_state")
            and hasattr(vae, "decode_stream")
        )
        self.use_rolling_kv_cache = (
            model_architecture in {"deterministic_decoder_only", "deterministic_causal_ar", "dit_decoder_only", "video_ram_joint"}
            and getattr(dit_model, "position_encoding", "learned") == "temporal_rope"
            and hasattr(dit_model, "init_rolling_cache")
            and hasattr(dit_model, "step_rolling_cache")
        )

        # Reverse map: NES byte -> action index
        self._byte_to_action_idx: dict[int, int] = {v: i for i, v in enumerate(action_values)}

        # Latent history (normalized, on device)
        self._latent_history: torch.Tensor | None = None
        # Action history (grouped frame action indices)
        self._action_history: list[list[int]] = []
        self.action_frame_count = 0
        # Decoded generated frames for the most recent predicted latent.
        self._decoded_future_frames: list[np.ndarray] = []
        self._decode_stream_state: dict[str, object] | None = None
        self._rolling_kv_cache: object | None = None
        self._current_seed_frame: np.ndarray | None = None
        # Step counter
        self.dream_steps = 0
        # Generated frame counter (can be > latent steps when temporal stride > 1).
        self.generated_frames = 0

    def seed(
        self,
        latents: torch.Tensor,
        actions: torch.Tensor,
        *,
        seed_ram_plus1: torch.Tensor | None = None,
        seed_ram_actions_plus1: torch.Tensor | None = None,
    ) -> None:
        """Initialize from pre-encoded latents (1, C, T, H, W) and actions (T, action_frame_count)."""
        if actions.ndim != 2:
            raise ValueError(f"Expected seed actions (T, action_frame_count), got {tuple(actions.shape)}")
        _progress(
            f"Preparing seed context: {latents.shape[2]} latents, "
            f"action_frame_count={actions.shape[1]}"
        )
        if self.latent_norm is not None:
            _progress("  Applying latent normalization to seed context ...")
            latents = self.latent_norm.normalize(latents)
        T = latents.shape[2]
        if T > self.context_latents:
            latents = latents[:, :, -self.context_latents:]
            actions = actions[-self.context_latents:]
        elif T < self.context_latents:
            raise ValueError(
                f"Expected a full real context window of {self.context_latents} latents, got {T}"
            )
        self._latent_history = latents
        self.action_frame_count = int(actions.shape[1])
        self._action_history = actions.cpu().tolist()
        self._decoded_future_frames = []
        self._decode_stream_state = None
        self._rolling_kv_cache = None
        self._ram_rolling_cache = None
        seed_ram_tokens: torch.Tensor | None = None
        if self.ram_wm is not None and seed_ram_plus1 is not None and seed_ram_actions_plus1 is not None:
            _progress("Priming live RAMWorldModel rolling KV cache from seed RAM ...")
            with self.profiler.measure("ram_seed_prefill"):
                seed_ram_tokens, self._ram_rolling_cache = _compute_seed_ram_tokens_and_cache(
                    self.ram_wm,  # type: ignore[arg-type]
                    seed_ram_plus1=seed_ram_plus1,
                    seed_actions_plus1=seed_ram_actions_plus1,
                    max_cache_frames=self.ram_context_frames,
                    autocast_ctx=lambda: torch.autocast(device_type=self.device.type, dtype=self.autocast_dtype),
                )
        if self.use_rolling_kv_cache:
            _progress("Priming rolling KV cache for causal decoder-only world model ...")
            with self.profiler.measure("dit_seed_prefill"):
                with torch.inference_mode(), torch.autocast(device_type=self.device.type, dtype=self.autocast_dtype):
                    if self.model_architecture == "video_ram_joint":
                        if seed_ram_plus1 is None:
                            raise ValueError("video_ram_joint player requires seed_ram_plus1")
                        self._rolling_kv_cache = self.dit.init_rolling_cache(
                            latents,
                            seed_ram_plus1[:, :-1],
                            actions.unsqueeze(0),
                            seed_ram_plus1[:, -1:],
                            max_cache_latents=self.context_latents,
                            max_ram_latents=self.ram_cache_latents,
                            history_timestep=self.history_timestep,
                        )
                    elif self.model_architecture == "dit_decoder_only":
                        self._rolling_kv_cache = self.dit.init_rolling_cache(
                            latents,
                            actions.unsqueeze(0),
                            max_cache_latents=self.context_latents,
                            history_ram_tokens=seed_ram_tokens,
                        )
                    else:
                        self._rolling_kv_cache = self.dit.init_rolling_cache(
                            latents,
                            actions.unsqueeze(0),
                            max_cache_latents=self.context_latents,
                        )
        _progress("Priming VAE decoder with seed context ...")
        self._current_seed_frame = self._decode_seed_frame(latents)
        _progress("  Seed frame ready")
        if seed_ram_plus1 is not None:
            last_r = seed_ram_plus1[0, -1].detach().cpu().numpy().astype(np.uint8)
            prev_r = (
                seed_ram_plus1[0, -2].detach().cpu().numpy().astype(np.uint8)
                if seed_ram_plus1.shape[1] >= 2
                else last_r
            )
            self._prev_ram = prev_r
            self._current_ram = last_r
        else:
            self._prev_ram = None
            self._current_ram = None
        self.dream_steps = 0
        self.generated_frames = 0

    def get_current_latent(self) -> np.ndarray:
        """Return the last latent in history as (C, H, W) numpy array."""
        return self._latent_history[0, :, -1].cpu().float().numpy()

    def get_current_ram(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Return ``(current_ram, prev_ram)`` uint8 vectors if RAM modeling is active."""
        return self._current_ram, self._prev_ram

    def nes_byte_to_action_index(self, byte: int) -> int:
        return self._byte_to_action_idx.get(byte, self.default_action_index)

    def decode_current_frame(self) -> np.ndarray:
        """Decode the last latent in history to an RGB frame for display."""
        if self._current_seed_frame is not None:
            return self._current_seed_frame
        last = self._latent_history[:, :, -1:]  # (1, C, 1, H', W')
        decoded = self._decode_latent_to_rgb(last)
        return decoded[-1]

    def _logits_to_rgb(self, logits: torch.Tensor) -> list[np.ndarray]:
        frame_indices = logits[0].argmax(dim=0).cpu().numpy()  # (T_out, H, W)
        return [self.palette_rgb[frame_indices[t]] for t in range(frame_indices.shape[0])]

    def _decode_latent_to_rgb(self, latents: torch.Tensor, *, profile_stage: str | None = None) -> list[np.ndarray]:
        """Decode latent tensor (1, C, T, H', W') into a list of RGB frames."""
        denormed = self.latent_norm.denormalize(latents) if self.latent_norm is not None else latents
        stage = profile_stage or f"{self.vae_profile_prefix}_decode"
        with self.profiler.measure(stage):
            with torch.inference_mode(), torch.autocast(device_type=self.device.type, dtype=self.autocast_dtype):
                logits = self.vae.decode(denormed)
        return self._logits_to_rgb(logits)

    def _decode_latent_stream_to_rgb(self, latents: torch.Tensor, *, profile_stage: str | None = None) -> list[np.ndarray]:
        """Decode latent tensor through the VAE's persistent streaming decoder."""
        if self._decode_stream_state is None:
            self._decode_stream_state = self.vae.init_decode_stream_state()
        denormed = self.latent_norm.denormalize(latents) if self.latent_norm is not None else latents
        stage = profile_stage or f"{self.vae_profile_prefix}_decode"
        with self.profiler.measure(stage):
            with torch.inference_mode(), torch.autocast(device_type=self.device.type, dtype=self.autocast_dtype):
                logits, self._decode_stream_state = self.vae.decode_stream(
                    denormed,
                    self._decode_stream_state,
                    final=False,
                )
        return self._logits_to_rgb(logits)

    def _decode_seed_frame(self, latents: torch.Tensor) -> np.ndarray:
        """Prime decoder state from seed latents and return the visible seed frame."""
        if not self.use_streaming_decoder:
            _progress("  Decoding visible seed frame from final seed latent ...")
            decoded = self._decode_latent_to_rgb(
                latents[:, :, -1:],
                profile_stage=f"{self.vae_profile_prefix}_seed_decode",
            )
            return decoded[-1]

        self._decode_stream_state = self.vae.init_decode_stream_state()
        decoded: list[np.ndarray] = []
        total_chunks = math.ceil(latents.shape[2] / self.decode_stream_chunk_latents)
        _progress(
            f"  Priming streaming decoder across {latents.shape[2]} seed latents "
            f"in {total_chunks} chunks ..."
        )
        for chunk_idx, start in enumerate(range(0, latents.shape[2], self.decode_stream_chunk_latents), start=1):
            chunk = latents[:, :, start:start + self.decode_stream_chunk_latents]
            _progress(
                f"    Decoder chunk {chunk_idx}/{total_chunks}: "
                f"latents [{start}:{start + chunk.shape[2]})"
            )
            decoded = self._decode_latent_stream_to_rgb(
                chunk,
                profile_stage=f"{self.vae_profile_prefix}_seed_decode",
            )
        if not decoded:
            raise RuntimeError("Streaming VAE decode returned zero seed frames")
        return decoded[-1]

    def _decode_new_latent_frames(self, pred: torch.Tensor) -> list[np.ndarray]:
        """Decode a newly predicted latent with temporal context from history.

        Passes the previous latent alongside the new one so the VAE temporal
        upsampler has proper context, then returns only the frames that
        correspond to the new latent (the last ``latent_frame_stride`` frames).
        """
        stride = self.latent_frame_stride
        if self.use_streaming_decoder:
            return self._decode_latent_stream_to_rgb(pred)

        if stride <= 1:
            # No temporal upsampling — decode the single latent directly.
            return self._decode_latent_to_rgb(pred)

        # Decode [prev_latent, new_latent] together so both output frames
        # for the new latent have temporal context from the previous one.
        prev = self._latent_history[:, :, -1:]  # already updated; -1 is pred
        if self._latent_history.shape[2] >= 2:
            prev = self._latent_history[:, :, -2:-1]
        pair = torch.cat([prev, pred], dim=2)  # (1, C, 2, H', W')
        all_frames = self._decode_latent_to_rgb(pair)
        # Take only the last `stride` frames (those belonging to the new latent).
        return all_frames[-stride:]

    def step(self, action_idx: int) -> np.ndarray:
        """Predict (when needed) and return the next generated RGB frame."""
        if not self._decoded_future_frames:
            # The current controller state is the action aligned with the
            # next latent to be predicted, so pass history actions plus this
            # one future action just like the training rollout code does.
            action_group = [int(action_idx)] * self.action_frame_count
            actions_t = torch.tensor(
                [self._action_history + [action_group]],
                dtype=torch.long,
                device=self.device,
            )

            next_latent_idx = self.dream_steps + 1
            if _is_deterministic_architecture(self.model_architecture):
                _progress(f"Generating latent {next_latent_idx}: deterministic next-latent prediction ...")
                with self.profiler.measure("dit_predict"):
                    with torch.inference_mode(), torch.autocast(device_type=self.device.type, dtype=self.autocast_dtype):
                        if self.use_rolling_kv_cache and self._rolling_kv_cache is not None:
                            next_action_t = torch.tensor(
                                [[action_group]],
                                dtype=torch.long,
                                device=self.device,
                            )
                            pred, self._rolling_kv_cache = self.dit.step_rolling_cache(
                                next_action_t,
                                self._rolling_kv_cache,
                            )
                        elif self.model_architecture in {"deterministic_cached", "deterministic_decoder_only"}:
                            encoded_history = self.dit.encode_history(self._latent_history, actions_t[:, :-1])
                            if self.model_architecture == "deterministic_cached":
                                encoded_history = self.dit.prepare_decode_cache(
                                    encoded_history,
                                    height=self._latent_history.shape[-2],
                                    width=self._latent_history.shape[-1],
                                )
                            pred = self.dit.decode_next(
                                self._latent_history[:, :, -1:],
                                actions_t,
                                encoded_history,
                            )
                        else:
                            model_input = torch.cat([self._latent_history, self._latent_history[:, :, -1:]], dim=2)
                            pred = self.dit(
                                model_input,
                                actions_t,
                            )
            else:
                _progress(
                    f"Generating latent {next_latent_idx}: running {self.ode_sampler} ODE "
                    f"for {self.ode_steps} steps ..."
                )

                with self.profiler.measure("dit_denoise"):
                    if self.use_rolling_kv_cache and self._rolling_kv_cache is not None and self.model_architecture == "video_ram_joint":
                        next_action_t = torch.tensor(
                            [[action_group]],
                            dtype=torch.long,
                            device=self.device,
                        )
                        pred, pred_ram_t, self._rolling_kv_cache = self.dit.step_rolling_cache(
                            next_action_t,
                            self._rolling_kv_cache,
                            ode_steps=self.ode_steps,
                            ode_sampler=self.ode_sampler,
                            autocast_ctx=lambda: torch.autocast(device_type=self.device.type, dtype=self.autocast_dtype),
                            cfg_scale=self.cfg_scale,
                            history_timestep=self.history_timestep,
                            return_ram=True,
                        )
                        self._prev_ram = self._current_ram
                        self._current_ram = pred_ram_t[0, 0].detach().cpu().numpy().astype(np.uint8)
                    elif self.use_rolling_kv_cache and self._rolling_kv_cache is not None and self.model_architecture == "dit_decoder_only":
                        next_action_t = torch.tensor(
                            [[action_group]],
                            dtype=torch.long,
                            device=self.device,
                        )
                        next_ram_tok: torch.Tensor | None = None
                        if self.ram_wm is not None and self._ram_rolling_cache is not None:
                            ram_act = torch.tensor([[int(action_idx)]], dtype=torch.long, device=self.device)
                            with self.profiler.measure("ram_wm_step"):
                                with torch.inference_mode(), torch.autocast(device_type=self.device.type, dtype=self.autocast_dtype):
                                    pred_ram_t, next_ram_tok, self._ram_rolling_cache = self.ram_wm.step_rolling_cache(
                                        ram_act,
                                        self._ram_rolling_cache,
                                    )
                            self._prev_ram = self._current_ram
                            self._current_ram = pred_ram_t[0, 0].detach().cpu().numpy().astype(np.uint8)
                        pred, self._rolling_kv_cache = self.dit.step_rolling_cache(
                            next_action_t,
                            self._rolling_kv_cache,
                            ode_steps=self.ode_steps,
                            ode_sampler=self.ode_sampler,
                            autocast_ctx=lambda: torch.autocast(device_type=self.device.type, dtype=self.autocast_dtype),
                            next_ram_tokens=next_ram_tok,
                        )
                    else:
                        pred = denoise_future_segment(
                            self.dit,
                            history_latents=self._latent_history,
                            actions=actions_t,
                            ode_steps=self.ode_steps,
                            ode_sampler=self.ode_sampler,
                            autocast_ctx=lambda: torch.autocast(device_type=self.device.type, dtype=self.autocast_dtype),
                        )  # (1, C, 1, H', W')

            # Slide context window once per latent prediction (before decode
            # so _decode_new_latent_frames can access the previous latent).
            self._latent_history = torch.cat([self._latent_history[:, :, 1:], pred], dim=2)
            self._action_history.pop(0)
            self._action_history.append(action_group)
            self.dream_steps += 1

            _progress(f"  Latent {self.dream_steps} denoised; decoding RGB frame(s) ...")
            decoded_frames = self._decode_new_latent_frames(pred)
            if not decoded_frames:
                raise RuntimeError("VAE decode returned zero frames for predicted latent")
            self._decoded_future_frames = decoded_frames
            _progress(
                f"  Latent {self.dream_steps} ready "
                f"({len(decoded_frames)} frame{'s' if len(decoded_frames) != 1 else ''})"
            )
            if (
                self.profiler.enabled
                and self.profile_report_every > 0
                and (self.dream_steps % self.profile_report_every) == 0
            ):
                self.profiler.print_summary(title=f"[profile] after {self.dream_steps} generated latents")

        dream_rgb = self._decoded_future_frames.pop(0)
        self.generated_frames += 1
        return dream_rgb


# ---------------------------------------------------------------------------
# Display
# ---------------------------------------------------------------------------

def _frame_to_surface(frame_rgb: np.ndarray, out_size: tuple[int, int]) -> pygame.Surface:
    surface = pygame.surfarray.make_surface(np.swapaxes(frame_rgb, 0, 1))
    if surface.get_size() != out_size:
        surface = pygame.transform.scale(surface, out_size)
    return surface


def _capture_surface_rgb(surface: pygame.Surface) -> np.ndarray:
    return np.swapaxes(pygame.surfarray.array3d(surface), 0, 1).copy()


def _save_recording(frames: list[np.ndarray], durations_ms: list[int], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pil_frames = [Image.fromarray(frame) for frame in frames]
    pil_frames[0].save(
        output_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=durations_ms,
        loop=0,
        optimize=False,
        disposal=2,
    )


# ---------------------------------------------------------------------------
# Live SMB1 RAM Telemetry HUD
# ---------------------------------------------------------------------------

_SMB1_OPER_MODES: dict[int, str] = {
    0: "TITLE",
    1: "GAME",
    2: "VICTORY",
    3: "GAME OVER",
}

_SMB1_SUBROUTINES: dict[int, str] = {
    0: "Idle/Load",
    1: "Vine",
    2: "Pipe-L",
    3: "Pipe-Dn",
    4: "FlagSlide",
    5: "FlagWalk",
    6: "LoseLife",
    7: "AreaEnter",
    8: "Normal",
    9: "Grow",
    10: "Shrink",
    11: "DYING",
    12: "FireTrans",
}

_SMB1_FLOAT_STATES: dict[int, str] = {
    0: "Ground",
    1: "Jump",
    2: "Fall",
    3: "Flag",
}

_SMB1_FORMS: dict[int, str] = {
    0: "Small",
    1: "Big",
    2: "Fire",
}

_SMB1_ENEMY_NAMES: dict[int, str] = {
    0x00: "GKoopa",
    0x01: "RKoopa",
    0x02: "Buzzy",
    0x03: "RKoopa2",
    0x05: "HammerBro",
    0x06: "Goomba",
    0x07: "Blooper",
    0x08: "Bullet",
    0x09: "Piranha",
    0x0A: "CheepG",
    0x0B: "CheepR",
    0x0C: "Podoboo",
    0x0D: "Piranha",
    0x0E: "ParatroopG",
    0x0F: "ParatroopR",
    0x10: "ParatroopG",
    0x11: "Lakitu",
    0x12: "Spiny",
    0x15: "CheepFly",
    0x1B: "Firebar",
    0x1C: "Firebar",
    0x1D: "Firebar",
    0x1E: "Firebar",
    0x1F: "Firebar",
    0x20: "Firebar",
    0x24: "Lift",
    0x25: "Lift",
    0x26: "Lift",
    0x27: "Lift",
    0x28: "Lift",
    0x2D: "Bowser",
    0x2E: "Powerup",
    0x2F: "Vine",
}


def decode_ram_telemetry(
    ram: np.ndarray,
    addr_to_col: dict[int, int],
    *,
    prev_ram: np.ndarray | None = None,
    latent: np.ndarray | None = None,
) -> dict[str, Any]:
    """Decode live predicted NES RAM vector into human-readable SMB1 telemetry."""

    def _r(addr: int, default: int = 0) -> int:
        col = addr_to_col.get(addr)
        return int(ram[col]) if col is not None else default

    def _s8(val: int) -> int:
        return val - 256 if val >= 128 else val

    om = _r(0x0770)
    omt = _r(0x0772)
    sub = _r(0x000E)
    lives = _r(0x075A)
    world = _r(0x075F) + 1
    level = _r(0x075C) + 1
    pstatus = _r(0x0756)
    float_st = _r(0x001D)
    px = _r(0x006D) * 256 + _r(0x0086)
    py = _r(0x00CE)
    pyh = _r(0x00B5)
    vx = _s8(_r(0x0057))
    vy = _s8(_r(0x009F))
    cam_x = _r(0x071A) * 256 + _r(0x071C)
    scroll_lock = _r(0x0723)
    ducking = _r(0x0714) != 0
    swimming = _r(0x0704) != 0
    timer = _r(0x07F8) * 100 + _r(0x07F9) * 10 + _r(0x07FA)
    coins = _r(0x07ED) * 10 + _r(0x07EE)
    score = 0
    for a in range(0x07DD, 0x07E3):
        score = score * 10 + _r(a)
    score *= 10

    int21 = _r(0x077F)
    pit_tmr = _r(0x0795)
    scr_tmr = _r(0x07A0)
    inj_tmr = _r(0x079E)
    star_tmr = _r(0x079F)
    dead_mus = _r(0x0712)
    time_exp = _r(0x0759)
    paused = _r(0x0776) != 0

    enemies: list[str] = []
    enemy_rows: list[tuple[int, str, int, int, str]] = []
    for slot in range(5):
        if _r(0x000F + slot) == 1:
            eid = _r(0x0016 + slot)
            ex = _r(0x0087 + slot)
            ey = _r(0x00CF + slot)
            edir = _r(0x0046 + slot)
            d_ch = "R" if edir == 1 else ("L" if edir == 2 else "-")
            ename = _SMB1_ENEMY_NAMES.get(eid, f"E{eid:02X}")
            enemies.append(f"{ename}({ex},{ey}{d_ch})")
            enemy_rows.append((slot + 1, ename, ex, ey, d_ch))

    badges: list[str] = []
    if paused:
        badges.append("PAUSED")
    if om == 3:
        badges.append("GAME-OVER")
    if sub == 11 or sub == 6:
        badges.append("DEAD")
    if pyh >= 2:
        badges.append(f"PIT Yhi={pyh}")
    if dead_mus:
        badges.append("DEAD-MUS")
    if time_exp:
        badges.append("TIME-UP")
    if scroll_lock:
        badges.append("SCR-LOCK")
    if star_tmr > 0:
        badges.append(f"STAR {star_tmr}")
    if inj_tmr > 0:
        badges.append(f"INV {inj_tmr}")
    if ducking:
        badges.append("DUCK")
    if swimming:
        badges.append("SWIM")

    changed_bytes = int(np.sum(ram != prev_ram)) if prev_ram is not None else 0
    lat_rms = float(np.sqrt(np.mean(latent.astype(np.float32) ** 2))) if latent is not None else None

    return {
        "om": om,
        "om_name": _SMB1_OPER_MODES.get(om, f"M{om}"),
        "omt": omt,
        "sub": sub,
        "sub_name": _SMB1_SUBROUTINES.get(sub, f"0x{sub:02X}"),
        "lives": lives,
        "world": world,
        "level": level,
        "form": _SMB1_FORMS.get(pstatus, str(pstatus)),
        "float_name": _SMB1_FLOAT_STATES.get(float_st, str(float_st)),
        "px": px,
        "py": py,
        "pyh": pyh,
        "vx": vx,
        "vy": vy,
        "cam_x": cam_x,
        "timer": timer,
        "coins": coins,
        "score": score,
        "int21": int21,
        "pit_tmr": pit_tmr,
        "scr_tmr": scr_tmr,
        "inj_tmr": inj_tmr,
        "star_tmr": star_tmr,
        "dead_mus": dead_mus,
        "time_exp": time_exp,
        "enemies": enemies,
        "enemy_rows": enemy_rows,
        "audio_mus": (_r(0x00FB), _r(0x00FC), _r(0x00FD)),
        "badges": badges,
        "changed_bytes": changed_bytes,
        "latent_rms": lat_rms,
    }


def _sc(val: int | float, ui_scale: float) -> int:
    return max(1, int(round(val * ui_scale)))


def _make_telemetry_fonts(ui_scale: float = 1.0) -> dict[str, pygame.font.Font]:
    """Create readable monospace fonts scaled cleanly for the HUD and RAM sidebar."""
    return {
        "title": pygame.font.SysFont("monospace", _sc(20, ui_scale), bold=True),
        "section": pygame.font.SysFont("monospace", _sc(14, ui_scale), bold=True),
        "label": pygame.font.SysFont("monospace", _sc(16, ui_scale), bold=False),
        "value": pygame.font.SysFont("monospace", _sc(18, ui_scale), bold=True),
        "badge": pygame.font.SysFont("monospace", _sc(14, ui_scale), bold=True),
        "enemy": pygame.font.SysFont("monospace", _sc(16, ui_scale), bold=True),
    }


def _draw_card(
    surface: pygame.Surface,
    rect: pygame.Rect,
    *,
    bg: tuple[int, int, int] = (18, 21, 30),
    border: tuple[int, int, int] = (46, 54, 76),
    border_width: int = 1,
    radius: int = 8,
) -> None:
    pygame.draw.rect(surface, bg, rect, border_radius=radius)
    pygame.draw.rect(surface, border, rect, width=border_width, border_radius=radius)


def _draw_kv(
    surface: pygame.Surface,
    fonts: dict[str, pygame.font.Font],
    x: int,
    y: int,
    label: str,
    value: str,
    *,
    label_col: tuple[int, int, int] = (135, 148, 175),
    value_col: tuple[int, int, int] = (235, 240, 248),
    value_offset: int = 84,
    label_y_nudge: int = 2,
) -> None:
    lbl_surf = fonts["label"].render(label, True, label_col)
    val_surf = fonts["value"].render(value, True, value_col)
    surface.blit(lbl_surf, (x, y + label_y_nudge))
    surface.blit(val_surf, (x + value_offset, y))


def _draw_pill(
    surface: pygame.Surface,
    font: pygame.font.Font,
    text: str,
    x: int,
    y: int,
    *,
    bg: tuple[int, int, int],
    fg: tuple[int, int, int],
    pad_x: int = 9,
    pad_y: int = 3,
    radius: int = 5,
) -> int:
    txt = font.render(text, True, fg)
    pw = txt.get_width() + 2 * pad_x
    ph = txt.get_height() + 2 * pad_y
    pygame.draw.rect(surface, bg, (x, y, pw, ph), border_radius=radius)
    surface.blit(txt, (x + pad_x, y + pad_y))
    return pw


def _draw_controller_scaled(
    surface: pygame.Surface,
    font: pygame.font.Font,
    input_byte: int,
    x: int,
    y: int,
    *,
    ui_scale: float = 1.0,
    label: str = "P1",
) -> None:
    """Draw a crisp natively scaled NES controller widget (Mesen bit layout)."""
    s = lambda v: _sc(v, ui_scale)
    btn = s(20)
    gap = s(2)
    step = btn + gap
    rad = max(2, s(3))

    def _rect_btn(lbl: str, bx: int, by: int, pressed: bool, bw: int = btn, bh: int = btn) -> None:
        bg = (255, 235, 95) if pressed else (45, 48, 58)
        fg = (12, 12, 16) if pressed else (115, 122, 140)
        pygame.draw.rect(surface, bg, (bx, by, bw, bh), border_radius=rad)
        txt = font.render(lbl, True, fg)
        surface.blit(txt, (bx + (bw - txt.get_width()) // 2, by + (bh - txt.get_height()) // 2))

    def _circle_btn(lbl: str, cx: int, cy: int, pressed: bool) -> None:
        r = max(4, btn // 2)
        bg = (230, 62, 62) if pressed else (45, 48, 58)
        fg = (255, 255, 255) if pressed else (115, 122, 140)
        pygame.draw.circle(surface, bg, (cx, cy), r)
        txt = font.render(lbl, True, fg)
        surface.blit(txt, (cx - txt.get_width() // 2, cy - txt.get_height() // 2))

    surface.blit(font.render(label, True, (185, 195, 215)), (x, y))
    cy = y + s(16)

    # D-pad (3x3)
    _rect_btn("U", x + step, cy, bool(input_byte & (1 << 0)))
    _rect_btn("L", x, cy + step, bool(input_byte & (1 << 2)))
    _rect_btn("R", x + 2 * step, cy + step, bool(input_byte & (1 << 3)))
    _rect_btn("D", x + step, cy + 2 * step, bool(input_byte & (1 << 1)))

    # Select / Start
    mx = x + 3 * step + s(10)
    pill_w = s(30)
    pill_h = max(8, btn - s(4))
    pill_y = cy + step + (btn - pill_h) // 2
    _rect_btn("Sel", mx, pill_y, bool(input_byte & (1 << 5)), bw=pill_w, bh=pill_h)
    _rect_btn("Str", mx + pill_w + s(4), pill_y, bool(input_byte & (1 << 4)), bw=pill_w, bh=pill_h)

    # B / A circles (cleanly spaced past Start)
    b_cx = mx + 2 * pill_w + s(12) + btn // 2
    a_cx = b_cx + btn + s(6)
    ab_cy = cy + step + btn // 2
    _circle_btn("B", b_cx, ab_cy, bool(input_byte & (1 << 6)))
    _circle_btn("A", a_cx, ab_cy, bool(input_byte & (1 << 7)))


def draw_ram_telemetry(
    surface: pygame.Surface,
    fonts: dict[str, pygame.font.Font] | pygame.font.Font,
    tel: dict[str, Any],
    x: int,
    y: int,
    w: int,
    h: int,
    *,
    ui_scale: float = 1.0,
) -> None:
    """Draw a structured, large-text live RAM telemetry dashboard sidebar."""
    if w < 200 or h < 200:
        return
    if not isinstance(fonts, dict):
        fonts = {
            "title": fonts,
            "section": fonts,
            "label": fonts,
            "value": fonts,
            "badge": fonts,
            "enemy": fonts,
        }

    s = lambda v: _sc(v, ui_scale)
    card_radius = s(8)
    pill_pad_x = s(9)
    pill_pad_y = s(3)
    pill_radius = s(5)
    nudge = s(2)
    thin_bw = max(1, s(1))
    bold_bw = max(2, s(2))

    is_danger = bool(tel["om"] == 3 or tel["sub"] in (6, 11) or tel["time_exp"])
    is_warn = bool(not is_danger and (tel["pyh"] >= 2 or tel["sub"] in (4, 5, 10)))

    gap = s(10)
    card_pad = s(14)
    col1_x = x + card_pad
    col2_x = x + card_pad + (w - 2 * card_pad) // 2 + s(6)
    cur_y = y

    # ------------------------------------------------------------------
    # 1. STATE & STATUS CARD
    # ------------------------------------------------------------------
    state_h = s(122)
    state_rect = pygame.Rect(x, cur_y, w, state_h)
    state_border = (225, 75, 75) if is_danger else ((235, 175, 55) if is_warn else (55, 75, 105))
    state_bg = (34, 18, 22) if is_danger else ((32, 27, 16) if is_warn else (18, 22, 32))
    _draw_card(
        surface,
        state_rect,
        bg=state_bg,
        border=state_border,
        border_width=bold_bw if (is_danger or is_warn) else thin_bw,
        radius=card_radius,
    )

    title_surf = fonts["title"].render("LIVE RAM TELEMETRY", True, (225, 232, 245))
    surface.blit(title_surf, (col1_x, cur_y + s(11)))

    mode_text = f"{tel['om_name']} ({tel['om']})"
    mode_bg = (175, 40, 45) if tel["om"] == 3 else ((40, 120, 75) if tel["om"] == 1 else (65, 85, 130))
    mode_w = fonts["badge"].size(mode_text)[0] + 2 * pill_pad_x
    _draw_pill(
        surface,
        fonts["badge"],
        mode_text,
        x + w - card_pad - mode_w,
        cur_y + s(11),
        bg=mode_bg,
        fg=(255, 255, 255),
        pad_x=pill_pad_x,
        pad_y=pill_pad_y,
        radius=pill_radius,
    )

    sub_col = (255, 120, 120) if is_danger else ((255, 215, 100) if is_warn else (130, 235, 165))
    _draw_kv(
        surface,
        fonts,
        col1_x,
        cur_y + s(48),
        "Sub",
        f"{tel['sub_name']} ({tel['sub']})",
        value_col=sub_col,
        value_offset=s(50),
        label_y_nudge=nudge,
    )
    _draw_kv(
        surface,
        fonts,
        col2_x + s(48),
        cur_y + s(48),
        "Form",
        str(tel["form"]),
        value_col=(245, 220, 130) if tel["form"] == "Fire" else (235, 240, 248),
        value_offset=s(58),
        label_y_nudge=nudge,
    )

    badge_y = cur_y + s(84)
    if tel["badges"]:
        bx = col1_x
        max_bx = x + w - card_pad
        for badge in tel["badges"]:
            if any(k in badge for k in ("DEAD", "GAME-OVER", "TIME-UP")):
                bbg, bfg = (165, 38, 42), (255, 235, 235)
            elif any(k in badge for k in ("PIT", "SCR-LOCK", "PAUSED")):
                bbg, bfg = (160, 105, 25), (255, 245, 210)
            elif "STAR" in badge:
                bbg, bfg = (155, 130, 25), (255, 250, 200)
            else:
                bbg, bfg = (52, 72, 110), (220, 235, 255)
            est_w = fonts["badge"].size(badge)[0] + 2 * pill_pad_x
            if bx + est_w > max_bx:
                break
            pw = _draw_pill(
                surface,
                fonts["badge"],
                badge,
                bx,
                badge_y,
                bg=bbg,
                fg=bfg,
                pad_x=pill_pad_x,
                pad_y=pill_pad_y,
                radius=pill_radius,
            )
            bx += pw + s(6)
    else:
        ok_surf = fonts["label"].render("Status: Normal gameplay", True, (115, 185, 140))
        surface.blit(ok_surf, (col1_x, badge_y + nudge))

    cur_y += state_h + gap

    # ------------------------------------------------------------------
    # 2. GAME HUD CARD
    # ------------------------------------------------------------------
    hud_h = s(122)
    _draw_card(surface, pygame.Rect(x, cur_y, w, hud_h), border_width=thin_bw, radius=card_radius)
    surface.blit(fonts["section"].render("GAME HUD", True, (125, 165, 225)), (col1_x, cur_y + s(9)))

    lives_str = "OVER(255)" if tel["lives"] == 255 else str(tel["lives"])
    lives_col = (255, 110, 110) if tel["lives"] in (0, 255) else (235, 240, 248)
    time_col = (255, 110, 110) if tel["timer"] <= 30 else ((255, 210, 95) if tel["timer"] <= 100 else (235, 240, 248))

    _draw_kv(surface, fonts, col1_x, cur_y + s(34), "World", f"{tel['world']}-{tel['level']}", value_offset=s(74), label_y_nudge=nudge)
    _draw_kv(surface, fonts, col2_x, cur_y + s(34), "Lives", lives_str, value_col=lives_col, value_offset=s(74), label_y_nudge=nudge)
    _draw_kv(surface, fonts, col1_x, cur_y + s(62), "Time", f"{tel['timer']:03d}", value_col=time_col, value_offset=s(74), label_y_nudge=nudge)
    _draw_kv(surface, fonts, col2_x, cur_y + s(62), "Coins", f"{tel['coins']:02d}", value_col=(255, 220, 90), value_offset=s(74), label_y_nudge=nudge)
    _draw_kv(surface, fonts, col1_x, cur_y + s(90), "Score", f"{tel['score']:06d}", value_offset=s(74), label_y_nudge=nudge)

    cur_y += hud_h + gap

    # ------------------------------------------------------------------
    # 3. MARIO PHYSICS CARD
    # ------------------------------------------------------------------
    phys_h = s(122)
    _draw_card(surface, pygame.Rect(x, cur_y, w, phys_h), border_width=thin_bw, radius=card_radius)
    surface.blit(fonts["section"].render("MARIO PHYSICS", True, (125, 195, 235)), (col1_x, cur_y + s(9)))

    yhi_col = (255, 115, 115) if tel["pyh"] >= 4 else ((255, 210, 95) if tel["pyh"] >= 2 else (175, 220, 255))
    _draw_kv(surface, fonts, col1_x, cur_y + s(34), "Pos", f"({tel['px']}, {tel['py']})", value_col=(180, 222, 255), value_offset=s(64), label_y_nudge=nudge)
    _draw_kv(surface, fonts, col2_x, cur_y + s(34), "Yhi", str(tel["pyh"]), value_col=yhi_col, value_offset=s(74), label_y_nudge=nudge)
    _draw_kv(surface, fonts, col1_x, cur_y + s(62), "Vel", f"({tel['vx']:+d}, {tel['vy']:+d})", value_col=(180, 222, 255), value_offset=s(64), label_y_nudge=nudge)
    _draw_kv(surface, fonts, col2_x, cur_y + s(62), "State", str(tel["float_name"]), value_col=(180, 222, 255), value_offset=s(74), label_y_nudge=nudge)
    _draw_kv(surface, fonts, col1_x, cur_y + s(90), "CamX", str(tel["cam_x"]), value_col=(180, 222, 255), value_offset=s(64), label_y_nudge=nudge)
    _draw_kv(surface, fonts, col2_x, cur_y + s(90), "Task", str(tel["omt"]), value_col=(205, 215, 235), value_offset=s(74), label_y_nudge=nudge)

    cur_y += phys_h + gap

    # ------------------------------------------------------------------
    # 4. 6502 TIMERS & MODEL DIAGNOSTICS CARD
    # ------------------------------------------------------------------
    tmr_h = s(156)
    _draw_card(surface, pygame.Rect(x, cur_y, w, tmr_h), border_width=thin_bw, radius=card_radius)
    surface.blit(fonts["section"].render("6502 TIMERS & MODEL", True, (220, 185, 115)), (col1_x, cur_y + s(9)))

    pit_col = (255, 200, 90) if tel["pit_tmr"] > 0 else (185, 192, 208)
    scr_col = (255, 200, 90) if tel["scr_tmr"] > 0 else (185, 192, 208)
    dm_col = (255, 115, 115) if tel["dead_mus"] > 0 else (185, 192, 208)
    inj_col = (140, 215, 255) if tel["inj_tmr"] > 0 else (185, 192, 208)
    star_col = (255, 235, 95) if tel["star_tmr"] > 0 else (185, 192, 208)

    _draw_kv(surface, fonts, col1_x, cur_y + s(34), "Int21", f"{tel['int21']:02d}", value_col=(205, 210, 225), value_offset=s(84), label_y_nudge=nudge)
    _draw_kv(surface, fonts, col2_x, cur_y + s(34), "PitTmr", str(tel["pit_tmr"]), value_col=pit_col, value_offset=s(96), label_y_nudge=nudge)
    _draw_kv(surface, fonts, col1_x, cur_y + s(60), "ScrTmr", f"{tel['scr_tmr']:02d}", value_col=scr_col, value_offset=s(84), label_y_nudge=nudge)
    _draw_kv(surface, fonts, col2_x, cur_y + s(60), "DeadMus", str(tel["dead_mus"]), value_col=dm_col, value_offset=s(96), label_y_nudge=nudge)
    _draw_kv(surface, fonts, col1_x, cur_y + s(86), "InjTmr", str(tel["inj_tmr"]), value_col=inj_col, value_offset=s(84), label_y_nudge=nudge)
    _draw_kv(surface, fonts, col2_x, cur_y + s(86), "StarTmr", f"{tel['star_tmr']:02d}", value_col=star_col, value_offset=s(96), label_y_nudge=nudge)

    div_y = cur_y + s(116)
    pygame.draw.line(surface, (42, 48, 68), (col1_x, div_y), (x + w - card_pad, div_y), thin_bw)

    _draw_kv(surface, fonts, col1_x, div_y + s(9), "dRAM", f"{tel['changed_bytes']} B", value_col=(175, 225, 215), value_offset=s(84), label_y_nudge=nudge)
    rms = tel["latent_rms"]
    if rms is not None:
        rms_col = (255, 110, 110) if rms > 1.8 else ((255, 205, 95) if rms > 1.35 else (140, 235, 175))
        _draw_kv(surface, fonts, col2_x, div_y + s(9), "LatRMS", f"{rms:.2f}", value_col=rms_col, value_offset=s(96), label_y_nudge=nudge)

    cur_y += tmr_h + gap

    # ------------------------------------------------------------------
    # 5. ACTIVE ENEMIES & AUDIO CARD (fills remaining sidebar height)
    # ------------------------------------------------------------------
    rem_h = max(s(90), (y + h) - cur_y)
    _draw_card(surface, pygame.Rect(x, cur_y, w, rem_h), border_width=thin_bw, radius=card_radius)
    enemy_rows = tel.get("enemy_rows", [])
    surface.blit(
        fonts["section"].render(f"ACTIVE ENEMIES ({len(enemy_rows)}/5)", True, (130, 215, 205)),
        (col1_x, cur_y + s(9)),
    )

    footer_h = s(38)
    list_top = cur_y + s(34)
    list_bottom = cur_y + rem_h - footer_h
    clip_rect = pygame.Rect(col1_x, list_top, w - 2 * card_pad, max(0, list_bottom - list_top))
    old_clip = surface.get_clip()
    surface.set_clip(clip_rect)
    if enemy_rows:
        row_step = s(26)
        for idx, (slot_num, ename, ex, ey, d_ch) in enumerate(enemy_rows):
            ry = list_top + idx * row_step
            if ry + s(20) > list_bottom:
                break
            arrow = "->" if d_ch == "R" else ("<-" if d_ch == "L" else "--")
            row_txt = f"#{slot_num} {ename:<11s} ({ex:3d}, {ey:3d})  {arrow}"
            row_col = (255, 185, 115) if ename in ("Bowser", "HammerBro", "Firebar") else (195, 232, 226)
            surface.blit(fonts["enemy"].render(row_txt, True, row_col), (col1_x, ry))
    else:
        surface.blit(fonts["label"].render("No active enemies in RAM", True, (110, 120, 145)), (col1_x, list_top + s(4)))
    surface.set_clip(old_clip)

    aud_div_y = cur_y + rem_h - footer_h
    pygame.draw.line(surface, (42, 48, 68), (col1_x, aud_div_y), (x + w - card_pad, aud_div_y), thin_bw)
    a_bg, a_ev, a_sf = tel["audio_mus"]
    _draw_kv(
        surface,
        fonts,
        col1_x,
        aud_div_y + s(8),
        "Audio",
        f"bg={a_bg:02X}   ev={a_ev:02X}   sfx={a_sf:02X}",
        value_col=(185, 200, 225),
        value_offset=s(74),
        label_y_nudge=nudge,
    )


def run_game_loop(
    *,
    player: WorldModelPlayer,
    episode_name: str,
    frame_height: int,
    frame_width: int,
    scale: int,
    record_gif: Path | None = None,
    record_fps: int = DEFAULT_RECORD_FPS,
) -> None:
    panel_w = frame_width * scale
    panel_h = frame_height * scale
    ui_scale = max(1.0, float(scale) / 3.0)
    s = lambda v: _sc(v, ui_scale)
    has_ram_hud = bool(player.ram_addr_to_col) and (player.get_current_ram()[0] is not None)

    pad = s(12)
    gap = s(12)
    bottom_h = s(104)
    side_w = s(480) if has_ram_hud else 0
    min_side_h = s(776) if has_ram_hud else 0

    left_col_h = panel_h + gap + bottom_h
    content_h = max(left_col_h, min_side_h)
    win_w = pad + panel_w + ((gap + side_w) if has_ram_hud else 0) + pad
    win_h = pad + content_h + pad

    pygame.init()
    screen = pygame.display.set_mode((win_w, win_h))
    pygame.display.set_caption(f"World Model \u2014 {episode_name}")
    controller = GamepadController()

    hud_big_font = pygame.font.SysFont("monospace", s(20), bold=True)
    hud_sub_font = pygame.font.SysFont("monospace", s(15), bold=False)
    hud_hint_font = pygame.font.SysFont("monospace", s(14), bold=False)
    ctrl_font = pygame.font.SysFont("monospace", s(12), bold=True)
    tel_fonts = _make_telemetry_fonts(ui_scale)

    # Decode initial seed frame & telemetry before spawning worker thread
    current_rgb = player.decode_current_frame()
    cached_gen_frames = player.generated_frames
    cached_dream_steps = player.dream_steps

    def _snapshot_telemetry() -> dict[str, Any] | None:
        if not has_ram_hud:
            return None
        cur_ram, prev_ram = player.get_current_ram()
        if cur_ram is None:
            return None
        return decode_ram_telemetry(
            cur_ram,
            player.ram_addr_to_col,
            prev_ram=prev_ram,
            latent=player.get_current_latent(),
        )

    cached_tel = _snapshot_telemetry()

    frame_times: deque[float] = deque(maxlen=30)
    fps_text = "-- FPS"
    recorded_frames: list[np.ndarray] = []
    recorded_durations_ms: list[int] = []
    # Record against generated-frame progression, not real-time inference speed.
    record_every_n = max(1, int(round(GENERATIVE_FPS / max(record_fps, 1))))
    effective_record_fps = GENERATIVE_FPS / record_every_n
    frame_duration_ms = max(1, int(round(1000.0 / effective_record_fps)))

    current_action_byte = 0
    short_ep = episode_name if len(episode_name) <= 34 else (episode_name[:31] + "...")
    card_radius = s(8)
    thin_bw = max(1, s(1))
    min_frame_dt = 1.0 / float(GENERATIVE_FPS)

    def _render_ui(rgb: np.ndarray, *, busy_label: str | None = None) -> None:
        """Draw the complete window from cached state (safe while worker runs)."""
        screen.fill((10, 12, 18))

        left_top = pad + (content_h - left_col_h) // 2
        game_rect = pygame.Rect(pad, left_top, panel_w, panel_h)
        dream_surface = _frame_to_surface(rgb, (panel_w, panel_h))
        screen.blit(dream_surface, game_rect.topleft)
        pygame.draw.rect(screen, (52, 60, 82), game_rect.inflate(2 * thin_bw, 2 * thin_bw), width=thin_bw)

        bar_y = left_top + panel_h + gap
        ctrl_card_w = min(s(226), panel_w)
        _draw_card(screen, pygame.Rect(pad, bar_y, ctrl_card_w, bottom_h), border_width=thin_bw, radius=card_radius)
        _draw_controller_scaled(
            screen,
            ctrl_font,
            current_action_byte,
            pad + s(14),
            bar_y + s(10),
            ui_scale=ui_scale,
        )

        info_x = pad + ctrl_card_w + gap
        info_w = (pad + panel_w) - info_x
        if info_w >= s(140):
            info_rect = pygame.Rect(info_x, bar_y, info_w, bottom_h)
            _draw_card(screen, info_rect, border_width=thin_bw, radius=card_radius)
            old_clip = screen.get_clip()
            screen.set_clip(info_rect.inflate(-s(16), -s(12)))

            frame_txt = f"FRAME {cached_gen_frames}  |  STEP {cached_dream_steps}"
            screen.blit(hud_big_font.render(frame_txt, True, (235, 240, 248)), (info_x + s(14), bar_y + s(12)))

            if busy_label is not None:
                busy_w = tel_fonts["badge"].size(busy_label)[0] + 2 * s(9)
                _draw_pill(
                    screen,
                    tel_fonts["badge"],
                    busy_label,
                    info_x + info_w - busy_w - s(14),
                    bar_y + s(11),
                    bg=(150, 100, 28),
                    fg=(255, 245, 215),
                    pad_x=s(9),
                    pad_y=s(3),
                    radius=s(5),
                )
            else:
                fps_surface = hud_big_font.render(fps_text, True, (110, 245, 130))
                screen.blit(fps_surface, (info_x + info_w - fps_surface.get_width() - s(14), bar_y + s(12)))

            ep_surf = hud_sub_font.render(f"Seed: {short_ep}", True, (165, 182, 212))
            screen.blit(ep_surf, (info_x + s(14), bar_y + s(44)))

            hint_surf = hud_hint_font.render(
                "Move:WASD/Arr  B:Z  A:X  Start:Enter  Quit:Esc",
                True,
                (135, 148, 175),
            )
            screen.blit(hint_surf, (info_x + s(14), bar_y + s(73)))
            screen.set_clip(old_clip)

        if has_ram_hud and cached_tel is not None:
            draw_ram_telemetry(
                screen,
                tel_fonts,
                cached_tel,
                x=pad + panel_w + gap,
                y=pad,
                w=side_w,
                h=content_h,
                ui_scale=ui_scale,
            )

        pygame.display.flip()

    # Background worker thread runs player.step() so the main pygame thread
    # keeps pumping OS window events continuously (prevents "Not Responding"
    # during torch.compile warmup and slow ODE inference).
    req_q: queue.Queue[int | None] = queue.Queue()
    res_q: queue.Queue[tuple[np.ndarray | None, BaseException | None]] = queue.Queue()

    def _step_worker() -> None:
        while True:
            act_idx = req_q.get()
            if act_idx is None:
                return
            try:
                rgb = player.step(act_idx)
                res_q.put((rgb, None))
            except BaseException as exc:
                res_q.put((None, exc))
                return

    worker = threading.Thread(target=_step_worker, name="world-model-step", daemon=True)
    worker.start()

    # Immediately show the seed frame so the window is live before step 1 compiles.
    _render_ui(current_rgb, busy_label="Warming up...")

    running = True
    step_in_flight = False
    step_started_at = 0.0
    last_frame_presented_at = time.perf_counter()
    last_busy_redraw_at = last_frame_presented_at

    def _poll_events() -> bool:
        nonlocal current_action_byte
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.KEYDOWN and event.key in (pygame.K_ESCAPE, pygame.K_q):
                return False
            controller.process_event(event)
        action_byte = controller.get_action()
        current_action_byte = int(_PLAYNES_TO_MESEN[action_byte])
        return True

    worker_error: BaseException | None = None
    while running:
        prev_action_byte = current_action_byte
        if not _poll_events():
            running = False
            break

        if not step_in_flight:
            now = time.perf_counter()
            if (now - last_frame_presented_at) < min_frame_dt:
                # Fast model: pace to GENERATIVE_FPS while keeping events responsive.
                pygame.time.wait(max(1, int((min_frame_dt - (now - last_frame_presented_at)) * 1000)))
                continue
            action_idx = player.nes_byte_to_action_index(current_action_byte)
            req_q.put(action_idx)
            step_in_flight = True
            step_started_at = now
            last_busy_redraw_at = now

        # Check if the background inference step finished
        try:
            rgb, err = res_q.get_nowait()
        except queue.Empty:
            now = time.perf_counter()
            elapsed = now - step_started_at
            # Keep controller highlights & slow-step status fresh while waiting
            if (current_action_byte != prev_action_byte) or (elapsed >= 0.35 and (now - last_busy_redraw_at) >= 0.1):
                if elapsed >= 0.35:
                    busy_lbl = (
                        f"Compiling {elapsed:.0f}s..."
                        if cached_dream_steps == 0
                        else f"Stepping {elapsed:.1f}s..."
                    )
                else:
                    busy_lbl = None
                _render_ui(current_rgb, busy_label=busy_lbl)
                last_busy_redraw_at = now
            pygame.time.wait(16)
            continue

        step_in_flight = False
        if err is not None:
            worker_error = err
            running = False
            break
        assert rgb is not None

        # Worker is idle right now: safely snapshot updated player state & RAM telemetry
        current_rgb = rgb
        cached_gen_frames = player.generated_frames
        cached_dream_steps = player.dream_steps
        cached_tel = _snapshot_telemetry()

        now = time.perf_counter()
        frame_times.append(now)
        if len(frame_times) >= 2:
            span = frame_times[-1] - frame_times[0]
            if span > 1e-6:
                fps_val = (len(frame_times) - 1) / span
                fps_text = f"{fps_val:.1f} FPS" if fps_val < 10.0 else f"{fps_val:.0f} FPS"

        _render_ui(current_rgb)
        last_frame_presented_at = now

        if record_gif is not None:
            if ((cached_gen_frames - 1) % record_every_n) == 0:
                recorded_frames.append(_capture_surface_rgb(screen))
                recorded_durations_ms.append(frame_duration_ms)

    req_q.put(None)
    pygame.quit()

    if worker_error is not None:
        raise worker_error

    if record_gif is not None:
        if not recorded_frames:
            print(f"No GIF frames captured; nothing saved to {record_gif}")
            return
        _save_recording(recorded_frames, recorded_durations_ms, record_gif)
        print(f"Saved GIF to {record_gif}")


def run_headless_profile(*, player: WorldModelPlayer, latent_steps: int, warmup_latents: int) -> None:
    """Generate latents without pygame so model timing is easier to read."""
    if latent_steps < 1:
        return
    if warmup_latents > 0:
        _progress(f"Running headless warmup for {warmup_latents} generated latent(s) ...")
        warmup_target = player.dream_steps + warmup_latents
        while player.dream_steps < warmup_target:
            player.step(player.default_action_index)
        player.profiler.print_summary(title="[profile] headless warmup")
        player.profiler.reset()

    _progress(f"Running headless profile for {latent_steps} generated latents ...")
    target_latents = player.dream_steps + latent_steps
    while player.dream_steps < target_latents:
        player.step(player.default_action_index)
    _progress(
        f"Headless profile generated {latent_steps} latents "
        f"and {player.generated_frames} frame{'s' if player.generated_frames != 1 else ''}."
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    if args.scale < 1:
        raise SystemExit("--scale must be at least 1")
    if args.record_fps < 1:
        raise SystemExit("--record-fps must be at least 1")

    device = _resolve_device(args.device)
    autocast_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    record_gif_path = Path(args.record_gif).resolve() if args.record_gif is not None else None

    # ------------------------------------------------------------------
    # Resolve data directory
    # ------------------------------------------------------------------
    if args.data_dir is not None:
        data_dir = Path(args.data_dir).resolve()
    else:
        data_dir = (PROJECT_ROOT / "data" / "latents").resolve()
    if not data_dir.is_dir():
        raise SystemExit(f"Data directory not found: {data_dir}")

    latent_meta: dict | None = None
    latent_meta_path = data_dir / "latent_config.json"
    if latent_meta_path.is_file():
        latent_meta = _load_json(latent_meta_path)

    # ------------------------------------------------------------------
    # Load world model
    # ------------------------------------------------------------------
    dit_ckpt_path = _resolve_dit_checkpoint(args.dit_checkpoint, prefer_best=args.best)
    print(f"Loading world model from {dit_ckpt_path}")
    dit_model, model_config, dit_architecture = load_dit_model(dit_ckpt_path, device=device)
    print(_format_dit_summary(dit_model, model_config, dit_architecture))
    if args.compile:
        dit_model = _compile_world_model(dit_model)

    action_values = model_config.get("action_values", list(range(model_config["num_actions"])))
    default_action_index = int({v: i for i, v in enumerate(action_values)}.get(0, 0))

    context_latents = args.context_latents
    max_model_latents = int(model_config.get("max_latents", 256))
    if context_latents is None:
        context_latents = max_model_latents - 1
    context_latents = int(context_latents)
    if context_latents < 1:
        raise SystemExit("--context-latents must be at least 1")
    if context_latents + 1 > max_model_latents:
        raise SystemExit(
            f"--context-latents {context_latents} leaves no future slot in the model window; "
            f"max allowed is {max_model_latents - 1} for max_latents={max_model_latents}."
        )
    print(f"  context_latents={context_latents} (full real window, model max_latents={max_model_latents})")

    # ------------------------------------------------------------------
    # Latent normalization
    # ------------------------------------------------------------------
    latent_channels = model_config["latent_channels"]
    latent_height = int(latent_meta.get("latent_height", 7)) if latent_meta is not None else 7
    latent_width = int(latent_meta.get("latent_width", 7)) if latent_meta is not None else 7

    latent_stats_path = load_latent_stats_path(data_dir=data_dir, latent_meta=latent_meta, project_root=PROJECT_ROOT)
    latent_normalization: LatentNormalization | None = None
    if latent_stats_path is not None:
        latent_normalization = load_latent_normalization(
            stats_path=latent_stats_path,
            latent_channels=latent_channels,
            latent_height=latent_height,
            latent_width=latent_width,
            device=device,
        )
        print(f"  Latent normalization loaded from {latent_stats_path}")
    else:
        print("  WARNING: No latent normalization found")

    # ------------------------------------------------------------------
    # Load palette
    # ------------------------------------------------------------------
    palette_path = data_dir / "palette.json"
    if not palette_path.is_file():
        raise SystemExit(f"Palette not found: {palette_path}")
    palette_info = _load_json(palette_path)
    palette_rgb = np.asarray(palette_info["colors_rgb"], dtype=np.uint8)
    num_colors = int(palette_rgb.shape[0])
    print(f"  Palette: {num_colors} colors")

    # ------------------------------------------------------------------
    # Load VAE (from latent_config.json)
    # ------------------------------------------------------------------
    vae_ckpt = latent_meta.get("video_vae_checkpoint") if latent_meta is not None else None
    vae_cfg = latent_meta.get("video_vae_config_path") if latent_meta is not None else None
    vae_ckpt_path = _resolve_path(vae_ckpt, config_dir=data_dir)
    vae_cfg_path = _resolve_path(vae_cfg, config_dir=data_dir)
    if not _is_readable(vae_cfg_path) and _is_readable(vae_ckpt_path):
        sibling = vae_ckpt_path.parent / "config.json"
        if sibling.is_file():
            vae_cfg_path = sibling

    if not _is_readable(vae_ckpt_path) or not _is_readable(vae_cfg_path):
        raise SystemExit(
            f"Cannot find VAE checkpoint/config. "
            f"Resolved: ckpt={vae_ckpt_path}, cfg={vae_cfg_path}"
        )

    print(f"Loading VAE from {vae_ckpt_path}")
    vae, vae_info = load_video_vae(
        checkpoint_path=vae_ckpt_path,
        config_path=vae_cfg_path,
        num_colors=num_colors,
        device=device,
    )
    frame_height = int(latent_meta.get("frame_height", CANONICAL_FRAME_HEIGHT)) if latent_meta else CANONICAL_FRAME_HEIGHT
    frame_width = int(latent_meta.get("frame_width", CANONICAL_FRAME_WIDTH)) if latent_meta else CANONICAL_FRAME_WIDTH
    print(f"  VAE: latent_channels={vae_info['latent_channels']}, "
          f"temporal_downsample={vae_info['temporal_downsample']}, "
          f"frame={frame_height}x{frame_width}")
    vae_profile_prefix = "vit" if vae_info.get("model_name") == "video_vit_vae" else "vae"
    latent_frame_stride = int(
        latent_meta.get("latent_temporal_stride", 2 ** int(vae_info.get("temporal_downsample", 0)))
    ) if latent_meta is not None else 2 ** int(vae_info.get("temporal_downsample", 0))
    latent_frame_stride = max(1, latent_frame_stride)
    print(f"  latent_frame_stride={latent_frame_stride} generated frames / latent")

    # ------------------------------------------------------------------
    # Load seed episode from dataset
    # ------------------------------------------------------------------
    episodes = discover_episodes(data_dir)
    if not episodes:
        raise SystemExit(f"No .npz files found in {data_dir}")

    episode_path = _select_seed_episode(
        episodes,
        requested_episode=args.episode,
        required_latents=context_latents,
    )

    print(f"Seeding from: {episode_path.name} (start={args.start}, latents={context_latents})")
    seed_latents_t, seed_actions_t, episode_name, seed_start, seed_end = load_seed_from_episode(
        episode_path,
        seed_latents=context_latents,
        start=args.start,
        device=device,
    )
    print(
        f"  Loaded full real context window [{seed_start}:{seed_end}) "
        f"({seed_latents_t.shape[2]} latents), shape {tuple(seed_latents_t.shape)}"
    )

    # Load optional paired RAMWorldModel (for dit_decoder_only) or seed RAM dir (for video_ram_joint)
    run_cfg = _load_json(dit_ckpt_path.parent / "config.json") if (dit_ckpt_path.parent / "config.json").is_file() else None
    if dit_architecture == "video_ram_joint":
        ram_wm, ram_ctx = None, 0
        ram_dir_raw = (run_cfg or {}).get("data", {}).get("ram_data_dir")
        ram_data_dir = _resolve_path(ram_dir_raw, config_dir=dit_ckpt_path.parent) if ram_dir_raw else None
        if ram_data_dir is None or not ram_data_dir.is_dir():
            cand = PROJECT_ROOT / "data" / "ram"
            ram_data_dir = cand if (cand / "ram_addresses.json").is_file() else (PROJECT_ROOT / "data" / "normalized")
    else:
        ram_wm, ram_ctx, ram_data_dir = _load_paired_ram_world_model(
            model_config=model_config,
            run_config=run_cfg,
            ckpt_path=dit_ckpt_path,
            device=device,
            compile_model=args.compile,
        )
    seed_ram_plus1_t: torch.Tensor | None = None
    seed_ram_actions_plus1_t: torch.Tensor | None = None
    ram_kept_addresses: list[int] | None = None
    if (dit_architecture == "video_ram_joint" or ram_wm is not None) and ram_data_dir is not None:
        ram_addr_json = ram_data_dir / "ram_addresses.json"
        if ram_addr_json.is_file():
            ram_kept_addresses = [int(a) for a in _load_json(ram_addr_json)["kept_addresses"]]
        ram_ep_path = ram_data_dir / episode_path.name
        with np.load(ram_ep_path, mmap_mode="r") as ram_npz:
            r_start = max(0, (seed_start - 1) * latent_frame_stride)
            r_end = seed_end * latent_frame_stride
            ram_slice = np.asarray(ram_npz["ram"][r_start:r_end:latent_frame_stride], dtype=np.uint8)
            act_slice = np.asarray(ram_npz["actions"][r_start:r_end:latent_frame_stride], dtype=np.int64)
            if ram_slice.shape[0] < context_latents + 1:
                pad_n = context_latents + 1 - ram_slice.shape[0]
                ram_slice = np.concatenate([np.repeat(ram_slice[:1], pad_n, axis=0), ram_slice], axis=0)
                act_slice = np.concatenate([np.repeat(act_slice[:1], pad_n, axis=0), act_slice], axis=0)
        seed_ram_plus1_t = torch.from_numpy(ram_slice[-(context_latents + 1):]).unsqueeze(0).to(device)
        seed_ram_actions_plus1_t = torch.from_numpy(act_slice[-(context_latents + 1):]).unsqueeze(0).to(device)
        if dit_architecture == "video_ram_joint":
            print(f"  Loaded seed RAM for unified joint model from {ram_data_dir.name}/{episode_path.name}")
        else:
            print(f"  Loaded paired live RAMWorldModel (ctx={ram_ctx}) from {ram_data_dir.name}/{episode_path.name}")

    # ------------------------------------------------------------------
    # Create player and seed it
    # ------------------------------------------------------------------
    eff_hist_t = float(args.history_timestep)
    profiler = StageProfiler(enabled=args.profile, device=device)
    player = WorldModelPlayer(
        dit_model=dit_model,
        model_architecture=dit_architecture,
        vae=vae,
        palette_rgb=palette_rgb,
        latent_normalization=latent_normalization,
        action_values=action_values,
        default_action_index=default_action_index,
        context_latents=context_latents,
        latent_frame_stride=latent_frame_stride,
        ode_steps=args.ode_steps,
        ode_sampler=args.ode_sampler,
        device=device,
        autocast_dtype=autocast_dtype,
        decode_stream_chunk_latents=args.decode_stream_chunk_latents,
        profiler=profiler,
        profile_report_every=args.profile_report_every,
        vae_profile_prefix=vae_profile_prefix,
        ram_world_model=ram_wm,
        ram_context_frames=ram_ctx,
        ram_kept_addresses=ram_kept_addresses,
        ram_cache_latents=args.ram_cache_latents,
        cfg_scale=args.cfg_scale,
        history_timestep=eff_hist_t,
    )
    _progress("Creating player state and priming decoder ...")
    player.seed(
        seed_latents_t,
        seed_actions_t,
        seed_ram_plus1=seed_ram_plus1_t,
        seed_ram_actions_plus1=seed_ram_actions_plus1_t,
    )
    if profiler.enabled:
        profiler.print_summary(title="[profile] seed/decoder priming")
        profiler.reset()

    # ------------------------------------------------------------------
    # Launch
    # ------------------------------------------------------------------
    print(f"\nUsing device: {device}")
    if _is_deterministic_architecture(dit_architecture):
        print(f"Model: {dit_architecture}, context: {context_latents}")
    else:
        print(
            f"ODE steps: {args.ode_steps}, sampler: {args.ode_sampler}, "
            f"context: {context_latents}"
        )
    decoder_mode = "streaming" if player.use_streaming_decoder else "regular"
    print(f"VAE decoder: {decoder_mode}")
    if profiler.enabled:
        print("Profiling: enabled (CUDA-synchronized stage timings)")
    print("Controls: Arrows/WASD=D-Pad  X/O=A  Z/P=B  Enter/Space=Start  RShift=Select  Esc/Q=Quit")
    if record_gif_path is not None:
        print(
            f"Recording GIF to {record_gif_path} "
            f"({args.record_fps} FPS generative-time, {GENERATIVE_FPS} generated frames/sec)"
        )

    if args.profile_headless_latents > 0:
        run_headless_profile(
            player=player,
            latent_steps=args.profile_headless_latents,
            warmup_latents=args.profile_warmup_latents,
        )
        profiler.print_summary(title="[profile] steady-state headless summary")
    else:
        run_game_loop(
            player=player,
            episode_name=episode_name,
            frame_height=frame_height,
            frame_width=frame_width,
            scale=args.scale,
            record_gif=record_gif_path,
            record_fps=args.record_fps,
        )
        profiler.print_summary(title="[profile] steady-state interactive summary")


if __name__ == "__main__":
    main()
