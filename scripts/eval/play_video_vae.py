#!/usr/bin/env python3
"""Play NESpy through a live Video VAE reconstruction.

Usage examples:
    python scripts/play_video_vae.py --checkpoint checkpoints/run/video_vae_best.pt
    python scripts/play_video_vae.py --checkpoint checkpoints/video_vae_20260410_134808 --rom mario
    python scripts/play_video_vae.py --checkpoint checkpoints/video_vit_vae_20260518_040146 --view side-by-side
    python scripts/play_video_vae.py --checkpoint checkpoints/a --compare-checkpoint checkpoints/b --view side-by-side

The script:
1) reads NES observations from the emulator,
2) maps RGB pixels -> palette indices,
3) encodes + decodes with VideoVAE or VideoViTVAE,
4) displays the reconstructed frame in real time.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pygame
import torch
from nes_py.nes_env import NESEnv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
project_root_str = str(PROJECT_ROOT)
if project_root_str not in sys.path:
    sys.path.insert(0, project_root_str)

from src.models.video_vae import VideoVAE, resolve_latent_grid_size
from src.models.video_vit_vae import VideoViTVAE
from src.data.normalized_dataset import load_palette_info
from src.data.video_frames import (
    CANONICAL_FRAME_HEIGHT,
    CANONICAL_FRAME_WIDTH,
    SUPPORTED_FRAME_SIZES,
    preprocess_live_nes_frame,
)

from scripts.eval import play_nes as nes_play

DEFAULT_SCALE = 3
DEFAULT_WINDOW_FRAMES = 4
DEFAULT_FPS = 60


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Play NES through Video VAE reconstruction.")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to a checkpoint (.pt) or checkpoint directory")
    parser.add_argument("--compare-checkpoint", type=str, default=None,
                        help="Optional second checkpoint (.pt or directory) to compare during playback")
    parser.add_argument("--best", action="store_true",
                        help="When a checkpoint argument is a directory, prefer best.pt over latest.pt")
    parser.add_argument("--config", type=str, default=None,
                        help="Optional config.json path. Defaults to sibling of --checkpoint if found.")
    parser.add_argument("--compare-config", type=str, default=None,
                        help="Optional config.json path for --compare-checkpoint")
    parser.add_argument("--data-dir", type=str, default="data/normalized",
                        help="Directory containing palette.json (default: data/normalized)")
    parser.add_argument("--rom", type=str, default=None,
                        help="ROM number or partial name match (same behavior as play_nes.py)")
    parser.add_argument("--scale", type=int, default=DEFAULT_SCALE,
                        help=f"Display scale factor (default: {DEFAULT_SCALE})")
    parser.add_argument("--window-frames", type=int, default=DEFAULT_WINDOW_FRAMES,
                        help=f"Temporal window fed to the model (default: {DEFAULT_WINDOW_FRAMES})")
    parser.add_argument("--fps", type=int, default=DEFAULT_FPS,
                        help=f"Viewer target FPS (default: {DEFAULT_FPS})")
    parser.add_argument("--view", type=str, default="recon", choices=["recon", "side-by-side"],
                        help="Show reconstructions only or include the input panel (default: recon)")
    parser.add_argument(
        "--frame-size",
        type=int,
        default=None,
        choices=SUPPORTED_FRAME_SIZES,
        help="Override checkpoint frame size for live preprocessing.",
    )

    parser.add_argument("--model-type", type=str, default="auto", choices=["auto", "video_vae", "video_vit_vae"],
                        help="Model family to load. Defaults to auto-detecting from config.json.")
    parser.add_argument("--onehot-dtype", type=str, default=None,
                        choices=["float32", "float16", "bfloat16"],
                        help="Input one-hot dtype (defaults to config.json or float32)")
    parser.add_argument("--autocast", action="store_true",
                        help="Enable CUDA autocast during model forward")
    parser.add_argument("--sample-posterior", action="store_true",
                        help="Sample latents instead of using posterior mean (more stochastic)")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"],
                        help="Execution device (default: auto)")
    return parser.parse_args()


def _resolve_device(choice: str) -> torch.device:
    if choice == "cpu":
        return torch.device("cpu")
    if choice == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("--device cuda requested, but CUDA is not available")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _load_config(checkpoint_path: Path, explicit_config: str | None) -> dict:
    config_path: Path | None = None
    if explicit_config is not None:
        config_path = Path(explicit_config)
    else:
        sibling = checkpoint_path.resolve().parent / "config.json"
        if sibling.is_file():
            config_path = sibling

    if config_path is None:
        return {}
    if not config_path.is_file():
        raise FileNotFoundError(f"Config not found: {config_path}")
    with config_path.open() as handle:
        return json.load(handle)


def _resolve_checkpoint_path(checkpoint: str, *, prefer_best: bool = False) -> Path:
    path = Path(checkpoint)
    if path.is_file():
        return path
    if path.is_dir():
        names = ("best.pt", "latest.pt") if prefer_best else ("latest.pt", "best.pt")
        for name in names:
            candidate = path / name
            if candidate.is_file():
                return candidate
        raise FileNotFoundError(
            f"No checkpoint file found in {path}; expected one of: {', '.join(names)}"
        )
    raise FileNotFoundError(f"Checkpoint not found: {path}")


def _dtype_from_name(name: str) -> torch.dtype:
    mapping = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    return mapping[name]


def _dtype_name(dtype: torch.dtype) -> str:
    mapping = {
        torch.float32: "float32",
        torch.float16: "float16",
        torch.bfloat16: "bfloat16",
    }
    return mapping.get(dtype, str(dtype))


def _build_rgb_lut(palette_rgb: np.ndarray) -> np.ndarray:
    lut = np.full((256, 256, 256), -1, dtype=np.int16)
    for idx, (r, g, b) in enumerate(palette_rgb):
        if lut[r, g, b] == -1:
            lut[r, g, b] = idx
    return lut


def _rgb_to_palette_indices(frame_rgb: np.ndarray, lut: np.ndarray, palette_rgb: np.ndarray) -> np.ndarray:
    idx = lut[frame_rgb[..., 0], frame_rgb[..., 1], frame_rgb[..., 2]]
    missing = idx < 0
    if missing.any():
        unique = np.unique(frame_rgb[missing], axis=0)
        palette_i16 = palette_rgb.astype(np.int16)
        for color in unique:
            diff = palette_i16 - color.astype(np.int16)
            nearest = int(np.argmin(np.sum(diff * diff, axis=1)))
            lut[color[0], color[1], color[2]] = nearest
        idx = lut[frame_rgb[..., 0], frame_rgb[..., 1], frame_rgb[..., 2]]
    return idx.astype(np.int64, copy=False)


def _frames_to_one_hot(
    frames: torch.Tensor,
    num_colors: int,
    *,
    dtype: torch.dtype,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    if frames.ndim != 4:
        raise ValueError(f"Expected frames with shape (B, T, H, W), got {tuple(frames.shape)}")
    if frames.dtype != torch.long:
        frames = frames.long()

    expected_shape = (frames.shape[0], num_colors, frames.shape[1], frames.shape[2], frames.shape[3])
    if (
        out is None
        or out.shape != expected_shape
        or out.dtype != dtype
        or out.device != frames.device
    ):
        out = torch.empty(expected_shape, dtype=dtype, device=frames.device)
    out.zero_()
    out.scatter_(1, frames.unsqueeze(1), 1)
    return out


class LiveAutoencoder:
    def __init__(
        self,
        model: torch.nn.Module,
        *,
        device: torch.device,
        palette_rgb: np.ndarray,
        onehot_dtype: torch.dtype,
        window_frames: int,
        frame_height: int,
        frame_width: int,
        autocast_enabled: bool,
        autocast_dtype: torch.dtype,
        sample_posterior: bool,
    ) -> None:
        self.model = model
        self.device = device
        self.palette_rgb = palette_rgb
        self.onehot_dtype = onehot_dtype
        self.window_frames = window_frames
        self.frame_height = frame_height
        self.frame_width = frame_width
        self.autocast_enabled = autocast_enabled
        self.autocast_dtype = autocast_dtype
        self.sample_posterior = sample_posterior

        self.num_colors = int(palette_rgb.shape[0])
        self.rgb_lut = _build_rgb_lut(palette_rgb)
        self.history: deque[np.ndarray] = deque(maxlen=window_frames)
        self.onehot_buffer: torch.Tensor | None = None

    def _autocast_context(self):
        if not self.autocast_enabled:
            return nullcontext()
        return torch.autocast(device_type="cuda", dtype=self.autocast_dtype)

    def reconstruct(self, obs_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        processed = preprocess_live_nes_frame(
            obs_rgb,
            target_height=self.frame_height,
            target_width=self.frame_width,
        )
        indices = _rgb_to_palette_indices(processed, self.rgb_lut, self.palette_rgb)
        self.history.append(indices)

        frames = list(self.history)
        if len(frames) < self.window_frames:
            pad = [frames[0]] * (self.window_frames - len(frames))
            frames = pad + frames

        clip = np.stack(frames, axis=0)
        frames_t = torch.from_numpy(clip).unsqueeze(0).to(self.device, non_blocking=True)
        inputs = _frames_to_one_hot(
            frames_t,
            self.num_colors,
            dtype=self.onehot_dtype,
            out=self.onehot_buffer,
        )
        self.onehot_buffer = inputs

        with torch.inference_mode():
            with self._autocast_context():
                outputs = self.model(inputs, sample_posterior=self.sample_posterior)

        pred_idx = outputs.logits[:, :, -1].argmax(dim=1)[0].detach().cpu().numpy()
        recon_rgb = self.palette_rgb[pred_idx]
        return processed, recon_rgb


@dataclass(frozen=True)
class LoadedViewer:
    label: str
    checkpoint_path: Path
    model_type: str
    base_channels: int
    latent_channels: int
    temporal_downsample: int
    frame_height: int
    frame_width: int
    requested_onehot_name: str
    onehot_name: str
    viewer: LiveAutoencoder


def _detect_model_type(config: dict, requested: str) -> str:
    if requested != "auto":
        return requested
    model_name = str(config.get("model_name", "")).lower()
    model_config = dict(config.get("model", {}))
    training_config = dict(config.get("training", {}))
    architecture = str(model_config.get("architecture", "")).lower()
    if (
        model_name == "video_vit_vae"
        or "vit" in architecture
        or "vit_architecture" in model_config
        or "vit_architecture" in training_config
    ):
        return "video_vit_vae"
    return "video_vae"


def _build_model(
    *,
    args: argparse.Namespace,
    config: dict,
    num_colors: int,
    base_channels: int,
    latent_channels: int,
    temporal_downsample: int,
    latent_grid_size: int,
) -> torch.nn.Module:
    config_model = dict(config.get("model", {}))
    config_training = dict(config.get("training", {}))
    model_type = _detect_model_type(config, args.model_type)

    def model_config_value(name: str, default: object) -> object:
        return config_model.get(name, config_training.get(name, default))

    common_kwargs = {
        "num_colors": num_colors,
        "base_channels": base_channels,
        "latent_channels": latent_channels,
        "temporal_downsample": temporal_downsample,
        "latent_grid_size": latent_grid_size,
        "dropout": float(model_config_value("dropout", config.get("dropout", 0.01))),
    }
    if model_type == "video_vit_vae":
        clip_frames = int(model_config_value("clip_frames", config.get("clip_frames", 512)))
        default_temporal_positions = (clip_frames + 1) // 2 if temporal_downsample == 1 else clip_frames
        return VideoViTVAE(
            **common_kwargs,
            hidden_dim=model_config_value("vit_hidden_dim", None),
            depth=int(model_config_value("vit_depth", 6)),
            num_heads=int(model_config_value("vit_heads", 8)),
            mlp_ratio=float(model_config_value("vit_mlp_ratio", 4.0)),
            encoder_attention_window=int(model_config_value("vit_encoder_attention_window", 16)),
            decoder_attention_window=model_config_value("vit_decoder_attention_window", None),
            temporal_position_encoding=str(model_config_value("vit_temporal_position_encoding", "rope")),
            max_temporal_positions=int(model_config_value("vit_max_temporal_positions", default_temporal_positions)),
            attention_backend=str(model_config_value("vit_attention_backend", "sdpa")),
            latent_bound=str(model_config_value("latent_bound", "none")),
            latent_bound_scale=float(model_config_value("latent_bound_scale", 4.0)),
            latent_min_logvar=float(model_config_value("latent_min_logvar", -30.0)),
            latent_max_logvar=float(model_config_value("latent_max_logvar", 10.0)),
        )
    return VideoVAE(**common_kwargs)


def _checkpoint_label(checkpoint_path: Path) -> str:
    if checkpoint_path.name in {"latest.pt", "best.pt"}:
        return checkpoint_path.parent.name
    return checkpoint_path.stem


def _load_viewer(
    *,
    args: argparse.Namespace,
    checkpoint_path: Path,
    explicit_config: str | None,
    device: torch.device,
    palette_rgb: np.ndarray,
) -> LoadedViewer:
    config = _load_config(checkpoint_path, explicit_config)

    config_model = dict(config.get("model", {}))
    config_data = dict(config.get("data", {}))
    config_training = dict(config.get("training", {}))

    base_channels = int(config_model.get("base_channels", config.get("base_channels", 64)))
    latent_channels = int(config_model.get("latent_channels", config.get("latent_channels", 64)))
    temporal_downsample = int(config_model.get("temporal_downsample", config.get("temporal_downsample", 0)))
    latent_grid_size = resolve_latent_grid_size(config_model, config)
    frame_height = int(args.frame_size or config_data.get("frame_height", CANONICAL_FRAME_HEIGHT))
    frame_width = int(args.frame_size or config_data.get("frame_width", CANONICAL_FRAME_WIDTH))

    requested_onehot_name = args.onehot_dtype or str(
        config_training.get("onehot_dtype", config.get("onehot_dtype", "float32"))
    )
    onehot_dtype = _dtype_from_name(requested_onehot_name)

    autocast_enabled = bool(args.autocast and device.type == "cuda")
    autocast_dtype = torch.bfloat16 if onehot_dtype == torch.bfloat16 else torch.float16
    if autocast_enabled and autocast_dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        autocast_dtype = torch.float16

    if not autocast_enabled and onehot_dtype != torch.float32:
        onehot_dtype = torch.float32
    elif autocast_enabled and onehot_dtype != torch.float32 and onehot_dtype != autocast_dtype:
        onehot_dtype = autocast_dtype

    onehot_name = _dtype_name(onehot_dtype)
    model_type = _detect_model_type(config, args.model_type)
    model = _build_model(
        args=args,
        config=config,
        num_colors=int(palette_rgb.shape[0]),
        base_channels=base_channels,
        latent_channels=latent_channels,
        temporal_downsample=temporal_downsample,
        latent_grid_size=latent_grid_size,
    ).to(device)

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
    model.load_state_dict(state_dict)
    model.eval()

    viewer = LiveAutoencoder(
        model,
        device=device,
        palette_rgb=palette_rgb,
        onehot_dtype=onehot_dtype,
        window_frames=args.window_frames,
        frame_height=frame_height,
        frame_width=frame_width,
        autocast_enabled=autocast_enabled,
        autocast_dtype=autocast_dtype,
        sample_posterior=args.sample_posterior,
    )

    return LoadedViewer(
        label=_checkpoint_label(checkpoint_path),
        checkpoint_path=checkpoint_path,
        model_type=model_type,
        base_channels=base_channels,
        latent_channels=latent_channels,
        temporal_downsample=temporal_downsample,
        frame_height=frame_height,
        frame_width=frame_width,
        requested_onehot_name=requested_onehot_name,
        onehot_name=onehot_name,
        viewer=viewer,
    )


def _make_display_layout(
    viewers: list[LoadedViewer],
    scale: int,
    view: str,
) -> tuple[int, int, list[tuple[int, int]], list[int], int]:
    panel_sizes: list[tuple[int, int]] = []
    if view == "side-by-side":
        panel_sizes.append((viewers[0].frame_width * scale, viewers[0].frame_height * scale))
    for loaded in viewers:
        panel_sizes.append((loaded.frame_width * scale, loaded.frame_height * scale))

    x_offsets: list[int] = []
    win_w = 0
    panel_h = 0
    for panel_w, panel_height in panel_sizes:
        x_offsets.append(win_w)
        win_w += panel_w
        panel_h = max(panel_h, panel_height)

    hud_h = 22
    win_h = panel_h + hud_h
    return win_w, win_h, panel_sizes, x_offsets, panel_h


def _frame_to_surface(frame_rgb: np.ndarray, out_size: tuple[int, int]) -> pygame.Surface:
    surface = pygame.surfarray.make_surface(np.swapaxes(frame_rgb, 0, 1))
    if surface.get_size() != out_size:
        surface = pygame.transform.scale(surface, out_size)
    return surface


def _render_panels(
    screen: pygame.Surface,
    panel_frames: list[np.ndarray],
    panel_sizes: list[tuple[int, int]],
    x_offsets: list[int],
    panel_h: int,
) -> None:
    for frame_rgb, out_size, x_pos in zip(panel_frames, panel_sizes, x_offsets):
        surface = _frame_to_surface(frame_rgb, out_size)
        y_pos = (panel_h - out_size[1]) // 2
        screen.blit(surface, (x_pos, y_pos))


def _collect_panel_frames(obs: np.ndarray, viewers: list[LoadedViewer], view: str) -> list[np.ndarray]:
    input_rgb: np.ndarray | None = None
    recon_frames: list[np.ndarray] = []
    for index, loaded in enumerate(viewers):
        source_rgb, recon_rgb = loaded.viewer.reconstruct(obs)
        if index == 0:
            input_rgb = source_rgb
        recon_frames.append(recon_rgb)

    if view == "side-by-side":
        return [input_rgb, *recon_frames]
    return recon_frames


def _panel_labels(viewers: list[LoadedViewer], view: str) -> str:
    labels: list[str] = []
    if view == "side-by-side":
        labels.append("INPUT")
    labels.extend(loaded.label for loaded in viewers)
    return " | ".join(labels)


def _window_title(name: str, viewers: list[LoadedViewer]) -> str:
    if len(viewers) == 1:
        return f"{name} ({viewers[0].label})"
    return f"{name} ({viewers[0].label} vs {viewers[1].label})"


def _run_nes_py(
    name: str,
    rom_path: str,
    *,
    viewers: list[LoadedViewer],
    scale: int,
    fps: int,
    view: str,
) -> None:
    env = NESEnv(rom_path)
    obs = env.reset()

    win_w, win_h, panel_sizes, x_offsets, panel_h = _make_display_layout(viewers, scale, view)

    pygame.init()
    screen = pygame.display.set_mode((win_w, win_h))
    pygame.display.set_caption(_window_title(name, viewers))
    clock = pygame.time.Clock()
    controller = nes_play.GamepadController()
    hud_font = pygame.font.SysFont("monospace", 14, bold=True)

    fps_surface = hud_font.render("-- FPS", True, (100, 255, 100))
    fps_frame = 0

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN and event.key in (pygame.K_ESCAPE, pygame.K_q):
                running = False
            controller.process_event(event)

        action = controller.get_action()
        obs, _reward, done, _info = env.step(action)
        if done:
            obs = env.reset()

        panel_frames = _collect_panel_frames(obs, viewers, view)

        screen.fill((8, 8, 12))
        _render_panels(screen, panel_frames, panel_sizes, x_offsets, panel_h)

        fps_frame += 1
        if fps_frame >= 30:
            fps_val = clock.get_fps()
            fps_surface = hud_font.render(f"{fps_val:.0f} FPS", True, (100, 255, 100))
            fps_frame = 0

        label = _panel_labels(viewers, view)
        label_surface = hud_font.render(label, True, (220, 220, 220))
        hud_y = panel_h
        screen.blit(label_surface, (4, hud_y + 2))
        screen.blit(fps_surface, (win_w - fps_surface.get_width() - 4, hud_y + 2))

        pygame.display.flip()
        clock.tick(fps)

    env.close()
    pygame.quit()


def _run_retro(
    name: str,
    rom_path: str,
    *,
    viewers: list[LoadedViewer],
    scale: int,
    fps: int,
    view: str,
) -> None:
    game_id = nes_play.ensure_retro_game(rom_path)
    env = nes_play.retro.make(
        game_id,
        state=nes_play.retro.State.NONE,
        render_mode=None,
        use_restricted_actions=nes_play.retro.Actions.ALL,
    )
    obs, _info = env.reset()

    win_w, win_h, panel_sizes, x_offsets, panel_h = _make_display_layout(viewers, scale, view)

    pygame.init()
    screen = pygame.display.set_mode((win_w, win_h), pygame.DOUBLEBUF)
    pygame.display.set_caption(_window_title(name, viewers))
    clock = pygame.time.Clock()
    controller = nes_play.GamepadController()
    hud_font = pygame.font.SysFont("monospace", 14, bold=True)

    fps_surface = hud_font.render("-- FPS", True, (100, 255, 100))
    fps_frame = 0

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN and event.key in (pygame.K_ESCAPE, pygame.K_q):
                running = False
            controller.process_event(event)

        action_byte = controller.get_action()
        obs, _reward, terminated, truncated, _info = env.step(
            nes_play.nes_byte_to_retro_action(action_byte)
        )
        if terminated or truncated:
            obs, _info = env.reset()

        panel_frames = _collect_panel_frames(obs, viewers, view)

        screen.fill((8, 8, 12))
        _render_panels(screen, panel_frames, panel_sizes, x_offsets, panel_h)

        fps_frame += 1
        if fps_frame >= 30:
            fps_val = clock.get_fps()
            fps_surface = hud_font.render(f"{fps_val:.0f} FPS", True, (100, 255, 100))
            fps_frame = 0

        label = _panel_labels(viewers, view)
        label_surface = hud_font.render(label, True, (220, 220, 220))
        hud_y = panel_h
        screen.blit(label_surface, (4, hud_y + 2))
        screen.blit(fps_surface, (win_w - fps_surface.get_width() - 4, hud_y + 2))

        pygame.display.flip()
        clock.tick(fps)

    env.close()
    pygame.quit()


def main() -> None:
    args = parse_args()

    if args.scale < 1:
        raise SystemExit("--scale must be at least 1")
    if args.window_frames < 1:
        raise SystemExit("--window-frames must be at least 1")
    if args.fps < 1:
        raise SystemExit("--fps must be at least 1")

    checkpoint_path = _resolve_checkpoint_path(args.checkpoint, prefer_best=args.best).resolve()
    compare_checkpoint_path: Path | None = None
    if args.compare_checkpoint is not None:
        compare_checkpoint_path = _resolve_checkpoint_path(args.compare_checkpoint, prefer_best=args.best).resolve()
        if compare_checkpoint_path == checkpoint_path:
            raise SystemExit("--compare-checkpoint must point to a different checkpoint")
    args.checkpoint = str(checkpoint_path)

    palette_info = load_palette_info(args.data_dir)
    palette_rgb = np.asarray(palette_info["colors_rgb"], dtype=np.uint8)
    if palette_rgb.ndim != 2 or palette_rgb.shape[1] != 3:
        raise ValueError("palette.json must contain colors_rgb as (N, 3)")

    device = _resolve_device(args.device)
    viewers = [
        _load_viewer(
            args=args,
            checkpoint_path=checkpoint_path,
            explicit_config=args.config,
            device=device,
            palette_rgb=palette_rgb,
        )
    ]
    if compare_checkpoint_path is not None:
        viewers.append(
            _load_viewer(
                args=args,
                checkpoint_path=compare_checkpoint_path,
                explicit_config=args.compare_config,
                device=device,
                palette_rgb=palette_rgb,
            )
        )

    roms = nes_play.discover_roms()
    if not roms:
        raise SystemExit(f"No .nes files found in {nes_play.ROM_DIR}")

    name, path, mapper, backend = nes_play.choose_rom(roms, args.rom)
    if backend is None:
        print(f"\\n'{name}' uses mapper {mapper} which nes_py doesn't support.")
        print("Install stable-retro (pip install stable-retro) for broader mapper support.")
        return

    print(f"Using device: {device}")
    for loaded in viewers:
        print(
            f"Model {loaded.label}: type={loaded.model_type}, base_channels={loaded.base_channels}, "
            f"latent_channels={loaded.latent_channels}, temporal_downsample={loaded.temporal_downsample}, "
            f"frame={loaded.frame_height}x{loaded.frame_width}, onehot_dtype={loaded.onehot_name}"
        )
        if loaded.onehot_name != loaded.requested_onehot_name:
            print(
                f"Adjusted onehot_dtype for {loaded.label} from {loaded.requested_onehot_name} "
                f"to {loaded.onehot_name} for compatibility with autocast={args.autocast and device.type == 'cuda'}."
            )
    print(f"Loading {name} (backend: {backend})")
    print("Controls: Arrows/WASD=D-Pad  X/O=A  Z/P=B  Enter/Space=Start  RShift=Select  Esc/Q=Quit")

    if backend == "retro":
        _run_retro(name, path, viewers=viewers, scale=args.scale, fps=args.fps, view=args.view)
    else:
        _run_nes_py(name, path, viewers=viewers, scale=args.scale, fps=args.fps, view=args.view)


if __name__ == "__main__":
    main()
