#!/usr/bin/env python3
"""Visualize video autoencoder streaming reconstruction.

Example:
    python scripts/eval/visualize_autoencoder_streaming.py \
        --checkpoint checkpoints/video_vit_vae_20260524_032806 --random
"""
from __future__ import annotations

import argparse
import json
import sys
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Button, Slider
import numpy as np
from PIL import Image
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
project_root_str = str(PROJECT_ROOT)
if project_root_str not in sys.path:
    sys.path.insert(0, project_root_str)

from src.data.dataset_index import load_index
from src.data.normalized_dataset import load_palette_info
from src.data.video_frames import resize_palette_frames, validate_frame_size
from src.models.latent_utils import load_video_vae
from src.plot_style import apply_plot_style, enable_slider_scroll, style_image_axes, style_widget

apply_plot_style()


@dataclass(frozen=True)
class Clip:
    frames: np.ndarray
    label: str
    start_frame: int
    video_fps: float


@dataclass(frozen=True)
class StreamingResult:
    full_indices: np.ndarray
    stream_indices: np.ndarray
    full_latents: torch.Tensor
    stream_latents: torch.Tensor
    chunk_boundaries: list[int]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize streaming Video VAE reconstruction on a normalized clip.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Checkpoint .pt file or checkpoint directory.")
    parser.add_argument("--config", type=str, default=None, help="Optional config.json path; defaults to checkpoint sibling.")
    parser.add_argument("--best", action="store_true", help="Prefer best.pt when --checkpoint is a directory.")
    parser.add_argument("--data-dir", type=str, default="data/normalized", help="Directory containing normalized .npz files and palette.json.")
    parser.add_argument("--recording", type=str, default=None, help="Recording .npz path, filename, or filename substring.")
    parser.add_argument("--random", action="store_true", help="Pick a random valid recording/start frame.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed used with --random.")
    parser.add_argument("--start", type=int, default=0, help="Start frame when not using --random.")
    parser.add_argument("--frames", type=int, default=64, help="Number of source frames to visualize.")
    parser.add_argument("--stream-chunk-frames", type=int, default=8, help="Input frames per streaming encoder call.")
    parser.add_argument(
        "--frame-size",
        type=int,
        default=None,
        choices=(112, 224),
        help="Resize palette frames before encoding; defaults to 224.",
    )
    parser.add_argument("--onehot-dtype", type=str, default="float32", choices=("float32", "float16", "bfloat16"))
    parser.add_argument("--autocast", action="store_true", help="Use CUDA autocast for inference.")
    parser.add_argument("--device", type=str, default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--fps", type=float, default=30.0, help="Playback FPS for the interactive viewer and GIF export.")
    parser.add_argument("--save-gif", type=str, default=None, help="Optional path to save a side-by-side animated GIF.")
    parser.add_argument("--no-show", action="store_true", help="Compute and optionally save without opening the viewer.")
    args = parser.parse_args()

    if args.frames < 1:
        parser.error("--frames must be >= 1")
    if args.stream_chunk_frames < 1:
        parser.error("--stream-chunk-frames must be >= 1")
    if args.start < 0:
        parser.error("--start must be >= 0")
    if args.fps <= 0:
        parser.error("--fps must be > 0")
    args.frame_size = validate_frame_size(args.frame_size)
    return args


def resolve_device(choice: str) -> torch.device:
    if choice == "cpu":
        return torch.device("cpu")
    if choice == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("--device cuda requested, but CUDA is not available")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def dtype_from_name(name: str) -> torch.dtype:
    return {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[name]


def resolve_checkpoint_path(checkpoint: str, *, prefer_best: bool) -> Path:
    path = Path(checkpoint)
    if path.is_file():
        return path.resolve()
    if path.is_dir():
        names = ("best.pt", "latest.pt") if prefer_best else ("latest.pt", "best.pt")
        for name in names:
            candidate = path / name
            if candidate.is_file():
                return candidate.resolve()
        raise FileNotFoundError(f"No checkpoint file found in {path}; expected one of: {', '.join(names)}")
    raise FileNotFoundError(f"Checkpoint not found: {path}")


def resolve_config_path(checkpoint_path: Path, explicit_config: str | None) -> Path:
    if explicit_config is not None:
        config_path = Path(explicit_config).resolve()
    else:
        config_path = checkpoint_path.parent / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Config not found: {config_path}")
    return config_path


def normalized_files(data_dir: Path) -> list[Path]:
    files = sorted(data_dir.glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"No .npz recordings found in {data_dir}")
    return files


def frame_count_map(data_dir: Path, files: list[Path]) -> dict[str, int]:
    cached = load_index(data_dir)
    if cached is not None:
        disk_names = {path.name for path in files}
        index_names = {entry["filename"] for entry in cached.get("files", [])}
        if disk_names == index_names:
            return {entry["filename"]: int(entry["frame_count"]) for entry in cached.get("files", [])}

    counts: dict[str, int] = {}
    for path in files:
        with np.load(path, mmap_mode="r") as data:
            if "frames" in data.files:
                counts[path.name] = int(data["frames"].shape[0])
    return counts


def resolve_recording(data_dir: Path, recording: str | None, rng: np.random.Generator, random_choice: bool, frames: int) -> Path:
    files = normalized_files(data_dir)
    counts = frame_count_map(data_dir, files)
    valid_files = [path for path in files if counts.get(path.name, 0) >= frames]
    if not valid_files:
        raise RuntimeError(f"No recordings in {data_dir} have at least {frames} frames")

    if random_choice:
        return valid_files[int(rng.integers(0, len(valid_files)))]

    if recording is None:
        return valid_files[0]

    recording_path = Path(recording)
    if recording_path.is_file():
        return recording_path.resolve()

    exact = data_dir / recording
    if exact.is_file():
        return exact.resolve()

    matches = [path for path in valid_files if recording.lower() in path.name.lower()]
    if not matches:
        raise FileNotFoundError(f"No recording matching {recording!r} in {data_dir}")
    if len(matches) > 1:
        names = "\n  ".join(path.name for path in matches[:12])
        raise RuntimeError(f"Recording match is ambiguous; first matches:\n  {names}")
    return matches[0]


def load_clip(args: argparse.Namespace, rng: np.random.Generator) -> Clip:
    data_dir = Path(args.data_dir)
    recording_path = resolve_recording(data_dir, args.recording, rng, args.random, args.frames)
    with np.load(recording_path, mmap_mode="r") as data:
        if "frames" not in data.files:
            raise ValueError(f"{recording_path.name} is missing the 'frames' array")
        total_frames = int(data["frames"].shape[0])
        if total_frames < args.frames:
            raise ValueError(f"{recording_path.name} has {total_frames} frames, fewer than --frames={args.frames}")
        if args.random:
            start_frame = int(rng.integers(0, total_frames - args.frames + 1))
        else:
            start_frame = min(args.start, total_frames - args.frames)
        raw_frames = np.asarray(data["frames"][start_frame:start_frame + args.frames], dtype=np.uint8)
        video_fps = float(np.asarray(data["video_fps"]).item()) if "video_fps" in data.files else 60.0

    resized_frames = resize_palette_frames(
        raw_frames,
        target_height=args.frame_size,
        target_width=args.frame_size,
    )
    return Clip(frames=resized_frames, label=recording_path.name, start_frame=start_frame, video_fps=video_fps)


def frames_to_one_hot(frames: torch.Tensor, num_colors: int, dtype: torch.dtype) -> torch.Tensor:
    if frames.dtype != torch.long:
        frames = frames.long()
    one_hot = torch.zeros(
        frames.shape[0],
        num_colors,
        frames.shape[1],
        frames.shape[2],
        frames.shape[3],
        dtype=dtype,
        device=frames.device,
    )
    one_hot.scatter_(1, frames.unsqueeze(1), 1)
    return one_hot


def autocast_context(device: torch.device, enabled: bool, onehot_dtype: torch.dtype):
    if not enabled or device.type != "cuda":
        return nullcontext()
    autocast_dtype = torch.bfloat16 if onehot_dtype == torch.bfloat16 and torch.cuda.is_bf16_supported() else torch.float16
    return torch.autocast(device_type="cuda", dtype=autocast_dtype)


@torch.inference_mode()
def run_full_reconstruction(
    model: torch.nn.Module,
    frames: np.ndarray,
    *,
    num_colors: int,
    device: torch.device,
    onehot_dtype: torch.dtype,
    use_autocast: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    frame_tensor = torch.from_numpy(frames).unsqueeze(0).to(device)
    one_hot = frames_to_one_hot(frame_tensor, num_colors, onehot_dtype)
    with autocast_context(device, use_autocast, onehot_dtype):
        outputs = model(one_hot, sample_posterior=False)
    return outputs.logits.float().cpu(), outputs.posterior_mean.float().cpu()


@torch.inference_mode()
def run_streaming_reconstruction(
    model: torch.nn.Module,
    frames: np.ndarray,
    *,
    num_colors: int,
    device: torch.device,
    onehot_dtype: torch.dtype,
    use_autocast: bool,
    chunk_frames: int,
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    if not hasattr(model, "init_encode_stream_state") or not hasattr(model, "encode_stream"):
        raise TypeError("Loaded autoencoder does not expose encode_stream")
    if not hasattr(model, "init_decode_stream_state") or not hasattr(model, "decode_stream"):
        raise TypeError("Loaded autoencoder does not expose decode_stream; true streaming decode cannot be visualized")

    encode_state = model.init_encode_stream_state()
    decode_state = model.init_decode_stream_state()
    logits_parts: list[torch.Tensor] = []
    latent_parts: list[torch.Tensor] = []
    chunk_boundaries: list[int] = []

    total_frames = int(frames.shape[0])
    for start_frame in range(0, total_frames, chunk_frames):
        end_frame = min(start_frame + chunk_frames, total_frames)
        is_final = end_frame >= total_frames
        chunk = torch.from_numpy(frames[start_frame:end_frame]).unsqueeze(0).to(device)
        one_hot = frames_to_one_hot(chunk, num_colors, onehot_dtype)
        with autocast_context(device, use_autocast, onehot_dtype):
            mean, _logvar, encode_state = model.encode_stream(one_hot, encode_state, final=is_final)
            if mean.shape[2] == 0:
                logits = mean.new_empty((mean.shape[0], num_colors, 0, frames.shape[1], frames.shape[2]))
            else:
                logits, decode_state = model.decode_stream(mean, decode_state)
        if logits.shape[2] > 0:
            logits_parts.append(logits.float().cpu())
        if mean.shape[2] > 0:
            latent_parts.append(mean.float().cpu())
        chunk_boundaries.append(end_frame)

    if not logits_parts:
        raise RuntimeError("Streaming reconstruction produced no output frames")
    stream_logits = torch.cat(logits_parts, dim=2)[:, :, :total_frames]
    stream_latents = torch.cat(latent_parts, dim=2) if latent_parts else torch.empty(1, 0, 0, 0, 0)
    return stream_logits, stream_latents, chunk_boundaries


def run_autoencoder(
    model: torch.nn.Module,
    frames: np.ndarray,
    *,
    num_colors: int,
    device: torch.device,
    onehot_dtype: torch.dtype,
    use_autocast: bool,
    chunk_frames: int,
) -> StreamingResult:
    full_logits, full_latents = run_full_reconstruction(
        model,
        frames,
        num_colors=num_colors,
        device=device,
        onehot_dtype=onehot_dtype,
        use_autocast=use_autocast,
    )
    stream_logits, stream_latents, chunk_boundaries = run_streaming_reconstruction(
        model,
        frames,
        num_colors=num_colors,
        device=device,
        onehot_dtype=onehot_dtype,
        use_autocast=use_autocast,
        chunk_frames=chunk_frames,
    )
    return StreamingResult(
        full_indices=full_logits.argmax(dim=1)[0].numpy().astype(np.uint8),
        stream_indices=stream_logits.argmax(dim=1)[0].numpy().astype(np.uint8),
        full_latents=full_latents[0],
        stream_latents=stream_latents[0],
        chunk_boundaries=chunk_boundaries,
    )


def mask_overlay(base_rgb: np.ndarray, mask: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
    image = (base_rgb.astype(np.float32) * 0.35).astype(np.uint8)
    image[mask] = np.asarray(color, dtype=np.uint8)
    return image


def build_visual_arrays(frames: np.ndarray, result: StreamingResult, palette_rgb: np.ndarray) -> dict[str, np.ndarray]:
    target_rgb = palette_rgb[frames]
    stream_rgb = palette_rgb[result.stream_indices]
    full_rgb = palette_rgb[result.full_indices]
    stream_error = result.stream_indices != frames
    full_error = result.full_indices != frames
    stream_full_diff = result.stream_indices != result.full_indices
    return {
        "target_rgb": target_rgb,
        "stream_rgb": stream_rgb,
        "full_rgb": full_rgb,
        "stream_error_rgb": np.stack([mask_overlay(target_rgb[index], stream_error[index], (255, 60, 60)) for index in range(len(frames))]),
        "full_error_rgb": np.stack([mask_overlay(target_rgb[index], full_error[index], (70, 150, 255)) for index in range(len(frames))]),
        "stream_full_diff_rgb": np.stack([mask_overlay(target_rgb[index], stream_full_diff[index], (255, 190, 70)) for index in range(len(frames))]),
        "stream_error_rate": stream_error.reshape(len(frames), -1).mean(axis=1),
        "full_error_rate": full_error.reshape(len(frames), -1).mean(axis=1),
        "stream_full_diff_rate": stream_full_diff.reshape(len(frames), -1).mean(axis=1),
    }


def compose_gif_frame(arrays: dict[str, np.ndarray], frame_index: int) -> np.ndarray:
    top = np.concatenate(
        [arrays["target_rgb"][frame_index], arrays["stream_rgb"][frame_index], arrays["full_rgb"][frame_index]],
        axis=1,
    )
    bottom = np.concatenate(
        [arrays["stream_error_rgb"][frame_index], arrays["full_error_rgb"][frame_index], arrays["stream_full_diff_rgb"][frame_index]],
        axis=1,
    )
    return np.concatenate([top, bottom], axis=0)


def save_gif(path: Path, arrays: dict[str, np.ndarray], fps: float) -> None:
    duration_ms = max(1, int(round(1000.0 / fps)))
    pil_frames = [Image.fromarray(compose_gif_frame(arrays, index)) for index in range(len(arrays["target_rgb"]))]
    pil_frames[0].save(path, save_all=True, append_images=pil_frames[1:], duration=duration_ms, loop=0)


def show_viewer(clip: Clip, arrays: dict[str, np.ndarray], result: StreamingResult, fps: float) -> None:
    frame_count = int(arrays["target_rgb"].shape[0])
    fig = plt.figure(figsize=(12.5, 8.5))
    grid = fig.add_gridspec(3, 3, height_ratios=[1.0, 1.0, 0.45], hspace=0.18, wspace=0.05)
    panel_specs = [
        ("Input", "target_rgb", (0, 0)),
        ("Streaming", "stream_rgb", (0, 1)),
        ("Full Clip", "full_rgb", (0, 2)),
        ("Stream Error", "stream_error_rgb", (1, 0)),
        ("Full Error", "full_error_rgb", (1, 1)),
        ("Stream vs Full", "stream_full_diff_rgb", (1, 2)),
    ]
    image_artists = []
    for title, key, location in panel_specs:
        axis = fig.add_subplot(grid[location[0], location[1]])
        artist = axis.imshow(arrays[key][0], interpolation="nearest")
        axis.set_title(title, fontsize=10)
        style_image_axes(axis)
        image_artists.append((artist, key))

    metric_axis = fig.add_subplot(grid[2, :])
    x_values = np.arange(frame_count)
    metric_axis.plot(x_values, arrays["stream_error_rate"] * 100.0, color="#e25555", label="stream error")
    metric_axis.plot(x_values, arrays["full_error_rate"] * 100.0, color="#4b8bd6", label="full error")
    metric_axis.plot(x_values, arrays["stream_full_diff_rate"] * 100.0, color="#d69a35", label="stream/full diff")
    for boundary in result.chunk_boundaries[:-1]:
        metric_axis.axvline(boundary - 0.5, color="#777777", linewidth=0.8, alpha=0.45)
    cursor_line = metric_axis.axvline(0, color="#f5f5f5", linewidth=1.2)
    metric_axis.set_xlim(0, max(frame_count - 1, 1))
    metric_axis.set_ylim(0, max(1.0, float(arrays["stream_error_rate"].max() * 100.0), float(arrays["full_error_rate"].max() * 100.0)))
    metric_axis.set_ylabel("pixels (%)")
    metric_axis.legend(loc="upper right", fontsize=8)
    metric_axis.grid(True, alpha=0.25)

    plt.subplots_adjust(bottom=0.14, top=0.92)
    title = fig.suptitle("", fontsize=11)
    slider_axis = fig.add_axes([0.22, 0.055, 0.48, 0.035])
    slider = Slider(slider_axis, "Frame", 0, frame_count - 1, valinit=0, valstep=1, valfmt="%d")
    style_widget(slider)
    enable_slider_scroll(slider)
    play_axis = fig.add_axes([0.73, 0.047, 0.08, 0.045])
    play_button = Button(play_axis, "Play")
    style_widget(play_button)
    save_axis = fig.add_axes([0.82, 0.047, 0.1, 0.045])
    save_button = Button(save_axis, "Save GIF")
    style_widget(save_button)

    state = {"playing": False}

    def update(frame_index: int) -> None:
        frame_index = int(frame_index) % frame_count
        for artist, key in image_artists:
            artist.set_data(arrays[key][frame_index])
        cursor_line.set_xdata([frame_index, frame_index])
        title.set_text(
            f"{clip.label} [{clip.start_frame + frame_index}]  "
            f"stream err {arrays['stream_error_rate'][frame_index] * 100.0:.2f}%  "
            f"full err {arrays['full_error_rate'][frame_index] * 100.0:.2f}%  "
            f"stream/full {arrays['stream_full_diff_rate'][frame_index] * 100.0:.2f}%"
        )
        fig.canvas.draw_idle()

    def on_slider(value: float) -> None:
        update(int(value))

    slider.on_changed(on_slider)

    interval_ms = max(1, int(round(1000.0 / fps)))

    def animation_step(_frame_number: int) -> None:
        if state["playing"]:
            slider.set_val((int(slider.val) + 1) % frame_count)

    animation = FuncAnimation(fig, animation_step, interval=interval_ms, cache_frame_data=False)

    def on_play(_event) -> None:
        state["playing"] = not state["playing"]
        play_button.label.set_text("Pause" if state["playing"] else "Play")
        if state["playing"]:
            animation.event_source.start()
        else:
            animation.event_source.stop()

    def on_save(_event) -> None:
        output_path = Path(f"streaming_autoencoder_{Path(clip.label).stem}.gif")
        save_gif(output_path, arrays, fps)
        save_button.label.set_text("Saved")
        print(f"Saved {output_path}")

    play_button.on_clicked(on_play)
    save_button.on_clicked(on_save)
    update(0)
    animation.event_source.stop()
    plt.show()


def summarize_latents(full_latents: torch.Tensor, stream_latents: torch.Tensor) -> str:
    latent_frames = min(int(full_latents.shape[1]), int(stream_latents.shape[1]))
    if latent_frames == 0:
        return "latent diff unavailable"
    diff = (full_latents[:, :latent_frames] - stream_latents[:, :latent_frames]).abs()
    return f"latent mae={float(diff.mean()):.6f}, latent max={float(diff.max()):.6f}"


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    device = resolve_device(args.device)
    checkpoint_path = resolve_checkpoint_path(args.checkpoint, prefer_best=args.best)
    config_path = resolve_config_path(checkpoint_path, args.config)

    palette_info = load_palette_info(args.data_dir)
    palette_rgb = np.asarray(palette_info["colors_rgb"], dtype=np.uint8)
    if palette_rgb.ndim != 2 or palette_rgb.shape[1] != 3:
        raise ValueError("palette.json must contain colors_rgb as (N, 3)")

    with config_path.open() as handle:
        config = json.load(handle)
    configured_num_colors = int(dict(config.get("data", {})).get("num_colors", palette_rgb.shape[0]))
    if configured_num_colors != int(palette_rgb.shape[0]):
        raise ValueError(f"Config expects {configured_num_colors} colors, palette has {palette_rgb.shape[0]}")

    clip = load_clip(args, rng)
    model, summary = load_video_vae(
        checkpoint_path=checkpoint_path,
        config_path=config_path,
        num_colors=int(palette_rgb.shape[0]),
        device=device,
    )
    if args.frame_size != 224:
        raise SystemExit("Current Video VAE models expect 224x224 frames; omit --frame-size or use --frame-size 224")

    onehot_dtype = dtype_from_name(args.onehot_dtype)
    autocast_enabled = bool(args.autocast and device.type == "cuda")
    if not autocast_enabled and onehot_dtype != torch.float32:
        print(f"Using float32 one-hot without CUDA autocast; requested {args.onehot_dtype} was adjusted")
        onehot_dtype = torch.float32
    elif autocast_enabled and onehot_dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        print("CUDA bfloat16 autocast is not supported; using float16 one-hot instead")
        onehot_dtype = torch.float16

    print(f"Checkpoint: {checkpoint_path}")
    print(f"Config: {config_path}")
    print(f"Model: {summary}")
    print(f"Clip: {clip.label} start={clip.start_frame} frames={len(clip.frames)}")
    print(f"Device: {device}, onehot_dtype={onehot_dtype}, autocast={autocast_enabled}")

    result = run_autoencoder(
        model,
        clip.frames,
        num_colors=int(palette_rgb.shape[0]),
        device=device,
        onehot_dtype=onehot_dtype,
        use_autocast=autocast_enabled,
        chunk_frames=args.stream_chunk_frames,
    )
    arrays = build_visual_arrays(clip.frames, result, palette_rgb)
    print(
        f"Mean pixel error: stream={arrays['stream_error_rate'].mean() * 100.0:.3f}% "
        f"full={arrays['full_error_rate'].mean() * 100.0:.3f}% "
        f"stream/full={arrays['stream_full_diff_rate'].mean() * 100.0:.3f}%"
    )
    print(summarize_latents(result.full_latents, result.stream_latents))

    if args.save_gif is not None:
        output_path = Path(args.save_gif)
        save_gif(output_path, arrays, args.fps)
        print(f"Saved {output_path}")
    if not args.no_show:
        show_viewer(clip, arrays, result, args.fps)


if __name__ == "__main__":
    main()