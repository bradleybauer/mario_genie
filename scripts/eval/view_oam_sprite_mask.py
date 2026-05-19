#!/usr/bin/env python3
"""Visualize an OAM-derived sprite mask snippet from a normalized dataset.

The viewer samples a random normalized recording and snippet start frame,
reconstructs RGB frames from palette.json, rasterizes OAM bytes into coarse
rectangle masks, and animates the frame, mask, and overlay over time.

Usage:
    python scripts/eval/view_oam_sprite_mask.py
    python scripts/eval/view_oam_sprite_mask.py --seed 0 --no-show --save /tmp/oam_mask.gif
    python scripts/eval/view_oam_sprite_mask.py --recording sample.npz --frame-index 12
    python scripts/eval/view_oam_sprite_mask.py --allow-ram-fallback
    python scripts/eval/view_oam_sprite_mask.py --raw-data-dir data/raw
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.normalized_dataset import load_palette_info
from src.data.oam_sprite_mask import (
    align_nes_mask_to_normalized_frame,
    count_visible_oam_sprites,
    extract_oam_frame,
    load_oam_from_raw_ram,
    rasterize_oam_rectangles,
)

DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "normalized"
DEFAULT_RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_SNIPPET_FRAMES = 16
DEFAULT_PLAYBACK_FPS = 12.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Directory containing normalized .npz files and palette.json.",
    )
    parser.add_argument(
        "--recording",
        type=str,
        default=None,
        help="Specific .npz filename to use. Default: choose one at random.",
    )
    parser.add_argument(
        "--frame-index",
        type=int,
        default=None,
        help="Snippet start frame inside the recording. Default: choose one at random.",
    )
    parser.add_argument(
        "--snippet-frames",
        type=int,
        default=DEFAULT_SNIPPET_FRAMES,
        help="Number of frames to animate in the snippet.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for recording/frame sampling.",
    )
    parser.add_argument(
        "--oam-key",
        type=str,
        default="auto",
        help="NPZ array key containing true OAM bytes. Default: auto-detect.",
    )
    parser.add_argument(
        "--allow-ram-fallback",
        action="store_true",
        help="Use CPU RAM 0x0200-0x02ff when the normalized RAM metadata contains it.",
    )
    parser.add_argument(
        "--raw-data-dir",
        type=Path,
        default=DEFAULT_RAW_DATA_DIR,
        help="Directory containing raw .ram.npy sidecars for raw-RAM OAM fallback.",
    )
    parser.add_argument(
        "--no-raw-ram-fallback",
        action="store_true",
        help="Disable fallback to the matching raw .ram.npy file when normalized OAM is unavailable.",
    )
    parser.add_argument(
        "--sprite-height",
        type=int,
        choices=(8, 16),
        default=16,
        help="Sprite rectangle height to use when PPU sprite size is unavailable.",
    )
    parser.add_argument(
        "--dilate",
        type=int,
        default=0,
        help="Square dilation radius in native NES pixels.",
    )
    parser.add_argument(
        "--include-y-zero",
        action="store_true",
        help="Include OAM entries with raw Y=0 instead of treating them as empty padding.",
    )
    parser.add_argument(
        "--overlay-alpha",
        type=float,
        default=0.45,
        help="Red overlay strength in [0, 1].",
    )
    parser.add_argument(
        "--playback-fps",
        type=float,
        default=None,
        help="Animation playback rate. Default: use video_fps from the recording when available, else 12.",
    )
    parser.add_argument(
        "--save",
        type=Path,
        default=None,
        help="Optional path to save the visualization. Use .gif or .mp4 for animation output.",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Do not open an interactive matplotlib window.",
    )
    return parser.parse_args()


def load_palette(data_dir: Path) -> np.ndarray:
    palette_info = load_palette_info(data_dir)
    colors = np.asarray(palette_info["colors_rgb"], dtype=np.uint8)
    if colors.ndim != 2 or colors.shape[1] != 3:
        raise ValueError(f"Invalid palette RGB data in {data_dir / 'palette.json'}")
    return colors


def choose_recording(data_dir: Path, recording_name: str | None, rng: np.random.Generator) -> Path:
    npz_files = sorted(data_dir.glob("*.npz"))
    if not npz_files:
        raise FileNotFoundError(f"No normalized .npz files found in {data_dir}")
    if recording_name is None:
        return npz_files[int(rng.integers(len(npz_files)))]

    recording_path = data_dir / recording_name
    if recording_path.exists():
        return recording_path

    matches = [path for path in npz_files if path.name == recording_name]
    if matches:
        return matches[0]

    raise FileNotFoundError(f"Recording not found: {recording_name}")


def choose_snippet_start(
    num_frames: int,
    snippet_frames: int,
    frame_index: int | None,
    rng: np.random.Generator,
) -> int:
    if num_frames <= 0:
        raise ValueError("Recording has no frames")
    if snippet_frames <= 0:
        raise ValueError("snippet-frames must be positive")
    if num_frames < snippet_frames:
        raise ValueError(
            f"Recording has only {num_frames} frames, fewer than requested snippet length {snippet_frames}"
        )

    max_start = num_frames - snippet_frames
    if frame_index is None:
        return int(rng.integers(max_start + 1))
    if not 0 <= frame_index <= max_start:
        raise IndexError(f"frame-index must be in [0, {max_start}], got {frame_index}")
    return frame_index


def blend_overlay(rgb: np.ndarray, mask: np.ndarray, alpha: float) -> np.ndarray:
    alpha = float(np.clip(alpha, 0.0, 1.0))
    overlay = rgb.astype(np.float32).copy()
    red = np.array([255.0, 48.0, 48.0], dtype=np.float32)
    overlay[mask] = overlay[mask] * (1.0 - alpha) + red * alpha
    return np.clip(overlay, 0, 255).astype(np.uint8)


def build_animation(
    animation,
    plt,
    *,
    recording_name: str,
    start_frame_index: int,
    oam_source: str,
    rgb_frames: np.ndarray,
    mask_frames: np.ndarray,
    overlay_frames: np.ndarray,
    visible_sprites: list[int],
    mask_coverage: list[float],
    playback_fps: float,
):
    from src.plot_style import style_image_axes

    figure, axes = plt.subplots(1, 3, figsize=(12, 4.5))
    frame_artist = axes[0].imshow(rgb_frames[0], interpolation="nearest")
    axes[0].set_title("Frame")

    mask_artist = axes[1].imshow(mask_frames[0], cmap="magma", interpolation="nearest", vmin=0, vmax=1)
    axes[1].set_title("Aligned OAM Mask")

    overlay_artist = axes[2].imshow(overlay_frames[0], interpolation="nearest")
    axes[2].set_title("Overlay")

    for axis in axes:
        axis.set_xticks([])
        axis.set_yticks([])
        style_image_axes(axis)

    def _title(frame_offset: int) -> str:
        frame_index = start_frame_index + frame_offset
        return (
            f"{recording_name} | frame {frame_index} | OAM source {oam_source} | "
            f"visible sprites {visible_sprites[frame_offset]} | mask {mask_coverage[frame_offset]:.2f}% | "
            f"snippet {frame_offset + 1}/{len(rgb_frames)}"
        )

    figure.suptitle(_title(0))
    figure.tight_layout()

    def _update(frame_offset: int):
        frame_artist.set_data(rgb_frames[frame_offset])
        mask_artist.set_data(mask_frames[frame_offset])
        overlay_artist.set_data(overlay_frames[frame_offset])
        figure._suptitle.set_text(_title(frame_offset))
        return frame_artist, mask_artist, overlay_artist

    anim = animation.FuncAnimation(
        figure,
        _update,
        frames=len(rgb_frames),
        interval=1000.0 / max(playback_fps, 1e-6),
        blit=False,
        repeat=True,
    )
    return figure, anim


def save_visualization(save_path: Path, *, figure, anim, playback_fps: float) -> str:
    suffix = save_path.suffix.lower()
    save_path.parent.mkdir(parents=True, exist_ok=True)

    if suffix == ".gif":
        from matplotlib.animation import PillowWriter

        anim.save(str(save_path), writer=PillowWriter(fps=playback_fps))
        return "animation"

    if suffix in {".mp4", ".m4v"}:
        from matplotlib.animation import FFMpegWriter

        anim.save(str(save_path), writer=FFMpegWriter(fps=playback_fps))
        return "animation"

    figure.savefig(save_path, bbox_inches="tight")
    return "image"


def main() -> None:
    args = parse_args()
    if args.no_show:
        matplotlib.use("Agg")
    else:
        matplotlib.use("TkAgg")

    from matplotlib import animation
    import matplotlib.pyplot as plt

    from src.plot_style import apply_plot_style

    apply_plot_style()

    rng = np.random.default_rng(args.seed)
    data_dir = args.data_dir.expanduser().resolve()
    raw_data_dir = args.raw_data_dir.expanduser().resolve()
    palette = load_palette(data_dir)
    recording_path = choose_recording(data_dir, args.recording, rng)

    with np.load(recording_path, mmap_mode="r") as data:
        if "frames" not in data.files:
            raise KeyError(f"{recording_path.name} is missing the 'frames' array")
        frames = data["frames"]
        num_frames = int(frames.shape[0])
        start_frame_index = choose_snippet_start(
            num_frames,
            args.snippet_frames,
            args.frame_index,
            rng,
        )
        end_frame_index = start_frame_index + args.snippet_frames
        frame_snippet = np.asarray(frames[start_frame_index:end_frame_index], dtype=np.uint8)
        if int(frame_snippet.max()) >= len(palette):
            raise ValueError(
                f"Frame snippet uses palette index {int(frame_snippet.max())}, but palette has only {len(palette)} colors"
            )
        rgb_frames = palette[frame_snippet]
        recording_fps = (
            float(np.asarray(data["video_fps"]).item())
            if "video_fps" in data.files
            else DEFAULT_PLAYBACK_FPS
        )
        try:
            oam_frames = [
                extract_oam_frame(
                    data,
                    frame_index,
                    data_dir=data_dir,
                    oam_key=args.oam_key,
                    allow_ram_fallback=args.allow_ram_fallback,
                )
                for frame_index in range(start_frame_index, end_frame_index)
            ]
            oam_source = oam_frames[0].source
            oam_values = np.stack([oam_frame.values for oam_frame in oam_frames], axis=0)
        except (KeyError, ValueError) as normalized_error:
            if args.no_raw_ram_fallback:
                raise
            raw_ram_path = raw_data_dir / f"{recording_path.stem}.ram.npy"
            if not raw_ram_path.is_file():
                raise FileNotFoundError(f"Raw RAM sidecar not found: {raw_ram_path}") from normalized_error
            raw_ram = np.load(raw_ram_path, mmap_mode="r")
            oam_values = np.asarray(
                raw_ram[start_frame_index:end_frame_index, 0x0200:0x0300],
                dtype=np.uint8,
            )
            oam_source = f"{raw_ram_path.name}:0x0200-0x02ff"
            print(f"Normalized OAM unavailable ({normalized_error}); using raw RAM fallback.")

    mask_frames = []
    overlay_frames = []
    visible_sprites = []
    mask_coverage = []
    for frame_offset, oam_frame in enumerate(oam_values):
        mask_native = rasterize_oam_rectangles(
            oam_frame,
            sprite_height=args.sprite_height,
            dilation=args.dilate,
            skip_zero_y=not args.include_y_zero,
        )
        mask_aligned = align_nes_mask_to_normalized_frame(mask_native, rgb_frames[frame_offset].shape[:2])
        overlay = blend_overlay(rgb_frames[frame_offset], mask_aligned, args.overlay_alpha)
        mask_frames.append(mask_aligned)
        overlay_frames.append(overlay)
        visible_sprites.append(
            count_visible_oam_sprites(
                oam_frame,
                skip_zero_y=not args.include_y_zero,
            )
        )
        mask_coverage.append(float(mask_aligned.mean() * 100.0))

    playback_fps = float(args.playback_fps) if args.playback_fps is not None else recording_fps
    figure, anim = build_animation(
        animation,
        plt,
        recording_name=recording_path.name,
        start_frame_index=start_frame_index,
        oam_source=oam_source,
        rgb_frames=rgb_frames,
        mask_frames=np.asarray(mask_frames, dtype=bool),
        overlay_frames=np.asarray(overlay_frames, dtype=np.uint8),
        visible_sprites=visible_sprites,
        mask_coverage=mask_coverage,
        playback_fps=playback_fps,
    )

    print(f"Recording: {recording_path.name}")
    print(f"Frame range: {start_frame_index}-{end_frame_index - 1}")
    print(f"Snippet frames: {args.snippet_frames}")
    print(f"Playback fps: {playback_fps:.2f}")
    print(f"OAM source: {oam_source}")
    print(f"Visible sprites: min={min(visible_sprites)} max={max(visible_sprites)}")
    print(
        f"Mask coverage: min={min(mask_coverage):.2f}% max={max(mask_coverage):.2f}% "
        f"mean={float(np.mean(mask_coverage)):.2f}%"
    )

    if args.save is not None:
        saved_kind = save_visualization(args.save, figure=figure, anim=anim, playback_fps=playback_fps)
        print(f"Saved {saved_kind}: {args.save}")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()