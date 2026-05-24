#!/usr/bin/env python3
"""Play back a normalized recording (.npz) with audio, action, and RAM overlays.

Usage:
    python scripts/eval/play_normalized_recording.py
    python scripts/eval/play_normalized_recording.py data/normalized/example.npz
    python scripts/eval/play_normalized_recording.py --recording example.npz
    python scripts/eval/play_normalized_recording.py --random --scale 4
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pygame

PROJECT_ROOT = Path(__file__).resolve().parents[2]
project_root_str = str(PROJECT_ROOT)
if project_root_str not in sys.path:
    sys.path.insert(0, project_root_str)

from src.data.ram_viz import (  # noqa: E402
    RAM_CELL,
    RAM_COLS,
    RAM_ROWS,
    RAM_SIZE,
    RAMGridRenderer,
    draw_ram_region_labels,
)
from src.data.oam_sprite_mask import (  # noqa: E402
    align_nes_mask_to_normalized_frame,
    resize_mask_nearest,
)

DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "normalized"
DEFAULT_SCALE = 3
DEFAULT_FPS = 60.0
HUD_HEIGHT = 36

BUTTON_SIZE = 20
BUTTON_GAP = 2
BUTTON_STEP = BUTTON_SIZE + BUTTON_GAP
CONTROLLER_WIDTH = 190


@dataclass
class NormalizedRecording:
    path: Path
    data_dir: Path
    frames: np.ndarray
    actions: np.ndarray | None
    ram: np.ndarray | None
    sprite_mask: np.ndarray | None
    sprite_mask_path: Path | None
    audio: np.ndarray | None
    audio_lengths: np.ndarray | None
    audio_sample_rate: int
    video_fps: float
    palette: np.ndarray
    action_values: np.ndarray | None
    kept_ram_addresses: np.ndarray | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "path",
        nargs="?",
        type=Path,
        help="Path to a normalized .npz file, or a normalized dataset directory.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Directory containing normalized .npz files and metadata JSONs.",
    )
    parser.add_argument(
        "--recording",
        type=str,
        default=None,
        help="Recording filename to play when using --data-dir or a directory path.",
    )
    parser.add_argument(
        "--random",
        action="store_true",
        help="Choose a random recording when no exact recording is provided.",
    )
    parser.add_argument(
        "--scale",
        type=int,
        default=DEFAULT_SCALE,
        help=f"Video scale factor (default: {DEFAULT_SCALE}).",
    )
    parser.add_argument(
        "--ram-scale",
        type=int,
        default=1,
        help="RAM grid scale multiplier (default: 1).",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=None,
        help="Optional playback FPS override. Disables audio sync.",
    )
    parser.add_argument(
        "--start-frame",
        type=int,
        default=0,
        help="Frame index to start from (default: 0).",
    )
    parser.add_argument(
        "--no-audio",
        action="store_true",
        help="Disable normalized audio playback.",
    )
    parser.add_argument(
        "--no-sprite-mask",
        action="store_true",
        help="Disable sprite mask overlay when a .sprite_mask.npy sidecar is present.",
    )
    parser.add_argument(
        "--sprite-mask-alpha",
        type=float,
        default=0.45,
        help="Sprite mask overlay opacity in [0, 1] (default: 0.45).",
    )
    args = parser.parse_args()
    if args.scale < 1:
        raise SystemExit("--scale must be at least 1")
    if args.ram_scale < 1:
        raise SystemExit("--ram-scale must be at least 1")
    if args.fps is not None and args.fps <= 0:
        raise SystemExit("--fps must be positive")
    if args.start_frame < 0:
        raise SystemExit("--start-frame must be non-negative")
    if not 0 <= args.sprite_mask_alpha <= 1:
        raise SystemExit("--sprite-mask-alpha must be in [0, 1]")
    return args


def load_json(path: Path) -> dict | None:
    if not path.is_file():
        return None
    with path.open() as handle:
        return json.load(handle)


def load_palette(data_dir: Path) -> np.ndarray:
    palette_info = load_json(data_dir / "palette.json")
    if palette_info is None:
        raise FileNotFoundError(f"Missing palette.json in {data_dir}")
    palette = np.asarray(palette_info["colors_rgb"], dtype=np.uint8)
    if palette.ndim != 2 or palette.shape[1] != 3:
        raise ValueError(f"Invalid colors_rgb in {data_dir / 'palette.json'}")
    return palette


def load_action_values(data_dir: Path) -> np.ndarray | None:
    action_info = load_json(data_dir / "actions.json")
    if action_info is None or "reduced_to_original_value" not in action_info:
        return None
    return np.asarray(action_info["reduced_to_original_value"], dtype=np.int64)


def load_kept_ram_addresses(data_dir: Path) -> np.ndarray | None:
    ram_info = load_json(data_dir / "ram_addresses.json")
    if ram_info is None or "kept_addresses" not in ram_info:
        return None
    addresses = [int(address, 16) if isinstance(address, str) else int(address) for address in ram_info["kept_addresses"]]
    return np.asarray(addresses, dtype=np.int64)


def sprite_mask_sidecar_path(recording_path: Path) -> Path:
    return recording_path.parent / f"{recording_path.stem}.sprite_mask.npy"


def choose_recording(data_dir: Path, recording_name: str | None, random_choice: bool) -> Path:
    npz_files = sorted(data_dir.glob("*.npz"))
    if not npz_files:
        raise FileNotFoundError(f"No normalized .npz files found in {data_dir}")

    if recording_name is not None:
        candidate = Path(recording_name).expanduser()
        if candidate.is_file():
            return candidate.resolve()
        exact_name = recording_name if recording_name.endswith(".npz") else f"{recording_name}.npz"
        exact_path = data_dir / exact_name
        if exact_path.is_file():
            return exact_path.resolve()
        matches = [path for path in npz_files if path.name == recording_name or path.stem == recording_name]
        if matches:
            return matches[0].resolve()
        raise FileNotFoundError(f"Recording not found: {recording_name}")

    if random_choice:
        rng = np.random.default_rng()
        return npz_files[int(rng.integers(len(npz_files)))].resolve()
    return npz_files[0].resolve()


def resolve_recording_path(
    path_arg: Path | None,
    data_dir_arg: Path,
    recording_name: str | None,
    random_choice: bool,
) -> tuple[Path, Path]:
    data_dir = data_dir_arg.expanduser().resolve()
    if path_arg is None:
        recording_path = choose_recording(data_dir, recording_name, random_choice)
        return recording_path, recording_path.parent

    path = path_arg.expanduser()
    if path.is_dir():
        recording_path = choose_recording(path.resolve(), recording_name, random_choice)
        return recording_path, recording_path.parent
    if path.is_file():
        return path.resolve(), path.resolve().parent

    if path.suffix == ".npz":
        candidate = data_dir / path.name
        if candidate.is_file():
            return candidate.resolve(), candidate.resolve().parent
    if path.parent == Path("."):
        recording_path = choose_recording(data_dir, path.name, random_choice=False)
        return recording_path, recording_path.parent
    raise FileNotFoundError(f"Recording path not found: {path_arg}")


def load_recording(
    path_arg: Path | None,
    data_dir_arg: Path,
    recording_name: str | None,
    random_choice: bool,
) -> NormalizedRecording:
    recording_path, data_dir = resolve_recording_path(path_arg, data_dir_arg, recording_name, random_choice)
    palette = load_palette(data_dir)
    action_values = load_action_values(data_dir)
    kept_ram_addresses = load_kept_ram_addresses(data_dir)

    with np.load(recording_path) as data:
        if "frames" not in data.files:
            raise ValueError(f"{recording_path.name} is missing the 'frames' array")
        frames = np.asarray(data["frames"], dtype=np.uint8)
        actions = np.asarray(data["actions"], dtype=np.uint8) if "actions" in data.files else None
        ram = np.asarray(data["ram"], dtype=np.uint8) if "ram" in data.files else None
        sprite_mask = np.asarray(data["sprite_mask"], dtype=bool) if "sprite_mask" in data.files else None
        sprite_mask_path = recording_path if sprite_mask is not None else None
        audio = np.asarray(data["audio"], dtype=np.int16) if "audio" in data.files else None
        audio_lengths = np.asarray(data["audio_lengths"], dtype=np.int64) if "audio_lengths" in data.files else None
        audio_sample_rate = int(np.asarray(data["audio_sample_rate"]).item()) if "audio_sample_rate" in data.files else 24000
        video_fps = float(np.asarray(data["video_fps"]).item()) if "video_fps" in data.files else DEFAULT_FPS

    sidecar_path = sprite_mask_sidecar_path(recording_path)
    if sprite_mask is None and sidecar_path.is_file():
        sprite_mask = np.load(sidecar_path, mmap_mode="r")
        sprite_mask_path = sidecar_path

    if frames.ndim != 3:
        raise ValueError(f"Expected frames shape (T, H, W), got {frames.shape}")
    frame_count = int(frames.shape[0])
    if frame_count == 0:
        raise ValueError(f"{recording_path.name} has no frames")
    if int(frames.max()) >= len(palette):
        raise ValueError(f"{recording_path.name} contains palette indices outside palette.json")

    for array_name, array_value in [("actions", actions), ("ram", ram), ("audio", audio), ("audio_lengths", audio_lengths)]:
        if array_value is not None and len(array_value) != frame_count:
            raise ValueError(
                f"{recording_path.name} has {frame_count} frames but {len(array_value)} {array_name} rows"
            )

    if sprite_mask is not None:
        if sprite_mask.ndim != 3:
            raise ValueError(f"Expected sprite mask shape (T, H, W), got {sprite_mask.shape}")
        if len(sprite_mask) != frame_count:
            raise ValueError(
                f"{recording_path.name} has {frame_count} frames but {len(sprite_mask)} sprite mask rows"
            )

    if ram is not None and kept_ram_addresses is not None and ram.ndim == 2:
        if ram.shape[1] != len(kept_ram_addresses):
            raise ValueError(
                f"RAM has {ram.shape[1]} columns but ram_addresses.json lists {len(kept_ram_addresses)} addresses"
            )

    return NormalizedRecording(
        path=recording_path,
        data_dir=data_dir,
        frames=frames,
        actions=actions,
        ram=ram,
        sprite_mask=sprite_mask,
        sprite_mask_path=sprite_mask_path,
        audio=audio,
        audio_lengths=audio_lengths,
        audio_sample_rate=audio_sample_rate,
        video_fps=video_fps,
        palette=palette,
        action_values=action_values,
        kept_ram_addresses=kept_ram_addresses,
    )


def write_audio_wav(
    audio: np.ndarray,
    audio_lengths: np.ndarray | None,
    sample_rate: int,
    start_frame: int,
) -> Path:
    temp_file = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    temp_path = Path(temp_file.name)
    temp_file.close()

    with wave.open(str(temp_path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        for frame_index in range(start_frame, len(audio)):
            chunk = np.asarray(audio[frame_index], dtype=np.int16).reshape(-1)
            if audio_lengths is not None:
                valid_length = max(0, min(int(audio_lengths[frame_index]), len(chunk)))
                chunk = chunk[:valid_length]
            if len(chunk):
                wav_file.writeframes(np.ascontiguousarray(chunk).tobytes())
    return temp_path


def draw_rect_button(
    surface: pygame.Surface,
    font: pygame.font.Font,
    label: str,
    pos_x: int,
    pos_y: int,
    pressed: bool,
    width: int = BUTTON_SIZE,
    height: int = BUTTON_SIZE,
) -> None:
    background = (255, 255, 100) if pressed else (45, 45, 50)
    foreground = (0, 0, 0) if pressed else (90, 90, 90)
    pygame.draw.rect(surface, background, (pos_x, pos_y, width, height), border_radius=3)
    text = font.render(label, True, foreground)
    surface.blit(text, (pos_x + (width - text.get_width()) // 2, pos_y + (height - text.get_height()) // 2))


def draw_circle_button(
    surface: pygame.Surface,
    font: pygame.font.Font,
    label: str,
    center_x: int,
    center_y: int,
    pressed: bool,
) -> None:
    radius = BUTTON_SIZE // 2
    background = (230, 60, 60) if pressed else (45, 45, 50)
    foreground = (255, 255, 255) if pressed else (90, 90, 90)
    pygame.draw.circle(surface, background, (center_x, center_y), radius)
    text = font.render(label, True, foreground)
    surface.blit(text, (center_x - text.get_width() // 2, center_y - text.get_height() // 2))


def input_value(input_frame: np.ndarray | np.generic | int) -> int:
    values = np.asarray(input_frame, dtype=np.uint8).reshape(-1)
    result = 0
    for value_index, value in enumerate(values[:4]):
        result |= int(value) << (8 * value_index)
    return result


def draw_controller(
    surface: pygame.Surface,
    font: pygame.font.Font,
    input_bits: int,
    pos_x: int,
    pos_y: int,
    label: str,
) -> int:
    label_text = font.render(label, True, (200, 200, 200))
    surface.blit(label_text, (pos_x, pos_y))
    button_y = pos_y + 16
    pressed = lambda bit_index: bool(input_bits & (1 << bit_index))

    draw_rect_button(surface, font, "U", pos_x + BUTTON_STEP, button_y, pressed(0))
    draw_rect_button(surface, font, "L", pos_x, button_y + BUTTON_STEP, pressed(2))
    draw_rect_button(surface, font, "R", pos_x + 2 * BUTTON_STEP, button_y + BUTTON_STEP, pressed(3))
    draw_rect_button(surface, font, "D", pos_x + BUTTON_STEP, button_y + 2 * BUTTON_STEP, pressed(1))

    middle_x = pos_x + 3 * BUTTON_STEP + 14
    draw_rect_button(surface, font, "Sel", middle_x, button_y + BUTTON_STEP, pressed(5), width=30, height=BUTTON_SIZE - 4)
    draw_rect_button(surface, font, "Str", middle_x + 34, button_y + BUTTON_STEP, pressed(4), width=30, height=BUTTON_SIZE - 4)

    button_x = middle_x + 74
    draw_circle_button(surface, font, "B", button_x, button_y + BUTTON_STEP + BUTTON_SIZE // 2, pressed(6))
    draw_circle_button(surface, font, "A", button_x + BUTTON_SIZE + 6, button_y + BUTTON_STEP + BUTTON_SIZE // 2, pressed(7))
    return button_y + 3 * BUTTON_STEP + 6


def original_action_value(reduced_action: np.ndarray | np.generic | int, action_values: np.ndarray | None) -> np.ndarray:
    reduced = np.asarray(reduced_action, dtype=np.int64)
    if action_values is None:
        return reduced
    original = reduced.copy()
    valid = (reduced >= 0) & (reduced < len(action_values))
    original[valid] = action_values[reduced[valid]]
    return original


def format_value(value: np.ndarray | np.generic | int) -> str:
    values = np.asarray(value).reshape(-1)
    if len(values) == 1:
        number = int(values[0])
        return f"{number} / 0x{number:02X}"
    return " ".join(f"0x{int(number):02X}" for number in values)


def reconstruct_full_ram(
    reduced_ram: np.ndarray | None,
    kept_addresses: np.ndarray | None,
    frame_index: int,
) -> np.ndarray | None:
    if reduced_ram is None or kept_addresses is None or reduced_ram.ndim != 2:
        return None
    in_range = (kept_addresses >= 0) & (kept_addresses < RAM_SIZE)
    if not np.any(in_range):
        return None
    full_ram = np.zeros(RAM_SIZE, dtype=np.uint8)
    row = np.asarray(reduced_ram[frame_index], dtype=np.uint8).reshape(-1)
    full_ram[kept_addresses[in_range]] = row[in_range]
    return full_ram


def align_sprite_mask_to_frame(mask: np.ndarray, target_shape: tuple[int, int]) -> np.ndarray:
    mask_values = np.asarray(mask, dtype=bool)
    if mask_values.shape == target_shape:
        return mask_values
    try:
        return align_nes_mask_to_normalized_frame(mask_values, target_shape)
    except ValueError:
        return resize_mask_nearest(mask_values, target_shape)


def sprite_mask_for_frame(
    recording: NormalizedRecording,
    frame_index: int,
    target_shape: tuple[int, int],
) -> np.ndarray | None:
    if recording.sprite_mask is None:
        return None
    return align_sprite_mask_to_frame(recording.sprite_mask[frame_index], target_shape)


def apply_sprite_mask_overlay(rgb: np.ndarray, mask: np.ndarray, alpha: float) -> np.ndarray:
    if alpha <= 0 or not np.any(mask):
        return rgb
    overlay = rgb.astype(np.float32).copy()
    sprite_color = np.array([255.0, 48.0, 48.0], dtype=np.float32)
    overlay[mask] = overlay[mask] * (1.0 - alpha) + sprite_color * alpha
    return np.clip(overlay, 0, 255).astype(np.uint8)


def draw_action_overlay(
    surface: pygame.Surface,
    font: pygame.font.Font,
    recording: NormalizedRecording,
    frame_index: int,
    pos_x: int,
    pos_y: int,
) -> None:
    if recording.actions is None:
        surface.blit(font.render("ACTION: none", True, (150, 150, 155)), (pos_x, pos_y))
        return

    reduced_action = recording.actions[frame_index]
    original_action = original_action_value(reduced_action, recording.action_values)
    input_bits = input_value(original_action)
    next_y = draw_controller(surface, font, input_bits, pos_x, pos_y, "ACTION")
    reduced_text = font.render(f"reduced {format_value(reduced_action)}", True, (180, 180, 185))
    original_text = font.render(f"original {format_value(original_action)}", True, (180, 180, 185))
    surface.blit(reduced_text, (pos_x + CONTROLLER_WIDTH + 12, pos_y + 12))
    surface.blit(original_text, (pos_x + CONTROLLER_WIDTH + 12, pos_y + 30))
    surface.blit(font.render("normalized", True, (120, 120, 125)), (pos_x, next_y + 2))


def run(
    recording: NormalizedRecording,
    *,
    scale: int,
    ram_scale: int,
    fps_override: float | None,
    start_frame: int,
    no_audio: bool,
    show_sprite_mask: bool,
    sprite_mask_alpha: float,
) -> None:
    frame_count, frame_height, frame_width = recording.frames.shape
    if start_frame >= frame_count:
        raise ValueError(f"--start-frame must be in [0, {frame_count - 1}], got {start_frame}")

    fps = float(fps_override or recording.video_fps or DEFAULT_FPS)
    audio_enabled = not no_audio and fps_override is None and recording.audio is not None
    audio_path: Path | None = None

    game_width = frame_width * scale
    game_height = frame_height * scale
    controller_height = 104

    ram_cell = RAM_CELL * ram_scale
    ram_grid_width = RAM_COLS * ram_cell
    ram_grid_height = RAM_ROWS * ram_cell
    ram_label_margin = 80
    ram_panel_width = ram_label_margin + ram_grid_width + 16 if recording.ram is not None and recording.kept_ram_addresses is not None else 0
    ram_panel_height = 14 + (ram_grid_height + 34) * 2

    window_width = game_width + ram_panel_width
    window_height = max(game_height + controller_height, ram_panel_height) + HUD_HEIGHT

    pygame.init()
    if audio_enabled:
        try:
            pygame.mixer.init(frequency=recording.audio_sample_rate, channels=1)
            assert recording.audio is not None
            audio_path = write_audio_wav(recording.audio, recording.audio_lengths, recording.audio_sample_rate, start_frame)
            pygame.mixer.music.load(str(audio_path))
        except Exception as exc:
            print(f"Warning: audio disabled: {exc}", file=sys.stderr)
            audio_enabled = False

    screen = pygame.display.set_mode((window_width, window_height))
    pygame.display.set_caption(f"Normalized recording - {recording.path.name}")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("monospace", 13)
    hud_font = pygame.font.SysFont("monospace", 14)
    ram_renderer = RAMGridRenderer()

    frame_index = start_frame
    paused = False
    running = True
    wall_clock_origin = time.monotonic()
    frame_origin = start_frame
    audio_playing = False

    def reset_wall_clock(from_frame: int) -> None:
        nonlocal wall_clock_origin, frame_origin
        wall_clock_origin = time.monotonic()
        frame_origin = from_frame

    def start_audio() -> None:
        nonlocal audio_playing
        if not audio_enabled:
            return
        pygame.mixer.music.play()
        audio_playing = True

    def stop_audio() -> None:
        nonlocal audio_playing
        if audio_playing:
            pygame.mixer.music.stop()
            audio_playing = False

    def current_target_frame() -> int:
        if audio_playing:
            audio_ms = pygame.mixer.music.get_pos()
            if audio_ms >= 0:
                return min(start_frame + int(audio_ms / 1000.0 * fps), frame_count - 1)
        elapsed = time.monotonic() - wall_clock_origin
        return min(frame_origin + int(elapsed * fps), frame_count - 1)

    reset_wall_clock(start_frame)
    start_audio()

    try:
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key in (pygame.K_ESCAPE, pygame.K_q):
                        running = False
                    elif event.key == pygame.K_SPACE:
                        paused = not paused
                        if paused:
                            if audio_playing:
                                pygame.mixer.music.pause()
                        else:
                            reset_wall_clock(frame_index)
                            if audio_playing:
                                pygame.mixer.music.unpause()
                            else:
                                start_audio()

            if not running:
                break

            if not paused:
                frame_index = current_target_frame()
                if frame_index >= frame_count - 1:
                    frame_index = start_frame
                    reset_wall_clock(start_frame)
                    stop_audio()
                    start_audio()

            rgb = recording.palette[recording.frames[frame_index]]
            sprite_mask = None
            if show_sprite_mask:
                sprite_mask = sprite_mask_for_frame(recording, frame_index, rgb.shape[:2])
                if sprite_mask is not None:
                    rgb = apply_sprite_mask_overlay(rgb, sprite_mask, sprite_mask_alpha)
            game_surface = pygame.surfarray.make_surface(np.transpose(rgb, (1, 0, 2)))
            if game_surface.get_size() != (game_width, game_height):
                game_surface = pygame.transform.scale(game_surface, (game_width, game_height))

            screen.fill((10, 10, 15))
            screen.blit(game_surface, (0, 0))
            draw_action_overlay(screen, font, recording, frame_index, 4, game_height + 8)

            full_ram = reconstruct_full_ram(recording.ram, recording.kept_ram_addresses, frame_index)
            if full_ram is not None:
                ram_renderer.update(full_ram)
                panel_x = game_width + ram_label_margin
                panel_y = 14
                screen.blit(font.render("RAM VALUES", True, (200, 200, 200)), (panel_x, panel_y))
                panel_y += 16
                screen.blit(ram_renderer.render(full_ram, activity_mode=False, cell_size=ram_cell), (panel_x, panel_y))
                draw_ram_region_labels(screen, font, panel_x, panel_y, cell_size=ram_cell, x_min=game_width)
                panel_y += ram_grid_height + 18
                screen.blit(font.render("RAM ACTIVITY", True, (200, 200, 200)), (panel_x, panel_y))
                panel_y += 16
                screen.blit(ram_renderer.render(full_ram, activity_mode=True, cell_size=ram_cell), (panel_x, panel_y))
                draw_ram_region_labels(screen, font, panel_x, panel_y, cell_size=ram_cell, x_min=game_width)

            hud_y = window_height - HUD_HEIGHT
            pygame.draw.rect(screen, (20, 20, 28), (0, hud_y, window_width, HUD_HEIGHT))
            parts = [
                f"Frame {frame_index + 1}/{frame_count}",
                f"{frame_index / fps:.1f}s",
                f"{fps:.3g} FPS",
            ]
            if paused:
                parts.append("PAUSED")
            if audio_enabled:
                parts.append(f"audio {recording.audio_sample_rate} Hz")
            if sprite_mask is not None:
                parts.append(f"sprite mask {float(sprite_mask.mean() * 100.0):.2f}%")
            hud_text = hud_font.render("  ".join(parts), True, (190, 190, 190))
            screen.blit(hud_text, (8, hud_y + (HUD_HEIGHT - hud_text.get_height()) // 2))

            pygame.display.flip()
            clock.tick(max(int(np.ceil(fps)), 120))
    except KeyboardInterrupt:
        pass
    finally:
        stop_audio()
        pygame.quit()
        if audio_path is not None:
            audio_path.unlink(missing_ok=True)


def main() -> None:
    args = parse_args()
    recording = load_recording(args.path, args.data_dir, args.recording, args.random)
    print(f"Recording: {recording.path}")
    print(f"Frames: {len(recording.frames)} @ {recording.video_fps:.6g} FPS, shape={recording.frames.shape[1:]}")
    if recording.audio is not None:
        print(f"Audio: {recording.audio.shape}, {recording.audio_sample_rate} Hz")
    if recording.sprite_mask is not None:
        print(f"Sprite mask: {recording.sprite_mask.shape} from {recording.sprite_mask_path}")
    else:
        print(f"Sprite mask: not found ({sprite_mask_sidecar_path(recording.path)})")
    if args.fps is not None:
        print("Audio disabled because playback FPS was overridden")
    run(
        recording,
        scale=args.scale,
        ram_scale=args.ram_scale,
        fps_override=args.fps,
        start_frame=args.start_frame,
        no_audio=args.no_audio,
        show_sprite_mask=not args.no_sprite_mask,
        sprite_mask_alpha=args.sprite_mask_alpha,
    )


if __name__ == "__main__":
    main()