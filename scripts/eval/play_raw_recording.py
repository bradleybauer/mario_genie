#!/usr/bin/env python3
"""Play back a Mesen research recording (.avi + .npy) with RAM visualization.

Plays the lossless AVI video with audio while displaying synchronized
RAM/WRAM data from the companion .npy files.

Features:
    - Video + audio playback from the .avi (OpenCV + pygame.mixer)
    - RAM value grid and activity heat-map
    - Decoded SMB1 game variables (auto-detected from RAM)
    - OAM sprite position mini-map
    - PPU sprite-viewer mask, when a .sprite_mask.npy sidecar is present
    - NES controller input display

Controls:
    Space       - pause / resume
    Escape / Q  - quit

Usage:
    python scripts/play_recording.py path/to/recording.avi
    python scripts/play_recording.py path/to/recording.ram.npy
    python scripts/play_recording.py path/to/recording.avi --fps 1
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import pygame

PROJECT_ROOT = Path(__file__).resolve().parents[2]
project_root_str = str(PROJECT_ROOT)
if project_root_str not in sys.path:
    sys.path.insert(0, project_root_str)

from src.data.ram_viz import (
    RAM_CELL, RAM_COLS, RAM_ROWS,
        RAM_SIZE,
    RAMGridRenderer, render_oam_minimap, draw_ram_region_labels,
)
from src.data.game_decoders import decode_smb1, draw_decoded_sections


# ---------------------------------------------------------------------------
# NPY recording loading
# ---------------------------------------------------------------------------


def _resolve_base(recording_path: Path) -> tuple[Path, Path]:
    """Derive the base name and avi path from any recording file path.

    Accepts paths ending in .avi, .ram.npy, .frames.npy, .input.npy, etc.
    Returns (base_path_without_ext, avi_path).
    """
    name = recording_path.name
    parent = recording_path.parent
    for suffix in (".sprite_mask.npy", ".ram.npy", ".frames.npy", ".input.npy", ".wram.npy",
                   ".meta.json", ".mss", ".avi"):
        if name.endswith(suffix):
            name = name[:-len(suffix)]
            break
    base = parent / name
    avi_path = parent / (name + ".avi")
    return base, avi_path


def load_npy_recording(base: Path):
    """Load .npy sidecar files.

    Returns (frame_numbers, ram, wram_or_None, inputs, sprite_mask_or_None).
    """
    frame_numbers = np.load(str(base) + ".frames.npy")
    ram = np.load(str(base) + ".ram.npy")
    inputs = np.load(str(base) + ".input.npy")

    wram_path = Path(str(base) + ".wram.npy")
    wram = np.load(str(wram_path)) if wram_path.exists() else None

    sprite_mask_path = Path(str(base) + ".sprite_mask.npy")
    sprite_mask = np.load(str(sprite_mask_path), mmap_mode="r") if sprite_mask_path.exists() else None

    return frame_numbers, ram, wram, inputs, sprite_mask


def render_sprite_mask_minimap(
    mask: np.ndarray,
    *,
    map_w: int = 192,
    map_h: int = 180,
) -> pygame.Surface:
    """Render a compact cyan-on-dark minimap for a boolean sprite mask."""
    mask_values = np.asarray(mask, dtype=bool)
    if mask_values.ndim != 2:
        raise ValueError(f"sprite mask frame must be 2D, got shape {mask_values.shape}")

    rgb = np.zeros((*mask_values.shape, 3), dtype=np.uint8)
    rgb[:, :] = (12, 14, 20)
    rgb[mask_values] = (80, 230, 255)
    surf = pygame.surfarray.make_surface(np.transpose(rgb, (1, 0, 2)))
    if surf.get_size() != (map_w, map_h):
        surf = pygame.transform.scale(surf, (map_w, map_h))
    return surf


def render_sprite_mask_overlay(
    mask: np.ndarray,
    target_size: tuple[int, int],
    *,
    color: tuple[int, int, int] = (80, 230, 255),
    alpha: int = 150,
) -> pygame.Surface:
    """Render a transparent overlay where mask false pixels have alpha 0."""
    mask_values = np.asarray(mask, dtype=bool)
    if mask_values.ndim != 2:
        raise ValueError(f"sprite mask frame must be 2D, got shape {mask_values.shape}")

    overlay = pygame.Surface((mask_values.shape[1], mask_values.shape[0]), pygame.SRCALPHA)
    rgb_view = pygame.surfarray.pixels3d(overlay)
    rgb_view[:, :] = color
    del rgb_view

    alpha_view = pygame.surfarray.pixels_alpha(overlay)
    alpha_view[:, :] = mask_values.T.astype(np.uint8) * np.uint8(alpha)
    del alpha_view

    if overlay.get_size() != target_size:
        overlay = pygame.transform.scale(overlay, target_size)
    return overlay


# ---------------------------------------------------------------------------
# NES controller display
# ---------------------------------------------------------------------------

# Bit layout in the NES controller byte (DataCollector order):
#   bit 0=Up, 1=Down, 2=Left, 3=Right, 4=Start, 5=Select, 6=B, 7=A

_BTN_SIZE = 20
_BTN_GAP = 2
_BTN_STEP = _BTN_SIZE + _BTN_GAP
_CONTROLLER_WIDTH = 190
_CONTROLLER_GAP = 12


def _draw_rect_btn(surface, font, label, x, y, pressed, w=_BTN_SIZE, h=_BTN_SIZE):
    bg = (255, 255, 100) if pressed else (45, 45, 50)
    fg = (0, 0, 0) if pressed else (90, 90, 90)
    pygame.draw.rect(surface, bg, (x, y, w, h), border_radius=3)
    txt = font.render(label, True, fg)
    surface.blit(txt, (x + (w - txt.get_width()) // 2, y + (h - txt.get_height()) // 2))


def _draw_circle_btn(surface, font, label, cx, cy, pressed):
    r = _BTN_SIZE // 2
    bg = (230, 60, 60) if pressed else (45, 45, 50)
    fg = (255, 255, 255) if pressed else (90, 90, 90)
    pygame.draw.circle(surface, bg, (cx, cy), r)
    txt = font.render(label, True, fg)
    surface.blit(txt, (cx - txt.get_width() // 2, cy - txt.get_height() // 2))


def draw_controller(
    surface: pygame.Surface,
    font: pygame.font.Font,
    input_byte: int,
    x: int, y: int,
    label: str = "P1",
    enabled_mask: int = 0xFF,
) -> int:
    """Draw NES controller state for port 1. Returns y after drawing."""
    bval = input_byte
    lbl = font.render(label, True, (200, 200, 200))
    surface.blit(lbl, (x, y))
    cy = y + 16
    is_enabled = lambda bit: bool(enabled_mask & (1 << bit))

    # D-pad  (3x3 grid, centre empty)
    dx = x
    _draw_rect_btn(surface, font, "U", dx + _BTN_STEP, cy,
                    is_enabled(0) and bool(bval & (1 << 0)))
    _draw_rect_btn(surface, font, "L", dx, cy + _BTN_STEP,
                    is_enabled(2) and bool(bval & (1 << 2)))
    _draw_rect_btn(surface, font, "R", dx + 2 * _BTN_STEP, cy + _BTN_STEP,
                    is_enabled(3) and bool(bval & (1 << 3)))
    _draw_rect_btn(surface, font, "D", dx + _BTN_STEP, cy + 2 * _BTN_STEP,
                    is_enabled(1) and bool(bval & (1 << 1)))

    # Select / Start (pill-shaped)
    mx = dx + 3 * _BTN_STEP + 14
    _draw_rect_btn(surface, font, "Sel", mx, cy + _BTN_STEP,
                    is_enabled(5) and bool(bval & (1 << 5)), w=30, h=_BTN_SIZE - 4)
    _draw_rect_btn(surface, font, "Str", mx + 34, cy + _BTN_STEP,
                    is_enabled(4) and bool(bval & (1 << 4)), w=30, h=_BTN_SIZE - 4)

    # B / A (circles)
    bx = mx + 74
    _draw_circle_btn(surface, font, "B", bx, cy + _BTN_STEP + _BTN_SIZE // 2,
                      is_enabled(6) and bool(bval & (1 << 6)))
    _draw_circle_btn(surface, font, "A", bx + _BTN_SIZE + 6,
                      cy + _BTN_STEP + _BTN_SIZE // 2,
                      is_enabled(7) and bool(bval & (1 << 7)))

    return cy + 3 * _BTN_STEP + 6


def _input_value(input_frame: np.ndarray | np.generic | int) -> int:
    values = np.asarray(input_frame, dtype=np.uint8).reshape(-1)
    result = 0
    for i, value in enumerate(values[:4]):
        result |= int(value) << (8 * i)
    return result


def draw_gba_controller(
    surface: pygame.Surface,
    font: pygame.font.Font,
    input_bits: int,
    x: int, y: int,
    label: str = "GBA",
) -> int:
    """Draw GBA controller state from raw pressed-button bits."""
    lbl = font.render(label, True, (200, 200, 200))
    surface.blit(lbl, (x, y))
    cy = y + 16

    pressed = lambda bit: bool(input_bits & (1 << bit))
    _draw_rect_btn(surface, font, "L", x + 2, cy, pressed(8), w=28, h=16)
    _draw_rect_btn(surface, font, "R", x + 145, cy, pressed(9), w=28, h=16)

    dpad_y = cy + 26
    _draw_rect_btn(surface, font, "U", x + _BTN_STEP, dpad_y, pressed(0))
    _draw_rect_btn(surface, font, "L", x, dpad_y + _BTN_STEP, pressed(2))
    _draw_rect_btn(surface, font, "R", x + 2 * _BTN_STEP, dpad_y + _BTN_STEP, pressed(3))
    _draw_rect_btn(surface, font, "D", x + _BTN_STEP, dpad_y + 2 * _BTN_STEP, pressed(1))

    mid_y = dpad_y + _BTN_STEP + 2
    _draw_rect_btn(surface, font, "Se", x + 72, mid_y, pressed(5), w=28, h=16)
    _draw_rect_btn(surface, font, "St", x + 104, mid_y, pressed(4), w=28, h=16)

    _draw_circle_btn(surface, font, "B", x + 148, dpad_y + _BTN_STEP + 8, pressed(6))
    _draw_circle_btn(surface, font, "A", x + 172, dpad_y + 8, pressed(7))
    return y + 3 * _BTN_STEP + 26


def _ram_grid_slice(ram: np.ndarray) -> np.ndarray:
    """Return a fixed 2KB view for the NES-style RAM grid."""
    flat = np.asarray(ram, dtype=np.uint8).reshape(-1)
    if flat.size >= RAM_SIZE:
        return flat[:RAM_SIZE]
    out = np.zeros(RAM_SIZE, dtype=np.uint8)
    out[:flat.size] = flat
    return out


def smb1_ram_input_byte(ram: np.ndarray) -> int:
    """Approximate controller state from SMB1 RAM mirrors.

    This is not a raw controller byte. For SMB1, $000A behaves like a game-side
    A/B mirror where 0x40=B and 0x80=A for the dataset checked here. The other
    controller directions/buttons are not exposed here in a reliable raw form,
    so they should remain visually disabled.
    """
    if len(ram) <= 0x000A:
        return 0

    btn_ab = int(ram[0x000A])
    input_byte = 0
    if btn_ab & 0x40:
        input_byte |= 1 << 6
    if btn_ab & 0x80:
        input_byte |= 1 << 7
    return input_byte


# ---------------------------------------------------------------------------
# Audio helpers
# ---------------------------------------------------------------------------

def extract_audio_to_wav(avi_path: Path) -> Path | None:
    """Extract audio track from AVI to a temporary WAV file using ffmpeg."""
    if not shutil.which("ffmpeg"):
        print("Warning: ffmpeg not found, audio disabled", file=sys.stderr)
        return None
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp.close()
    result = subprocess.run(
        ["ffmpeg", "-y", "-i", str(avi_path),
         "-vn", "-acodec", "pcm_s16le", "-ar", "44100", "-ac", "2",
         tmp.name],
        capture_output=True,
    )
    if result.returncode != 0:
        print("Warning: audio extraction failed, audio disabled", file=sys.stderr)
        Path(tmp.name).unlink(missing_ok=True)
        return None
    return Path(tmp.name)


# ---------------------------------------------------------------------------
# Main viewer
# ---------------------------------------------------------------------------

def run(recording_path: Path, scale: int,
    ram_scale: int, audio_offset: float = 0.0,
    fps_override: int | None = None,
    input_frame_offset: int = 0,
    overlay_mask: bool = False):
    base, avi_path = _resolve_base(recording_path)
    name = base.name

    ram_npy_path = Path(str(base) + ".ram.npy")
    if not ram_npy_path.exists():
        raise FileNotFoundError(f"RAM data not found: {ram_npy_path}")
    if not avi_path.exists():
        raise FileNotFoundError(f"AVI not found: {avi_path}")

    # --- Load npy data ---
    print(f"Loading {name} ...")
    frame_numbers, ram_data, wram_data, input_data, sprite_mask_data = load_npy_recording(base)
    n_data = len(frame_numbers)
    ram_size = ram_data.shape[1]
    wram_size = wram_data.shape[1] if wram_data is not None else 0
    print(f"  {n_data} frames, {ram_size}B RAM, {wram_size}B WRAM")
    is_gba_recording = input_data.ndim >= 2 and input_data.shape[1] >= 2
    if sprite_mask_data is not None:
        print(f"  Sprite mask: {sprite_mask_data.shape}, {sprite_mask_data.dtype}")
    elif overlay_mask:
        print("  Sprite mask overlay requested, but no .sprite_mask.npy sidecar was found")

    # --- Open AVI ---
    cap = cv2.VideoCapture(str(avi_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {avi_path}")
    avi_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    vid_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    vid_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    source_fps = round(cap.get(cv2.CAP_PROP_FPS)) or 60
    fps = fps_override or source_fps
    audio_enabled = fps_override is None
    n_frames = min(n_data, avi_total)
    if sprite_mask_data is not None:
        n_frames = min(n_frames, len(sprite_mask_data))
    print(f"  AVI: {avi_total} frames, {vid_w}x{vid_h}, {source_fps} FPS")
    if fps_override is not None:
        print(f"  Playback FPS override: {fps}")
        print("  Audio disabled because playback FPS was overridden")
    print(f"  Synchronized frames: {n_frames}")

    # --- Extract audio ---
    wav_path = extract_audio_to_wav(avi_path) if audio_enabled else None

    # --- Layout ---
    game_w = vid_w * scale
    game_h = vid_h * scale

    ram_cell = RAM_CELL * ram_scale
    ram_grid_w = RAM_COLS * ram_cell
    ram_grid_h = RAM_ROWS * ram_cell
    ram_label_margin = 80
    grid_gap = 14
    section_gap = 8
    top_margin = 14

    oam_map_w, oam_map_h = 192, 180
    mask_map_w, mask_map_h = 192, 180
    map_gap = 12
    map_pair_w = oam_map_w + map_gap + mask_map_w
    oam_section_h = 18 + max(oam_map_h, mask_map_h) + 6
    ctrl_section_h = 16 + (3 * _BTN_STEP + 22)
    ctrl_block_w = 8 + (_CONTROLLER_WIDTH * 2) + _CONTROLLER_GAP

    panel_w = ram_label_margin + ram_grid_w + 16
    panel_h = (top_margin + (ram_grid_h + 16) * 2 + grid_gap
               + 200 + section_gap)

    hud_h = 36
    left_col_w = max(game_w, ctrl_block_w, map_pair_w + 8)
    left_col_h = game_h + oam_section_h + ctrl_section_h
    win_w = left_col_w + panel_w
    win_h = max(left_col_h, panel_h) + hud_h

    # --- Pygame init ---
    pygame.init()
    if audio_enabled:
        pygame.mixer.init(frequency=44100, channels=2)
    screen = pygame.display.set_mode((win_w, win_h))
    pygame.display.set_caption(f"Recording — {name}")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("monospace", 13)
    hud_font = pygame.font.SysFont("monospace", 14)

    # Load audio but don't play yet — defer until first frame renders
    has_audio = False
    if wav_path:
        try:
            pygame.mixer.music.load(str(wav_path))
            has_audio = True
        except Exception as e:
            print(f"Warning: audio load failed: {e}", file=sys.stderr)

    ram_renderer = RAMGridRenderer()
    frame_idx = 0
    cap_next = 0          # next frame index the VideoCapture will read
    current_frame_rgb: np.ndarray | None = None
    paused = False
    running = True

    # --- Clock state ---
    # When audio is active at 1x speed, audio position is the master clock.
    # Otherwise wall-clock time drives playback so speed control still works.
    clock_origin: float = 0.0   # monotonic time when playback (re)started
    frame_origin: int = 0       # frame index at that origin
    audio_playing = False       # True while audio is actively driving sync

    def _start_audio(from_frame: int) -> None:
        """Start (or restart) audio from a given video frame."""
        nonlocal audio_playing
        if not has_audio:
            return
        pos_sec = from_frame / fps + audio_offset
        try:
            pygame.mixer.music.play(start=max(0.0, pos_sec))
            audio_playing = True
        except Exception:
            audio_playing = False

    def _stop_audio() -> None:
        nonlocal audio_playing
        if audio_playing:
            pygame.mixer.music.stop()
            audio_playing = False

    def _pause_audio() -> None:
        if audio_playing:
            pygame.mixer.music.pause()

    def _reset_wall_clock(from_frame: int) -> None:
        """Reset the wall-clock reference for non-audio playback."""
        nonlocal clock_origin, frame_origin
        clock_origin = time.monotonic()
        frame_origin = from_frame

    def _current_target_frame() -> int:
        """Derive which frame should be displayed right now."""
        if audio_playing:
            # Audio is master clock — get_pos() returns ms since play().
            # audio_offset is already baked into the play(start=...) call,
            # so we just need elapsed audio time + the frame we started from.
            audio_ms = pygame.mixer.music.get_pos()
            if audio_ms >= 0:
                return max(0, min(
                    frame_origin + int(audio_ms / 1000.0 * fps),
                    n_frames - 1))
        # Wall-clock fallback (no audio)
        elapsed = time.monotonic() - clock_origin
        return max(0, min(frame_origin + int(elapsed * fps), n_frames - 1))

    def read_video_frame(idx: int) -> np.ndarray | None:
        """Read a video frame, seeking only when necessary."""
        nonlocal cap_next, current_frame_rgb
        if idx != cap_next:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            cap_next = idx
        ret, bgr = cap.read()
        if ret:
            current_frame_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            cap_next = idx + 1
        return current_frame_rgb

    # Kick off playback
    _reset_wall_clock(0)
    _start_audio(0)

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
                            _pause_audio()
                        else:
                            # Resume — unpause keeps the exact sample position
                            # so get_pos() stays consistent with no startup gap.
                            _reset_wall_clock(frame_idx)
                            if audio_playing:
                                pygame.mixer.music.unpause()
                            else:
                                _start_audio(frame_idx)

            if not running:
                break

            # --- Derive current frame from clock ---
            if not paused:
                frame_idx = _current_target_frame()
                if frame_idx >= n_frames - 1:
                    # Loop
                    frame_idx = 0
                    _reset_wall_clock(0)
                    _start_audio(0)

            # --- Read data for current frame ---
            rgb = read_video_frame(frame_idx)
            if rgb is None:
                frame_idx = 0
                _reset_wall_clock(0)
                _start_audio(0)
                continue

            ram = ram_data[frame_idx]
            grid_ram = _ram_grid_slice(ram)
            ram_renderer.update(grid_ram)

            # Concatenate RAM+WRAM for the game decoder (stable-retro layout)
            if wram_data is not None:
                full_ram = np.concatenate([ram, wram_data[frame_idx]])
            else:
                full_ram = ram

            input_idx = max(0, min(frame_idx + input_frame_offset, n_frames - 1))
            inp = _input_value(input_data[input_idx])
            ram_inp = smb1_ram_input_byte(ram) if ram_size == RAM_SIZE else 0

            # --- Draw ---
            screen.fill((10, 10, 15))

            # Video frame (top-left)
            game_surf = pygame.surfarray.make_surface(
                np.transpose(rgb, (1, 0, 2)))
            if game_surf.get_size() != (game_w, game_h):
                game_surf = pygame.transform.scale(game_surf, (game_w, game_h))
            screen.blit(game_surf, (0, 0))
            if overlay_mask and sprite_mask_data is not None:
                mask_overlay = render_sprite_mask_overlay(
                    sprite_mask_data[frame_idx],
                    (game_w, game_h),
                )
                screen.blit(mask_overlay, (0, 0))

            # Controller input (below video)
            oy = game_h
            screen.blit(
                font.render("-- INPUT --", True, (200, 200, 100)),
                (4, oy))
            if is_gba_recording:
                oy = draw_gba_controller(screen, font, inp, 4, oy + 16, label="RAW GBA")
            else:
                oy = draw_controller(screen, font, inp, 4, oy + 16, label="RAW")
                draw_controller(
                    screen,
                    font,
                    ram_inp,
                    4 + _CONTROLLER_WIDTH + _CONTROLLER_GAP,
                    game_h + 16,
                    label="RAM",
                    enabled_mask=(1 << 6) | (1 << 7),
                )

            # OAM mini-map and PPU sprite mask (below input)
            screen.blit(
                font.render("-- OAM SPRITES --", True, (200, 200, 100)),
                (4, oy))
            screen.blit(
                font.render("-- PPU SPRITE MASK --", True, (200, 200, 100)),
                (4 + oam_map_w + map_gap, oy))
            oy += 18
            screen.blit(render_oam_minimap(grid_ram), (4, oy))
            mask_x = 4 + oam_map_w + map_gap
            if sprite_mask_data is not None:
                mask_surf = render_sprite_mask_minimap(
                    sprite_mask_data[frame_idx],
                    map_w=mask_map_w,
                    map_h=mask_map_h,
                )
                screen.blit(mask_surf, (mask_x, oy))
            else:
                pygame.draw.rect(screen, (12, 14, 20), (mask_x, oy, mask_map_w, mask_map_h))
                msg = font.render("no .sprite_mask.npy", True, (90, 90, 95))
                screen.blit(
                    msg,
                    (
                        mask_x + (mask_map_w - msg.get_width()) // 2,
                        oy + (mask_map_h - msg.get_height()) // 2,
                    ),
                )

            # --- Right panel ---
            gx = left_col_w + ram_label_margin
            cy = top_margin

            # RAM value grid
            screen.blit(
                font.render("RAM VALUES", True, (200, 200, 200)), (gx, cy))
            cy += 16
            screen.blit(
                ram_renderer.render(grid_ram, activity_mode=False, cell_size=ram_cell),
                (gx, cy))
            if ram_size == RAM_SIZE:
                draw_ram_region_labels(screen, font, gx, cy, cell_size=ram_cell)
            cy += ram_grid_h + grid_gap

            # RAM activity grid
            screen.blit(
                font.render("RAM ACTIVITY", True, (200, 200, 200)), (gx, cy))
            cy += 16
            screen.blit(
                ram_renderer.render(grid_ram, activity_mode=True, cell_size=ram_cell),
                (gx, cy))
            if ram_size == RAM_SIZE:
                draw_ram_region_labels(screen, font, gx, cy, cell_size=ram_cell)
            cy += ram_grid_h + section_gap

            # Decoded game variables
            if ram_size == RAM_SIZE:
                sections = decode_smb1(full_ram)
                draw_decoded_sections(screen, font, sections, game_w + 8, cy)

            # --- HUD bar ---
            hud_y = win_h - hud_h
            pygame.draw.rect(screen, (20, 20, 28), (0, hud_y, win_w, hud_h))

            parts = [f"Frame {frame_idx + 1}/{n_frames}"]
            parts.append(f"#{int(frame_numbers[frame_idx])}")
            elapsed = frame_idx / fps
            parts.append(f"{elapsed:.1f}s")
            if paused:
                parts.append("PAUSED")
            if overlay_mask and sprite_mask_data is not None:
                parts.append("MASK OVERLAY")
            info = hud_font.render("  ".join(parts), True, (190, 190, 190))
            screen.blit(info, (8, hud_y + (hud_h - info.get_height()) // 2))

            pygame.display.flip()

            # Cap render rate to avoid busy-spinning; actual frame timing
            # is driven by the audio/wall clock, not by this tick.
            clock.tick(max(fps, 120))

    except KeyboardInterrupt:
        pass
    finally:
        _stop_audio()
        pygame.quit()
        cap.release()
        if wav_path:
            wav_path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Play a Mesen recording (.avi + .npy) with RAM visualization",
    )
    parser.add_argument(
        "path", type=Path,
        help="Path to any recording file (.avi, .ram.npy, etc.)",
    )
    parser.add_argument("--scale", type=int, default=2,
                        help="Video scale factor (default: 2)")
    parser.add_argument("--ram-scale", type=int, default=1,
                        help="RAM grid scale multiplier (default: 1)")
    parser.add_argument("--audio-offset", type=float, default=0.0,
                        help="Seconds to skip into audio track to fix A/V sync "
                             "(positive = audio was ahead, default: 0.0)")
    parser.add_argument("--fps", type=int, default=None,
                        help="Optional playback FPS override (defaults to AVI FPS)")
    parser.add_argument(
        "--input-frame-offset",
        type=int,
        default=0,
        help="Shift the input overlay by this many frames relative to video "
             "(positive = later recorded input, negative = earlier)",
    )
    parser.add_argument(
        "--overlay-mask",
        action="store_true",
        help="Composite .sprite_mask.npy over the video; mask value 0 is transparent.",
    )
    args = parser.parse_args()
    if args.fps is not None and args.fps < 1:
        raise SystemExit("--fps must be at least 1")
    return args


def main():
    args = parse_args()

    run(args.path, scale=args.scale,
        ram_scale=args.ram_scale, audio_offset=args.audio_offset,
        fps_override=args.fps,
        input_frame_offset=args.input_frame_offset,
        overlay_mask=args.overlay_mask)


if __name__ == "__main__":
    main()
