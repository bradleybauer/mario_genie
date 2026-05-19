from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

NES_SCREEN_WIDTH = 256
NES_SCREEN_HEIGHT = 240
NORMALIZED_CROP_WIDTH = 224
NORMALIZED_CROP_HEIGHT = 224
OAM_START_ADDRESS = 0x0200
OAM_NUM_BYTES = 256
SPRITE_WIDTH = 8

DEFAULT_OAM_KEYS = (
    "oam",
    "sprite_ram",
    "nes_sprite_ram",
    "ppu_oam",
    "nes_oam",
    "oam_ram",
)


@dataclass(frozen=True)
class OamFrame:
    values: np.ndarray
    source: str


def find_oam_array_key(npz: Any, requested_key: str | None = None) -> str | None:
    """Return the best OAM-like array key from a normalized NPZ file."""
    available_keys = set(npz.files)
    if requested_key and requested_key != "auto":
        if requested_key not in available_keys:
            raise KeyError(f"Requested OAM key '{requested_key}' is not present")
        return requested_key

    for candidate_key in DEFAULT_OAM_KEYS:
        if candidate_key in available_keys:
            return candidate_key

    for candidate_key in npz.files:
        lowered_key = candidate_key.lower()
        if "oam" in lowered_key or "sprite" in lowered_key:
            return candidate_key
    return None


def normalize_oam_frame(oam_frame: np.ndarray) -> np.ndarray:
    """Coerce one frame of OAM data to a flat 256-byte uint8 array."""
    values = np.asarray(oam_frame, dtype=np.uint8)
    if values.shape == (64, 4):
        return values.reshape(OAM_NUM_BYTES)
    if values.shape == (OAM_NUM_BYTES,):
        return values
    if values.size == OAM_NUM_BYTES:
        return values.reshape(OAM_NUM_BYTES)
    raise ValueError(
        "OAM frame must contain 256 bytes or have shape (64, 4); "
        f"got shape {values.shape}"
    )


def load_ram_kept_addresses(data_dir: Path) -> list[int] | None:
    """Load normalized RAM address metadata, if present."""
    addresses_path = data_dir / "ram_addresses.json"
    if not addresses_path.is_file():
        return None
    with addresses_path.open() as handle:
        address_info = json.load(handle)
    kept_addresses = address_info.get("kept_addresses")
    if kept_addresses is None:
        return None
    return [int(address, 16) if isinstance(address, str) else int(address) for address in kept_addresses]


def extract_oam_from_ram_frame(
    ram_frame: np.ndarray,
    *,
    data_dir: Path,
) -> OamFrame:
    """Extract the CPU-side OAM shadow from a RAM frame when metadata allows it."""
    ram_values = np.asarray(ram_frame, dtype=np.uint8)
    kept_addresses = load_ram_kept_addresses(data_dir)

    if kept_addresses is not None:
        address_to_column = {
            address: column_index for column_index, address in enumerate(kept_addresses)
        }
        oam_addresses = range(OAM_START_ADDRESS, OAM_START_ADDRESS + OAM_NUM_BYTES)
        missing_addresses = [address for address in oam_addresses if address not in address_to_column]
        if missing_addresses:
            raise ValueError(
                "Normalized RAM metadata does not contain a complete CPU-side OAM shadow "
                f"({len(missing_addresses)} of {OAM_NUM_BYTES} addresses missing)."
            )
        oam_values = np.asarray(
            [ram_values[address_to_column[address]] for address in oam_addresses],
            dtype=np.uint8,
        )
        return OamFrame(oam_values, "ram_addresses.json:0x0200-0x02ff")

    return extract_oam_from_dense_ram_frame(ram_values, source="dense ram:0x0200-0x02ff")


def extract_oam_from_dense_ram_frame(ram_frame: np.ndarray, *, source: str) -> OamFrame:
    """Extract CPU-side OAM from one dense 2KB NES internal RAM frame."""
    ram_values = np.asarray(ram_frame, dtype=np.uint8)
    if ram_values.ndim != 1:
        raise ValueError(f"RAM frame must be 1D; got {ram_values.shape}")
    if ram_values.shape[0] < OAM_START_ADDRESS + OAM_NUM_BYTES:
        raise ValueError(
            "RAM frame is too short to contain dense CPU-side OAM at 0x0200-0x02ff "
            f"({ram_values.shape[0]} bytes)."
        )
    return OamFrame(
        ram_values[OAM_START_ADDRESS:OAM_START_ADDRESS + OAM_NUM_BYTES],
        source,
    )


def load_oam_from_raw_ram(
    raw_data_dir: Path,
    recording_name: str,
    frame_index: int,
) -> OamFrame:
    """Load CPU-side OAM for a normalized recording from its raw .ram.npy sidecar."""
    raw_ram_path = raw_data_dir / f"{Path(recording_name).stem}.ram.npy"
    if not raw_ram_path.is_file():
        raise FileNotFoundError(f"Raw RAM sidecar not found: {raw_ram_path}")

    ram = np.load(raw_ram_path, mmap_mode="r")
    if not 0 <= frame_index < int(ram.shape[0]):
        raise IndexError(
            f"frame-index must be in [0, {int(ram.shape[0]) - 1}] for {raw_ram_path.name}, "
            f"got {frame_index}"
        )
    return extract_oam_from_dense_ram_frame(
        ram[frame_index],
        source=f"{raw_ram_path.name}:0x0200-0x02ff",
    )


def extract_oam_frame(
    npz: Any,
    frame_index: int,
    *,
    data_dir: Path,
    oam_key: str | None = "auto",
    allow_ram_fallback: bool = False,
) -> OamFrame:
    """Extract one OAM frame from a normalized sample file."""
    resolved_key = find_oam_array_key(npz, oam_key)
    if resolved_key is not None:
        oam_array = npz[resolved_key]
        return OamFrame(normalize_oam_frame(oam_array[frame_index]), resolved_key)

    if allow_ram_fallback and "ram" in npz.files:
        return extract_oam_from_ram_frame(npz["ram"][frame_index], data_dir=data_dir)

    raise KeyError(
        "No OAM array found in normalized sample. Expected one of "
        f"{', '.join(DEFAULT_OAM_KEYS)}. Re-run collection/normalization with true OAM, "
        "or pass --allow-ram-fallback for datasets that still contain a complete CPU RAM OAM shadow."
    )


def dilate_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    """Dilate a boolean mask with a square structuring element."""
    if radius <= 0:
        return np.asarray(mask, dtype=bool)

    mask_values = np.asarray(mask, dtype=bool)
    height, width = mask_values.shape
    padded = np.pad(mask_values, radius, mode="constant", constant_values=False)
    dilated = np.zeros_like(mask_values, dtype=bool)
    window_size = radius * 2 + 1
    for row_offset in range(window_size):
        for column_offset in range(window_size):
            dilated |= padded[row_offset:row_offset + height, column_offset:column_offset + width]
    return dilated


def rasterize_oam_rectangles(
    oam_frame: np.ndarray,
    *,
    sprite_height: int = 16,
    dilation: int = 0,
    y_offset: int = 0,
    skip_zero_y: bool = True,
    screen_height: int = NES_SCREEN_HEIGHT,
    screen_width: int = NES_SCREEN_WIDTH,
) -> np.ndarray:
    """Rasterize NES OAM entries as a coarse binary sprite rectangle mask."""
    if sprite_height not in {8, 16}:
        raise ValueError(f"sprite_height must be 8 or 16, got {sprite_height}")

    oam_values = normalize_oam_frame(oam_frame)
    mask = np.zeros((screen_height, screen_width), dtype=bool)
    entries = oam_values.reshape(64, 4)

    for entry in entries:
        sprite_y_raw = int(entry[0])
        sprite_x = int(entry[3])
        visible_y = sprite_y_raw + y_offset

        if (
            (skip_zero_y and sprite_y_raw == 0)
            or sprite_y_raw >= 0xEF
            or visible_y >= screen_height
            or sprite_x >= screen_width
        ):
            continue

        row_start = max(visible_y, 0)
        row_end = min(visible_y + sprite_height, screen_height)
        column_start = max(sprite_x, 0)
        column_end = min(sprite_x + SPRITE_WIDTH, screen_width)
        if row_end <= row_start or column_end <= column_start:
            continue
        mask[row_start:row_end, column_start:column_end] = True

    return dilate_mask(mask, dilation)


def resize_mask_nearest(mask: np.ndarray, target_shape: tuple[int, int]) -> np.ndarray:
    """Resize a 2D mask with nearest-neighbor sampling."""
    target_height, target_width = target_shape
    if target_height <= 0 or target_width <= 0:
        raise ValueError(f"target_shape must be positive, got {target_shape}")

    mask_values = np.asarray(mask, dtype=bool)
    source_height, source_width = mask_values.shape
    row_indices = (np.arange(target_height) * source_height // target_height).astype(np.int64)
    column_indices = (np.arange(target_width) * source_width // target_width).astype(np.int64)
    return mask_values[row_indices[:, None], column_indices]


def center_crop_mask(mask: np.ndarray, crop_shape: tuple[int, int]) -> np.ndarray:
    """Center-crop a 2D mask to match normalized frame preprocessing."""
    crop_height, crop_width = crop_shape
    if crop_height <= 0 or crop_width <= 0:
        raise ValueError(f"crop_shape must be positive, got {crop_shape}")

    mask_values = np.asarray(mask, dtype=bool)
    source_height, source_width = mask_values.shape
    if crop_height > source_height or crop_width > source_width:
        raise ValueError(
            f"crop_shape {crop_shape} is larger than mask shape {mask_values.shape}"
        )

    row_start = (source_height - crop_height) // 2
    column_start = (source_width - crop_width) // 2
    return mask_values[
        row_start:row_start + crop_height,
        column_start:column_start + crop_width,
    ]


def align_nes_mask_to_normalized_frame(
    mask: np.ndarray,
    target_shape: tuple[int, int],
    *,
    crop_shape: tuple[int, int] = (NORMALIZED_CROP_HEIGHT, NORMALIZED_CROP_WIDTH),
) -> np.ndarray:
    """Crop the native NES mask to the normalized viewport and resize to the frame."""
    cropped = center_crop_mask(mask, crop_shape)
    if cropped.shape == target_shape:
        return cropped
    return resize_mask_nearest(cropped, target_shape)


def count_visible_oam_sprites(
    oam_frame: np.ndarray,
    *,
    y_offset: int = 0,
    skip_zero_y: bool = True,
    screen_height: int = NES_SCREEN_HEIGHT,
) -> int:
    """Count OAM entries that are plausibly visible on the NES screen."""
    entries = normalize_oam_frame(oam_frame).reshape(64, 4)
    visible_count = 0
    for entry in entries:
        sprite_y_raw = int(entry[0])
        sprite_x = int(entry[3])
        visible_y = sprite_y_raw + y_offset
        if (
            not (skip_zero_y and sprite_y_raw == 0)
            and sprite_y_raw < 0xEF
            and visible_y < screen_height
            and sprite_x < NES_SCREEN_WIDTH
        ):
            visible_count += 1
    return visible_count