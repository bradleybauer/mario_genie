from __future__ import annotations

import numpy as np


NES_FRAME_HEIGHT = 240
NES_FRAME_WIDTH = 256
CANONICAL_FRAME_HEIGHT = 224
CANONICAL_FRAME_WIDTH = 224
SUPPORTED_FRAME_SIZES = (112, 224)


def validate_frame_size(frame_size: int | None) -> int:
    if frame_size is None:
        return CANONICAL_FRAME_HEIGHT
    resolved = int(frame_size)
    if resolved not in SUPPORTED_FRAME_SIZES:
        raise ValueError(
            f"frame_size must be one of {SUPPORTED_FRAME_SIZES}, got {resolved}"
        )
    return resolved


def center_crop_rgb_frame(
    frame_rgb: np.ndarray,
    *,
    crop_height: int = CANONICAL_FRAME_HEIGHT,
    crop_width: int = CANONICAL_FRAME_WIDTH,
) -> np.ndarray:
    if frame_rgb.ndim != 3 or frame_rgb.shape[2] != 3:
        raise ValueError(
            f"Expected RGB frame with shape (H, W, 3), got {tuple(frame_rgb.shape)}"
        )
    height, width = frame_rgb.shape[:2]
    if height < crop_height or width < crop_width:
        raise ValueError(
            f"Frame too small for crop {(crop_height, crop_width)}: {tuple(frame_rgb.shape)}"
        )
    y0 = (height - crop_height) // 2
    x0 = (width - crop_width) // 2
    return np.ascontiguousarray(frame_rgb[y0:y0 + crop_height, x0:x0 + crop_width])


def _resize_indices(source_size: int, target_size: int) -> np.ndarray:
    if source_size <= 0 or target_size <= 0:
        raise ValueError("source_size and target_size must be positive")
    if source_size == target_size:
        return np.arange(source_size, dtype=np.int64)
    scale = source_size / float(target_size)
    indices = np.floor(np.arange(target_size, dtype=np.float64) * scale).astype(np.int64)
    return np.clip(indices, 0, source_size - 1)


def resize_palette_frames(
    frames: np.ndarray,
    *,
    target_height: int,
    target_width: int,
) -> np.ndarray:
    if frames.ndim < 2:
        raise ValueError(
            f"Expected palette frame array with at least 2 dimensions, got {tuple(frames.shape)}"
        )
    source_height, source_width = frames.shape[-2:]
    if source_height == target_height and source_width == target_width:
        return np.ascontiguousarray(frames)
    y_idx = _resize_indices(source_height, target_height)
    x_idx = _resize_indices(source_width, target_width)
    resized = np.take(frames, y_idx, axis=-2)
    resized = np.take(resized, x_idx, axis=-1)
    return np.ascontiguousarray(resized)


def resize_rgb_frame(
    frame_rgb: np.ndarray,
    *,
    target_height: int,
    target_width: int,
) -> np.ndarray:
    if frame_rgb.ndim != 3 or frame_rgb.shape[2] != 3:
        raise ValueError(
            f"Expected RGB frame with shape (H, W, 3), got {tuple(frame_rgb.shape)}"
        )
    source_height, source_width = frame_rgb.shape[:2]
    if source_height == target_height and source_width == target_width:
        return np.ascontiguousarray(frame_rgb)
    y_idx = _resize_indices(source_height, target_height)
    x_idx = _resize_indices(source_width, target_width)
    resized = np.take(frame_rgb, y_idx, axis=0)
    resized = np.take(resized, x_idx, axis=1)
    return np.ascontiguousarray(resized)


def preprocess_live_nes_frame(
    frame_rgb: np.ndarray,
    *,
    target_height: int,
    target_width: int,
) -> np.ndarray:
    cropped = center_crop_rgb_frame(frame_rgb)
    return resize_rgb_frame(
        cropped,
        target_height=target_height,
        target_width=target_width,
    )