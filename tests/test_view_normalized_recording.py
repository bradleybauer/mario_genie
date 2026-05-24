from __future__ import annotations

import json

import numpy as np

from scripts.eval.view_normalized_recording import (
    align_sprite_mask_to_frame,
    apply_sprite_mask_overlay,
    load_recording,
)


def test_load_recording_loads_sprite_mask_sidecar(tmp_path) -> None:
    (tmp_path / "palette.json").write_text(json.dumps({"colors_rgb": [[0, 0, 0], [255, 255, 255]]}))
    recording_path = tmp_path / "sample.npz"
    np.savez_compressed(recording_path, frames=np.zeros((2, 224, 224), dtype=np.uint8))

    sprite_mask = np.zeros((2, 240, 256), dtype=bool)
    sprite_mask[0, 8, 16] = True
    sprite_mask[1, 9, 17] = True
    sprite_mask_path = tmp_path / "sample.sprite_mask.npy"
    np.save(sprite_mask_path, sprite_mask)

    recording = load_recording(recording_path, tmp_path, None, False)

    assert recording.sprite_mask_path == sprite_mask_path
    assert recording.sprite_mask is not None
    assert recording.sprite_mask.shape == (2, 240, 256)


def test_align_sprite_mask_to_frame_crops_native_nes_mask() -> None:
    sprite_mask = np.zeros((240, 256), dtype=bool)
    sprite_mask[8, 16] = True
    sprite_mask[8, 15] = True
    sprite_mask[7, 16] = True

    aligned = align_sprite_mask_to_frame(sprite_mask, (224, 224))

    assert aligned.shape == (224, 224)
    assert aligned[0, 0]
    assert int(aligned.sum()) == 1


def test_apply_sprite_mask_overlay_tints_only_masked_pixels() -> None:
    rgb = np.zeros((2, 2, 3), dtype=np.uint8)
    mask = np.array([[True, False], [False, False]])

    overlay = apply_sprite_mask_overlay(rgb, mask, alpha=1.0)

    np.testing.assert_array_equal(overlay[0, 0], np.array([255, 48, 48], dtype=np.uint8))
    np.testing.assert_array_equal(overlay[0, 1], np.array([0, 0, 0], dtype=np.uint8))