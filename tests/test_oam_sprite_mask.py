from __future__ import annotations

import json

import numpy as np
import pytest

from src.data.oam_sprite_mask import (
    OAM_NUM_BYTES,
    OAM_START_ADDRESS,
    align_nes_mask_to_normalized_frame,
    center_crop_mask,
    extract_oam_from_ram_frame,
    load_oam_from_raw_ram,
    rasterize_oam_rectangles,
    resize_mask_nearest,
)


def test_rasterize_oam_rectangles_uses_raw_sprite_y_by_default() -> None:
    oam = np.full(OAM_NUM_BYTES, 0xFF, dtype=np.uint8)
    oam[0] = 20
    oam[3] = 10

    mask = rasterize_oam_rectangles(oam, sprite_height=16)

    assert mask.shape == (240, 256)
    assert int(mask.sum()) == 8 * 16
    assert mask[20, 10]
    assert not mask[19, 10]
    assert mask[35, 17]
    assert not mask[36, 17]


def test_rasterize_oam_rectangles_supports_explicit_y_offset() -> None:
    oam = np.full(OAM_NUM_BYTES, 0xFF, dtype=np.uint8)
    oam[0] = 20
    oam[3] = 10

    mask = rasterize_oam_rectangles(oam, sprite_height=16, y_offset=1)

    assert mask[21, 10]
    assert not mask[20, 10]


def test_rasterize_oam_rectangles_skips_zero_y_padding_by_default() -> None:
    oam = np.zeros(OAM_NUM_BYTES, dtype=np.uint8)

    mask = rasterize_oam_rectangles(oam, sprite_height=16)

    assert not mask.any()


def test_resize_mask_nearest_preserves_boolean_values() -> None:
    mask = np.zeros((4, 4), dtype=bool)
    mask[2:, 1:3] = True

    resized = resize_mask_nearest(mask, (8, 8))

    assert resized.dtype == np.bool_
    assert resized.shape == (8, 8)
    assert resized[4:, 2:6].all()
    assert not resized[:4].any()


def test_align_nes_mask_to_normalized_frame_applies_center_crop_offsets() -> None:
    mask = np.zeros((240, 256), dtype=bool)
    mask[8, 16] = True
    mask[7, 16] = True
    mask[8, 15] = True

    aligned = align_nes_mask_to_normalized_frame(mask, (224, 224))

    assert aligned.shape == (224, 224)
    assert aligned[0, 0]
    assert int(aligned.sum()) == 1


def test_center_crop_mask_rejects_oversized_crop() -> None:
    mask = np.zeros((2, 2), dtype=bool)

    with pytest.raises(ValueError, match="larger than mask shape"):
        center_crop_mask(mask, (3, 2))


def test_extract_oam_from_ram_frame_uses_kept_address_metadata(tmp_path) -> None:
    kept_addresses = list(range(OAM_START_ADDRESS, OAM_START_ADDRESS + OAM_NUM_BYTES))
    (tmp_path / "ram_addresses.json").write_text(
        json.dumps({"kept_addresses": kept_addresses})
    )
    ram_frame = np.arange(OAM_NUM_BYTES, dtype=np.uint8)

    oam_frame = extract_oam_from_ram_frame(ram_frame, data_dir=tmp_path)

    np.testing.assert_array_equal(oam_frame.values, ram_frame)
    assert oam_frame.source == "ram_addresses.json:0x0200-0x02ff"


def test_extract_oam_from_ram_frame_rejects_incomplete_metadata(tmp_path) -> None:
    (tmp_path / "ram_addresses.json").write_text(json.dumps({"kept_addresses": [0x200]}))
    ram_frame = np.array([1], dtype=np.uint8)

    with pytest.raises(ValueError, match="complete CPU-side OAM shadow"):
        extract_oam_from_ram_frame(ram_frame, data_dir=tmp_path)


def test_load_oam_from_raw_ram_uses_matching_recording_stem(tmp_path) -> None:
    raw_ram = np.zeros((2, 2048), dtype=np.uint8)
    expected_oam = np.arange(OAM_NUM_BYTES, dtype=np.uint8)
    raw_ram[1, OAM_START_ADDRESS:OAM_START_ADDRESS + OAM_NUM_BYTES] = expected_oam
    np.save(tmp_path / "sample.name.ram.npy", raw_ram)

    oam_frame = load_oam_from_raw_ram(tmp_path, "sample.name.npz", 1)

    np.testing.assert_array_equal(oam_frame.values, expected_oam)
    assert oam_frame.source == "sample.name.ram.npy:0x0200-0x02ff"