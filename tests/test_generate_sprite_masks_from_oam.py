from __future__ import annotations

from pathlib import Path

import numpy as np

from scripts.collect.generate_sprite_masks_from_oam import (
    read_oam_chunk,
    sprite_mask_output_path,
    write_sprite_mask_sidecar,
)
from src.data.oam_sprite_mask import OAM_START_ADDRESS


def _ram_with_one_sprite(frame_count: int, y_values: list[int], x_values: list[int]) -> np.ndarray:
    ram = np.zeros((frame_count, 2048), dtype=np.uint8)
    for frame_index, (sprite_y, sprite_x) in enumerate(zip(y_values, x_values, strict=True)):
        ram[frame_index, OAM_START_ADDRESS] = sprite_y
        ram[frame_index, OAM_START_ADDRESS + 3] = sprite_x
    return ram


def test_read_oam_chunk_extracts_dense_ram_oam_and_aligns_rows() -> None:
    ram = _ram_with_one_sprite(3, [10, 20, 30], [5, 6, 7])

    oam = read_oam_chunk(ram, 0, 3, align_raw_ram=True)

    assert oam.shape == (3, 256)
    np.testing.assert_array_equal(oam[:, 0], np.array([10, 10, 20], dtype=np.uint8))
    np.testing.assert_array_equal(oam[:, 3], np.array([5, 5, 6], dtype=np.uint8))


def test_write_sprite_mask_sidecar_generates_video_aligned_bool_masks(tmp_path) -> None:
    raw_dir = tmp_path / "raw"
    output_dir = tmp_path / "normalized"
    raw_dir.mkdir()
    base = raw_dir / "sample"
    ram = _ram_with_one_sprite(3, [10, 20, 0xEF], [5, 6, 7])
    np.save(str(base) + ".ram.npy", ram)
    np.save(str(base) + ".frames.npy", np.arange(3, dtype=np.uint32))

    result = write_sprite_mask_sidecar(base, output_dir=output_dir, chunk_frames=2)

    assert result.written
    assert not Path(str(base) + ".sprite_mask.npy").exists()
    assert result.output_path == output_dir.resolve() / "sample.sprite_mask.npy"
    mask = np.load(result.output_path)
    assert mask.dtype == np.bool_
    assert mask.shape == (3, 240, 256)

    assert mask[0, 10:26, 5:13].all()
    assert not mask[0, 9, 5]
    assert int(mask[0].sum()) == 8 * 16

    assert mask[1, 10:26, 5:13].all()
    assert int(mask[1].sum()) == 8 * 16

    assert mask[2, 20:36, 6:14].all()
    assert int(mask[2].sum()) == 8 * 16


def test_write_sprite_mask_sidecar_skips_existing_output_without_overwrite(tmp_path) -> None:
    raw_dir = tmp_path / "raw"
    output_dir = tmp_path / "normalized"
    raw_dir.mkdir()
    output_dir.mkdir()
    base = raw_dir / "sample"
    np.save(str(base) + ".ram.npy", np.zeros((1, 2048), dtype=np.uint8))
    np.save(output_dir / "sample.sprite_mask.npy", np.zeros((1, 240, 256), dtype=bool))

    result = write_sprite_mask_sidecar(base, output_dir=output_dir)

    assert result.skipped
    assert result.reason == "exists"


def test_sprite_mask_output_path_uses_output_dir_not_raw_dir(tmp_path) -> None:
    raw_base = tmp_path / "raw" / "sample"
    output_dir = tmp_path / "normalized"

    assert sprite_mask_output_path(raw_base, output_dir) == output_dir.resolve() / "sample.sprite_mask.npy"