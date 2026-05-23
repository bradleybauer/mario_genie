from __future__ import annotations

import numpy as np

from src.data.raw_alignment import (
    resolve_recording_base,
    scan_raw_recording_bases,
    shift_array_to_next_frame,
    shift_first_axis_to_next_frame,
)


def test_resolve_recording_base_strips_known_suffix(tmp_path) -> None:
    path = tmp_path / "sample.input.npy"

    assert resolve_recording_base(path) == tmp_path / "sample"


def test_scan_raw_recording_bases_uses_ram_sidecars(tmp_path) -> None:
    np.save(tmp_path / "b.ram.npy", np.zeros((1, 2), dtype=np.uint8))
    np.save(tmp_path / "a.ram.npy", np.zeros((1, 2), dtype=np.uint8))
    np.save(tmp_path / "ignored.input.npy", np.zeros(1, dtype=np.uint8))

    bases = scan_raw_recording_bases(tmp_path)

    assert bases == [tmp_path / "a", tmp_path / "b"]


def test_shift_array_to_next_frame_duplicates_first_row() -> None:
    values = np.array([[1, 2], [3, 4], [5, 6]], dtype=np.uint8)

    shifted = shift_array_to_next_frame(values, first_row="duplicate")

    np.testing.assert_array_equal(
        shifted,
        np.array([[1, 2], [1, 2], [3, 4]], dtype=np.uint8),
    )


def test_shift_array_to_next_frame_can_zero_first_row() -> None:
    values = np.array([10, 11, 12, 13], dtype=np.uint8)

    shifted = shift_array_to_next_frame(values, first_row="zero")

    np.testing.assert_array_equal(shifted, np.array([0, 10, 11, 12], dtype=np.uint8))


def test_shift_first_axis_to_next_frame_writes_shifted_copy(tmp_path) -> None:
    source_path = tmp_path / "source.npy"
    output_path = tmp_path / "output.npy"
    np.save(source_path, np.array([10, 11, 12, 13], dtype=np.uint8))

    shift_first_axis_to_next_frame(source_path, output_path, first_row="duplicate")

    np.testing.assert_array_equal(np.load(output_path), np.array([10, 10, 11, 12], dtype=np.uint8))
