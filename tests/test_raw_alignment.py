from __future__ import annotations

import numpy as np

from src.data.raw_alignment import fix_recording_alignment, resolve_recording_base


def write_recording(base, *, include_wram: bool = True) -> None:
    np.save(str(base) + ".frames.npy", np.arange(4, dtype=np.uint32))
    np.save(str(base) + ".input.npy", np.array([10, 11, 12, 13], dtype=np.uint8))
    np.save(
        str(base) + ".ram.npy",
        np.array(
            [
                [1, 2],
                [3, 4],
                [5, 6],
                [7, 8],
            ],
            dtype=np.uint8,
        ),
    )
    if include_wram:
        np.save(
            str(base) + ".wram.npy",
            np.array([[21], [22], [23], [24]], dtype=np.uint8),
        )


def test_resolve_recording_base_strips_known_suffix(tmp_path) -> None:
    path = tmp_path / "sample.input.npy"

    assert resolve_recording_base(path) == tmp_path / "sample"


def test_fix_recording_alignment_dry_run_leaves_arrays_unchanged(tmp_path) -> None:
    base = tmp_path / "sample"
    write_recording(base)

    result = fix_recording_alignment(base, apply=False)

    assert not result.applied
    assert [info.path.name for info in result.arrays] == [
        "sample.input.npy",
        "sample.ram.npy",
        "sample.wram.npy",
    ]
    np.testing.assert_array_equal(np.load(str(base) + ".input.npy"), np.array([10, 11, 12, 13], dtype=np.uint8))


def test_fix_recording_alignment_shifts_sidecars_one_frame_later(tmp_path) -> None:
    base = tmp_path / "sample"
    write_recording(base)

    result = fix_recording_alignment(base, apply=True)

    assert result.applied
    np.testing.assert_array_equal(np.load(str(base) + ".input.npy"), np.array([10, 10, 11, 12], dtype=np.uint8))
    np.testing.assert_array_equal(
        np.load(str(base) + ".ram.npy"),
        np.array([[1, 2], [1, 2], [3, 4], [5, 6]], dtype=np.uint8),
    )
    np.testing.assert_array_equal(np.load(str(base) + ".wram.npy"), np.array([[21], [21], [22], [23]], dtype=np.uint8))


def test_fix_recording_alignment_can_zero_first_input_row(tmp_path) -> None:
    base = tmp_path / "sample"
    write_recording(base, include_wram=False)

    fix_recording_alignment(base, apply=True, first_input_row="zero")

    np.testing.assert_array_equal(np.load(str(base) + ".input.npy"), np.array([0, 10, 11, 12], dtype=np.uint8))
