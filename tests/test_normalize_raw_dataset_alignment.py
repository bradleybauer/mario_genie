from __future__ import annotations

import numpy as np

from scripts.collect.normalize_raw_dataset import (
    build_rgb_lut,
    compute_palette_counts,
    compute_ram_column_stats,
    corrected_per_frame_array,
    corrected_selected_ram,
    corrected_stat_source,
    normalized_index_from_pass2_results,
    rgb_to_palette_indices,
    run_tasks,
    unique_byte_values,
    update_corrected_column_hash,
)


def test_corrected_per_frame_array_shifts_unmarked_recording(tmp_path) -> None:
    base = tmp_path / "sample"
    values = np.array([10, 11, 12, 13], dtype=np.uint8)

    corrected = corrected_per_frame_array(base, values)

    np.testing.assert_array_equal(corrected, np.array([10, 10, 11, 12], dtype=np.uint8))
    np.testing.assert_array_equal(values, np.array([10, 11, 12, 13], dtype=np.uint8))


def test_corrected_stat_source_excludes_unrecoverable_last_unmarked_row(tmp_path) -> None:
    base = tmp_path / "sample"
    values = np.array([10, 11, 12, 13], dtype=np.uint8)

    stat_source = corrected_stat_source(base, values)

    np.testing.assert_array_equal(stat_source, np.array([10, 11, 12], dtype=np.uint8))


def test_corrected_selected_ram_shifts_after_column_selection(tmp_path) -> None:
    base = tmp_path / "sample"
    ram = np.array(
        [
            [1, 2, 3],
            [4, 5, 6],
            [7, 8, 9],
        ],
        dtype=np.uint8,
    )

    corrected = corrected_selected_ram(base, ram, np.array([0, 2]))

    np.testing.assert_array_equal(
        corrected,
        np.array(
            [
                [1, 3],
                [1, 3],
                [4, 6],
            ],
            dtype=np.uint8,
        ),
    )


def test_update_corrected_column_hash_matches_shifted_bytes(tmp_path) -> None:
    import hashlib

    values = np.array([1, 2, 3], dtype=np.uint8)
    actual = hashlib.blake2b(digest_size=16)
    expected = hashlib.blake2b(digest_size=16)

    update_corrected_column_hash(actual, values)
    expected.update(np.array([1, 1, 2], dtype=np.uint8).tobytes())

    assert actual.digest() == expected.digest()


def test_rgb_to_palette_indices_uses_first_duplicate_palette_entry() -> None:
    palette = np.array(
        [
            [1, 2, 3],
            [4, 5, 6],
            [1, 2, 3],
        ],
        dtype=np.uint8,
    )
    frames = np.array(
        [
            [
                [[1, 2, 3], [4, 5, 6]],
            ]
        ],
        dtype=np.uint8,
    )

    indices = rgb_to_palette_indices(frames, build_rgb_lut(palette), palette)

    np.testing.assert_array_equal(indices, np.array([[[0, 1]]], dtype=np.uint8))


def test_rgb_to_palette_indices_maps_unmatched_color_to_nearest_palette_entry() -> None:
    palette = np.array(
        [
            [0, 0, 0],
            [10, 0, 0],
        ],
        dtype=np.uint8,
    )
    frames = np.array(
        [
            [
                [[9, 0, 0], [0, 0, 0]],
            ]
        ],
        dtype=np.uint8,
    )
    lut = build_rgb_lut(palette)

    indices = rgb_to_palette_indices(frames, lut, palette)

    np.testing.assert_array_equal(indices, np.array([[[1, 0]]], dtype=np.uint8))


def test_compute_palette_counts_matches_bincount() -> None:
    indices = np.array(
        [
            [[0, 1, 1], [2, 0, 3]],
            [[3, 3, 0], [1, 2, 2]],
        ],
        dtype=np.uint8,
    )

    counts = compute_palette_counts(indices, num_colors=5)

    np.testing.assert_array_equal(counts, np.array([3, 3, 3, 3, 0], dtype=np.int64))


def test_unique_byte_values_returns_sorted_values() -> None:
    values = np.array([3, 1, 3, 255, 0], dtype=np.uint8)

    unique_values = unique_byte_values(values)

    np.testing.assert_array_equal(unique_values, np.array([0, 1, 3, 255], dtype=np.uint8))


def test_compute_ram_column_stats_matches_per_column_unique() -> None:
    ram = np.array(
        [
            [5, 1, 9],
            [5, 2, 7],
            [3, 2, 9],
            [8, 1, 7],
        ],
        dtype=np.uint8,
    )

    ram_min, ram_max, unique_per_col = compute_ram_column_stats(ram)

    np.testing.assert_array_equal(ram_min, np.array([3, 1, 7], dtype=np.uint8))
    np.testing.assert_array_equal(ram_max, np.array([8, 2, 9], dtype=np.uint8))
    assert unique_per_col == [[3, 5, 8], [1, 2], [7, 9]]


def test_compute_ram_column_stats_handles_byte_valued_uint16_ram() -> None:
    ram = np.array(
        [
            [5, 1, 9],
            [5, 2, 7],
            [3, 2, 9],
            [8, 1, 7],
        ],
        dtype=np.uint16,
    )

    ram_min, ram_max, unique_per_col = compute_ram_column_stats(ram)

    np.testing.assert_array_equal(ram_min, np.array([3, 1, 7], dtype=np.uint16))
    np.testing.assert_array_equal(ram_max, np.array([8, 2, 9], dtype=np.uint16))
    assert unique_per_col == [[3, 5, 8], [1, 2], [7, 9]]


def test_run_tasks_accepts_sparse_original_indices() -> None:
    def fn(index: int) -> dict[str, object]:
        return {"index": index, "name": f"item-{index}"}

    results = run_tasks([0, 2], description="test sparse tasks", fn=fn)

    assert [result["index"] for result in results] == [0, 2]


def test_normalized_index_from_pass2_results_uses_cached_metadata() -> None:
    index = normalized_index_from_pass2_results(
        [
            {
                "filename": "b.npz",
                "frames_shape": (7, 224, 224),
                "audio_shape": (7, 401),
                "ram_shape": (7, 10),
                "video_fps": 60.0,
            },
            {
                "filename": "a.npz",
                "frames_shape": (5, 224, 224),
                "audio_shape": (5, 401),
                "ram_shape": (5, 10),
                "video_fps": 60.0,
            },
        ]
    )

    assert index["version"] == 1
    assert [entry["filename"] for entry in index["files"]] == ["a.npz", "b.npz"]
    assert index["files"][0]["frame_count"] == 5
    assert index["files"][0]["frame_shape"] == [224, 224]
    assert index["files"][0]["audio_width"] == 401
    assert index["files"][0]["ram_columns"] == 10
