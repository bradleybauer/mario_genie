from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
project_root_str = str(PROJECT_ROOT)
if project_root_str not in sys.path:
    sys.path.insert(0, project_root_str)

from src.data.normalized_dataset import NormalizedSequenceDataset


def test_audio_mode_requires_audio_arrays(tmp_path: Path) -> None:
    np.savez_compressed(
        tmp_path / "sample.npz",
        frames=np.zeros((8, 224, 224), dtype=np.uint8),
        actions=np.zeros((8,), dtype=np.uint8),
        ram=np.zeros((8, 4), dtype=np.uint8),
    )

    with pytest.raises(ValueError, match="missing audio arrays"):
        NormalizedSequenceDataset(tmp_path, clip_frames=4, include_audio=True)


def test_audio_mode_accepts_audio_arrays(tmp_path: Path) -> None:
    np.savez_compressed(
        tmp_path / "sample.npz",
        frames=np.zeros((8, 224, 224), dtype=np.uint8),
        actions=np.zeros((8,), dtype=np.uint8),
        ram=np.zeros((8, 4), dtype=np.uint8),
        audio=np.zeros((8, 400), dtype=np.int16),
        audio_lengths=np.full((8,), 400, dtype=np.uint16),
        audio_sample_rate=np.int32(24000),
    )

    dataset = NormalizedSequenceDataset(tmp_path, clip_frames=4, include_audio=True)
    sample = dataset[0]

    assert sample["frames"].shape == (4, 224, 224)
    assert sample["audio"].shape == (4, 400)
    assert sample["audio_lengths"].shape == (4,)


def test_runtime_frame_resize_supports_half_resolution(tmp_path: Path) -> None:
    np.savez_compressed(
        tmp_path / "sample.npz",
        frames=np.arange(8 * 224 * 224, dtype=np.uint8).reshape(8, 224, 224),
        actions=np.zeros((8,), dtype=np.uint8),
        ram=np.zeros((8, 4), dtype=np.uint8),
    )

    dataset = NormalizedSequenceDataset(tmp_path, clip_frames=4, frame_size=112)
    sample = dataset[0]

    assert dataset.source_frame_height == 224
    assert dataset.source_frame_width == 224
    assert dataset.frame_height == 112
    assert dataset.frame_width == 112
    assert sample["frames"].shape == (4, 112, 112)


def test_sprite_mask_sidecar_is_returned_with_frames(tmp_path: Path) -> None:
    np.savez_compressed(
        tmp_path / "sample.npz",
        frames=np.zeros((8, 224, 224), dtype=np.uint8),
        actions=np.zeros((8,), dtype=np.uint8),
        ram=np.zeros((8, 4), dtype=np.uint8),
    )
    sprite_mask = np.zeros((8, 224, 224), dtype=bool)
    sprite_mask[2:6, 10:20, 30:40] = True
    np.save(tmp_path / "sample.sprite_mask.npy", sprite_mask)

    dataset = NormalizedSequenceDataset(tmp_path, clip_frames=4, include_sprite_masks=True)
    sample = dataset[2]

    assert sample["sprite_mask"].dtype == torch.bool
    assert sample["sprite_mask"].shape == (4, 224, 224)
    assert sample["sprite_mask"][:, 10:20, 30:40].all()


def test_missing_sprite_mask_returns_empty_mask(tmp_path: Path) -> None:
    np.savez_compressed(
        tmp_path / "sample.npz",
        frames=np.zeros((8, 224, 224), dtype=np.uint8),
        actions=np.zeros((8,), dtype=np.uint8),
        ram=np.zeros((8, 4), dtype=np.uint8),
    )

    dataset = NormalizedSequenceDataset(tmp_path, clip_frames=4, include_sprite_masks=True)
    sample = dataset[0]

    assert sample["sprite_mask"].shape == (4, 224, 224)
    assert not sample["sprite_mask"].any()


def test_frames_are_returned_as_uint8_even_if_source_is_int64(tmp_path: Path) -> None:
    np.savez_compressed(
        tmp_path / "sample.npz",
        frames=np.arange(8 * 224 * 224, dtype=np.int64).reshape(8, 224, 224) % 23,
        actions=np.zeros((8,), dtype=np.uint8),
        ram=np.zeros((8, 4), dtype=np.uint8),
    )

    dataset = NormalizedSequenceDataset(tmp_path, clip_frames=4)
    sample = dataset[0]

    assert sample["frames"].dtype == torch.uint8
    assert int(sample["frames"].max().item()) <= 22


def test_ram_mode_can_index_without_frames_array(tmp_path: Path) -> None:
    np.savez_compressed(
        tmp_path / "sample.npz",
        ram=np.zeros((8, 4), dtype=np.uint8),
    )

    dataset = NormalizedSequenceDataset(
        tmp_path,
        clip_frames=4,
        include_frames=False,
        include_ram=True,
    )
    sample = dataset[0]

    assert len(dataset) == 5
    assert sample["ram"].shape == (4, 4)


def test_audio_mode_can_index_without_frames_array(tmp_path: Path) -> None:
    np.savez_compressed(
        tmp_path / "sample.npz",
        audio=np.zeros((8, 400), dtype=np.int16),
        audio_lengths=np.full((8,), 400, dtype=np.uint16),
        audio_sample_rate=np.int32(24000),
    )

    dataset = NormalizedSequenceDataset(
        tmp_path,
        clip_frames=4,
        include_frames=False,
        include_audio=True,
    )
    sample = dataset[0]

    assert len(dataset) == 5
    assert "frames" not in sample
    assert sample["audio"].shape == (4, 400)
    assert sample["audio_lengths"].shape == (4,)


def test_actions_mode_can_index_without_frames_array(tmp_path: Path) -> None:
    np.savez_compressed(
        tmp_path / "sample.npz",
        actions=np.zeros((8,), dtype=np.uint8),
    )

    dataset = NormalizedSequenceDataset(
        tmp_path,
        clip_frames=4,
        include_frames=False,
        include_actions=True,
    )
    sample = dataset[0]

    assert len(dataset) == 5
    assert sample["actions"].shape == (4,)


def test_streaming_npz_slice_reader_matches_full_arrays(tmp_path: Path) -> None:
    frames0 = np.arange(10 * 224 * 224, dtype=np.uint8).reshape(10, 224, 224) % 23
    actions0 = np.arange(10, dtype=np.uint8)
    frames1 = (np.arange(9 * 224 * 224, dtype=np.uint8).reshape(9, 224, 224) + 7) % 23
    actions1 = (np.arange(9, dtype=np.uint8) + 20)
    np.savez_compressed(tmp_path / "ep0.npz", frames=frames0, actions=actions0)
    np.savez(tmp_path / "ep1.npz", frames=frames1, actions=actions1)

    dataset = NormalizedSequenceDataset(
        tmp_path,
        clip_frames=4,
        stride=2,
        include_actions=True,
    )
    # Force low-RAM streaming path (as used when dataset exceeds available RAM)
    dataset.frames_by_file = None
    dataset.actions_by_file = None

    # ep0: starts 0, 2, 4, 6 (4 windows); ep1: starts 0, 2, 4 (3 windows)
    assert len(dataset) == 7
    s_ep0 = dataset[2]
    assert s_ep0["file_idx"] == 0 and s_ep0["start_idx"] == 4
    np.testing.assert_array_equal(s_ep0["frames"].numpy(), frames0[4:8])
    np.testing.assert_array_equal(s_ep0["actions"].numpy(), actions0[4:8])

    s_ep1 = dataset[5]
    assert s_ep1["file_idx"] == 1 and s_ep1["start_idx"] == 2
    np.testing.assert_array_equal(s_ep1["frames"].numpy(), frames1[2:6])
    np.testing.assert_array_equal(s_ep1["actions"].numpy(), actions1[2:6])


def test_frames_npy_sidecar_mmap_and_subset_split(tmp_path: Path) -> None:
    from src.training.training_utils import split_train_eval_dataset

    frames = np.arange(12 * 224 * 224, dtype=np.uint8).reshape(12, 224, 224) % 23
    np.savez_compressed(tmp_path / "ep0.npz", frames=np.zeros_like(frames))
    np.save(tmp_path / "ep0.frames.npy", frames)

    dataset = NormalizedSequenceDataset(tmp_path, clip_frames=4, subset_n=6, seed=7)
    dataset.frames_by_file = None
    assert len(dataset) == 6
    sample = dataset[3]
    start = sample["start_idx"]
    np.testing.assert_array_equal(sample["frames"].numpy(), frames[start:start + 4])

    train_ds, eval_ds = split_train_eval_dataset(dataset, eval_samples=2, seed=42)
    assert eval_ds is not None
    assert len(train_ds) == 4 and len(eval_ds) == 2
    assert isinstance(train_ds.indices, np.ndarray)
    assert set(train_ds.indices.tolist()).isdisjoint(set(eval_ds.indices.tolist()))


def test_packed_sprite_mask_bmz_in_ram_and_streaming(tmp_path: Path) -> None:
    from src.data.normalized_dataset import save_packed_sprite_mask

    frames = np.zeros((10, 224, 224), dtype=np.uint8)
    np.savez_compressed(tmp_path / "ep0.npz", frames=frames)
    mask = np.zeros((10, 224, 224), dtype=bool)
    mask[3:7, 15:25, 40:55] = True
    mask[4, 200:210, 210:223] = True
    save_packed_sprite_mask(tmp_path / "ep0.sprite_mask.bmz", mask)

    dataset = NormalizedSequenceDataset(tmp_path, clip_frames=4, include_sprite_masks=True)
    # Must NOT treat .sprite_mask.bmz as an episode file
    assert dataset.num_files == 1
    np.testing.assert_array_equal(dataset[3]["sprite_mask"].numpy(), mask[3:7])

    # Force low-RAM streaming path for .bmz
    dataset._packed_sprite_masks_by_file = None
    np.testing.assert_array_equal(dataset[3]["sprite_mask"].numpy(), mask[3:7])


def test_balanced_ddp_sharding_partitions_files_evenly() -> None:
    from src.data.normalized_dataset import _balanced_shard_file_indices

    counts = [1000, 900, 800, 700, 100, 100]
    s0 = _balanced_shard_file_indices(counts, shard_rank=0, num_shards=2)
    s1 = _balanced_shard_file_indices(counts, shard_rank=1, num_shards=2)
    assert sorted(s0 + s1) == list(range(len(counts)))
    assert set(s0).isdisjoint(set(s1))
    assert abs(sum(counts[i] for i in s0) - sum(counts[i] for i in s1)) <= 200


def test_clip1_strided_ram_loading_subsamples_frames_and_packed_masks(tmp_path: Path) -> None:
    from src.data.normalized_dataset import save_packed_sprite_mask

    frames = np.arange(10 * 224 * 224, dtype=np.uint8).reshape(10, 224, 224) % 23
    mask = np.zeros((10, 224, 224), dtype=bool)
    for t in range(10):
        mask[t, t * 10:(t + 1) * 10, t * 10:(t + 1) * 10] = True
    np.savez_compressed(tmp_path / "ep0.npz", frames=frames)
    save_packed_sprite_mask(tmp_path / "ep0.sprite_mask.bmz", mask)

    dataset = NormalizedSequenceDataset(tmp_path, clip_frames=1, stride=2, include_sprite_masks=True)
    assert len(dataset) == 5
    assert dataset.frames_by_file is not None
    assert dataset.frames_by_file[0].shape == (5, 224, 224)
    for i in range(5):
        s = dataset[i]
        assert s["start_idx"] == i * 2
        np.testing.assert_array_equal(s["frames"].numpy(), frames[i * 2 : i * 2 + 1])
        np.testing.assert_array_equal(s["sprite_mask"].numpy(), mask[i * 2 : i * 2 + 1])