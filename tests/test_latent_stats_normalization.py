from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from src.models.latent_utils import load_latent_normalization

PROJECT_ROOT = Path(__file__).resolve().parents[1]
project_root_str = str(PROJECT_ROOT)
if project_root_str not in sys.path:
    sys.path.insert(0, project_root_str)


def _load_module(module_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


class _FakeStreamingVAE:
    def init_encode_stream_state(self) -> dict[str, int]:
        return {"calls": 0}

    def encode_stream(
        self,
        one_hot: torch.Tensor,
        state: dict[str, int],
        *,
        final: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, int]]:
        calls = int(state["calls"])
        frame_count = int(one_hot.shape[2])
        values = torch.arange(frame_count, dtype=one_hot.dtype, device=one_hot.device).view(1, 1, frame_count, 1, 1)
        mean = values + calls * 10
        logvar = values - 100 - calls * 10
        return mean, logvar, {"calls": calls + 1}


def test_encode_file_stores_latents_and_logvars(tmp_path: Path) -> None:
    encode_latents = _load_module(
        "encode_video_latents_script_encode", PROJECT_ROOT / "scripts" / "collect" / "encode_video_latents.py"
    )

    frames = np.zeros((5, 2, 2), dtype=np.uint8)
    latents, logvars = encode_latents.encode_file(
        _FakeStreamingVAE(),
        frames,
        num_colors=2,
        batch_frames=2,
        min_batch_frames=1,
        onehot_dtype=torch.float32,
        device=torch.device("cpu"),
        autocast_ctx=torch.no_grad(),
        auto_batch_shrink=True,
    )

    assert latents.dtype == np.float16
    assert logvars.dtype == np.float16
    assert latents.shape == (1, 5, 1, 1)
    assert logvars.shape == latents.shape
    np.testing.assert_array_equal(latents.reshape(-1), np.array([0, 1, 10, 11, 20], dtype=np.float16))
    np.testing.assert_array_equal(logvars.reshape(-1), np.array([-100, -99, -110, -109, -120], dtype=np.float16))

    out_path = tmp_path / "clip.npz"
    np.savez_compressed(out_path, latents=latents, logvars=logvars, actions=np.zeros((5, 1), dtype=np.uint8))
    assert encode_latents.latent_output_is_complete(out_path)

    old_path = tmp_path / "old_clip.npz"
    np.savez_compressed(old_path, latents=latents, actions=np.zeros((5, 1), dtype=np.uint8))
    assert not encode_latents.latent_output_is_complete(old_path)


def test_shard_paths_for_process() -> None:
    encode_latents = _load_module(
        "encode_video_latents_script_shard", PROJECT_ROOT / "scripts" / "collect" / "encode_video_latents.py"
    )
    paths = [Path(f"clip_{idx}.npz") for idx in range(7)]

    assert encode_latents.shard_paths_for_process(paths, process_index=0, num_processes=3) == [
        Path("clip_0.npz"),
        Path("clip_3.npz"),
        Path("clip_6.npz"),
    ]
    assert encode_latents.shard_paths_for_process(paths, process_index=1, num_processes=3) == [
        Path("clip_1.npz"),
        Path("clip_4.npz"),
    ]
    assert encode_latents.shard_paths_for_process(paths, process_index=2, num_processes=3) == [
        Path("clip_2.npz"),
        Path("clip_5.npz"),
    ]


def test_compute_latent_component_stats_schema(tmp_path: Path) -> None:
    encode_latents = _load_module(
        "encode_video_latents_script", PROJECT_ROOT / "scripts" / "collect" / "encode_video_latents.py"
    )

    latents_a = np.arange(2 * 3 * 2 * 2, dtype=np.float16).reshape(2, 3, 2, 2)
    latents_b = (latents_a + 1).astype(np.float16)
    actions = np.zeros((3,), dtype=np.uint8)

    np.savez_compressed(tmp_path / "a.npz", latents=latents_a, actions=actions)
    np.savez_compressed(tmp_path / "b.npz", latents=latents_b, actions=actions)

    stats = encode_latents.compute_latent_component_stats(sorted(tmp_path.glob("*.npz")))

    assert stats["latent_stats_version"] == 2
    assert stats["normalization_scheme"] == "component_chw_shared_time"
    assert stats["latent_shape"] == {"channels": 2, "height": 2, "width": 2}
    assert stats["count_per_component"] == 6

    component_mean = np.asarray(stats["component_mean"], dtype=np.float32)
    component_std = np.asarray(stats["component_std"], dtype=np.float32)
    component_std_clamped = np.asarray(stats["component_std_clamped"], dtype=np.float32)

    assert component_mean.shape == (2, 2, 2)
    assert component_std.shape == (2, 2, 2)
    assert component_std_clamped.shape == (2, 2, 2)
    assert np.isfinite(component_mean).all()
    assert np.isfinite(component_std).all()
    assert np.isfinite(component_std_clamped).all()
    assert float(component_std_clamped.min()) >= float(stats["std_epsilon"])

    # Old channel-only keys should not be present in the new strict schema.
    assert "channel_mean" not in stats
    assert "channel_std" not in stats
    assert "channel_std_clamped" not in stats


def test_load_latent_normalization_requires_component_schema(tmp_path: Path) -> None:
    old_schema = {
        "channel_mean": [0.0, 0.0],
        "channel_std": [1.0, 1.0],
        "std_epsilon": 1e-6,
    }
    old_stats_path = tmp_path / "old_stats.json"
    with old_stats_path.open("w") as f:
        json.dump(old_schema, f)

    with pytest.raises(ValueError, match="missing latent_stats_version"):
        load_latent_normalization(
            stats_path=old_stats_path,
            latent_channels=2,
            latent_height=2,
            latent_width=2,
            device=torch.device("cpu"),
        )

    missing_clamped_schema = {
        "latent_stats_version": 2,
        "normalization_scheme": "component_chw_shared_time",
        "std_epsilon": 1e-6,
        "component_mean": [[[0.1, 0.2], [0.3, 0.4]], [[-0.1, -0.2], [-0.3, -0.4]]],
        "component_std": [[[1.0, 2.0], [3.0, 4.0]], [[1.0, 2.0], [3.0, 4.0]]],
    }
    missing_clamped_path = tmp_path / "missing_clamped.json"
    with missing_clamped_path.open("w") as f:
        json.dump(missing_clamped_schema, f)

    with pytest.raises(ValueError, match="missing component_mean/component_std_clamped"):
        load_latent_normalization(
            stats_path=missing_clamped_path,
            latent_channels=2,
            latent_height=2,
            latent_width=2,
            device=torch.device("cpu"),
        )

    new_schema = {
        "latent_stats_version": 2,
        "normalization_scheme": "component_chw_shared_time",
        "std_epsilon": 1e-6,
        "component_mean": [[[0.1, 0.2], [0.3, 0.4]], [[-0.1, -0.2], [-0.3, -0.4]]],
        "component_std": [[[1.0, 2.0], [3.0, 4.0]], [[1.0, 2.0], [3.0, 4.0]]],
        "component_std_clamped": [[[1.0, 2.0], [3.0, 4.0]], [[1.0, 2.0], [3.0, 4.0]]],
    }
    new_stats_path = tmp_path / "new_stats.json"
    with new_stats_path.open("w") as f:
        json.dump(new_schema, f)

    norm = load_latent_normalization(
        stats_path=new_stats_path,
        latent_channels=2,
        latent_height=2,
        latent_width=2,
        device=torch.device("cpu"),
    )

    assert norm.mean.shape == (1, 2, 1, 2, 2)
    assert norm.std.shape == (1, 2, 1, 2, 2)
    assert norm.version == 2
    assert norm.scheme == "component_chw_shared_time"

    unsupported_version_schema = dict(new_schema)
    unsupported_version_schema["latent_stats_version"] = 3
    unsupported_version_path = tmp_path / "unsupported_version.json"
    with unsupported_version_path.open("w") as f:
        json.dump(unsupported_version_schema, f)

    with pytest.raises(ValueError, match="latent_stats_version=3 is not supported"):
        load_latent_normalization(
            stats_path=unsupported_version_path,
            latent_channels=2,
            latent_height=2,
            latent_width=2,
            device=torch.device("cpu"),
        )
