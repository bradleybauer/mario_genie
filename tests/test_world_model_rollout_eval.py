from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.eval.world_model_rollout import (
    aggregate_suite_results,
    align_sprite_mask_clip,
    compute_frame_attribution_metrics,
    compute_latent_step_metrics,
    decompose_pixel_error,
    infer_default_context_latents,
    save_eval_suite,
    load_eval_suite,
    slice_shifted_actions,
)


def test_decompose_pixel_error_splits_vae_and_dynamics() -> None:
    attr = decompose_pixel_error(vae_oracle_acc=0.90, wm_rollout_acc=0.70)
    assert attr["total_error"] == pytest.approx(0.30)
    assert attr["vae_error"] == pytest.approx(0.10)
    assert attr["dynamics_excess_error"] == pytest.approx(0.20)
    assert attr["dynamics_share"] == pytest.approx(2.0 / 3.0)


def test_decompose_pixel_error_clamps_when_wm_matches_or_exceeds_oracle() -> None:
    attr = decompose_pixel_error(vae_oracle_acc=0.80, wm_rollout_acc=0.82)
    assert attr["vae_error"] == pytest.approx(0.20)
    assert attr["dynamics_excess_error"] == pytest.approx(0.0)
    assert attr["dynamics_share"] == pytest.approx(0.0)


def test_frame_attribution_metrics_separate_sprite_bg_and_changed() -> None:
    # 2 frames of 4x4 pixels
    prev_gt = np.zeros((4, 4), dtype=np.uint8)
    gt = np.zeros((2, 4, 4), dtype=np.uint8)
    gt[0, 0, 0] = 5  # changed pixel inside sprite
    gt[0, 3, 3] = 2  # changed pixel in background
    gt[1] = gt[0]

    sprite_mask = np.zeros((2, 4, 4), dtype=bool)
    sprite_mask[:, 0:2, 0:2] = True  # 4 sprite pixels per frame, 12 bg pixels

    # Oracle is perfect; prediction gets sprite changed pixel wrong on frame 0
    oracle = gt.copy()
    pred = gt.copy()
    pred[0, 0, 0] = 0

    metrics = compute_frame_attribution_metrics(
        pred_indices=pred,
        gt_indices=gt,
        prev_gt_frame=prev_gt,
        sprite_mask=sprite_mask,
        oracle_indices=oracle,
    )

    assert metrics["acc_all"][0] == pytest.approx(15.0 / 16.0)
    assert metrics["acc_sprite"][0] == pytest.approx(3.0 / 4.0)
    assert metrics["acc_bg"][0] == pytest.approx(1.0)
    # 2 changed pixels on frame 0: (0,0) wrong and (3,3) right -> 0.5
    assert metrics["acc_changed"][0] == pytest.approx(0.5)
    # Frame 1 has zero changed pixels -> None
    assert metrics["acc_changed"][1] is None
    assert metrics["oracle_agree_sprite"][0] == pytest.approx(3.0 / 4.0)
    assert metrics["oracle_agree_all"][1] == pytest.approx(1.0)


def test_latent_step_metrics_skill_norm_and_delta_cosine() -> None:
    seed = torch.zeros((1, 2, 1, 2, 2), dtype=torch.float32)
    gt = torch.ones((1, 2, 2, 2, 2), dtype=torch.float32)
    gt[:, :, 1] = 2.0
    # Perfect prediction on step 0, half-magnitude on step 1
    pred = torch.ones((1, 2, 2, 2, 2), dtype=torch.float32)

    m = compute_latent_step_metrics(pred_latents=pred, gt_latents=gt, last_seed_latent=seed)
    assert m["latent_mse"][0] == pytest.approx(0.0)
    assert m["copy_baseline_mse"][0] == pytest.approx(1.0)
    assert m["skill_vs_copy"][0] == pytest.approx(1.0)
    assert m["norm_ratio"][0] == pytest.approx(1.0)
    assert m["delta_cosine"][0] == pytest.approx(1.0)

    assert m["latent_mse"][1] == pytest.approx(1.0)
    assert m["copy_baseline_mse"][1] == pytest.approx(4.0)
    assert m["skill_vs_copy"][1] == pytest.approx(0.75)
    assert m["norm_ratio"][1] == pytest.approx(0.5)


def test_slice_shifted_actions_clamps_boundaries() -> None:
    actions = np.arange(10, dtype=np.int64)[:, None]
    s_neg = slice_shifted_actions(actions, seed_start=0, length=4, shift=-1)
    s_zero = slice_shifted_actions(actions, seed_start=0, length=4, shift=0)
    s_pos = slice_shifted_actions(actions, seed_start=7, length=4, shift=1)

    assert s_neg[:, 0].tolist() == [0, 0, 1, 2]
    assert s_zero[:, 0].tolist() == [0, 1, 2, 3]
    assert s_pos[:, 0].tolist() == [8, 9, 9, 9]


def test_infer_default_context_latents_prefers_run_config() -> None:
    mc = {"max_latents": 259}
    rc = {"data": {"context_latents": 255}, "training": {"context_latents": 255}}
    assert infer_default_context_latents(mc, rc) == 255
    assert infer_default_context_latents(mc, None) == 258


def test_align_sprite_mask_clip_crops_native_nes_mask() -> None:
    nes_mask = np.zeros((3, 240, 256), dtype=bool)
    nes_mask[:, 8:232, 16:240] = True
    aligned = align_sprite_mask_clip(nes_mask, (224, 224))
    assert aligned.shape == (3, 224, 224)
    assert aligned.all()


def test_suite_roundtrip_and_aggregation(tmp_path: Path) -> None:
    suite = {
        "suite_version": 1,
        "num_clips": 1,
        "clips": [{"clip_id": "clip_00", "episode": "a.npz", "rollout_start_frame": 300, "regime": "active_sprite"}],
    }
    p = tmp_path / "suite.json"
    save_eval_suite(suite, p)
    loaded = load_eval_suite(p)
    assert loaded == suite

    dummy_clip = {
        "vae_oracle": {
            "mean_acc_all": 0.95,
            "mean_acc_sprite": 0.90,
            "mean_acc_bg": 0.96,
            "mean_acc_changed": 0.85,
            "mean_ce_all": 0.1,
            "mean_ce_sprite": 0.2,
        },
        "teacher_forced_1step": {
            "latent_mse": 0.05,
            "latent_mae": 0.1,
            "copy_baseline_mse": 0.20,
            "delta_cosine": 0.8,
            "step1_acc_all": 0.92,
            "step1_acc_sprite": 0.85,
            "step1_acc_bg": 0.93,
            "step1_oracle_agree_all": 0.96,
            "step1_oracle_agree_sprite": 0.91,
        },
        "rollout_mean": {
            "latent_mse": 0.20,
            "latent_mae": 0.30,
            "copy_baseline_mse": 0.40,
            "norm_ratio": 0.98,
            "acc_all": 0.85,
            "acc_sprite": 0.70,
            "acc_bg": 0.88,
            "acc_changed": 0.60,
            "oracle_agree_all": 0.87,
            "oracle_agree_sprite": 0.74,
        },
        "horizons": {
            "1": {
                "latent_mse": 0.05,
                "latent_mae": 0.1,
                "copy_baseline_mse": 0.20,
                "skill_vs_copy": 0.75,
                "norm_ratio": 1.0,
                "drift_ratio": 1.0,
                "vae_oracle_acc_all": 0.95,
                "vae_oracle_acc_sprite": 0.90,
                "rollout_acc_all": 0.92,
                "rollout_acc_sprite": 0.85,
                "rollout_acc_bg": 0.93,
                "rollout_acc_changed": 0.80,
                "oracle_agree_all": 0.96,
                "oracle_agree_sprite": 0.91,
                "vae_error_all": 0.05,
                "dynamics_excess_error_all": 0.03,
                "dynamics_share_all": 0.375,
                "vae_error_sprite": 0.10,
                "dynamics_excess_error_sprite": 0.05,
                "dynamics_share_sprite": 1.0 / 3.0,
            }
        },
        "counterfactual": {
            "horizon": 8,
            "has_non_noop_gt": True,
            "gt_rollout_mse": 0.10,
            "noop_rollout_mse": 0.25,
            "gt_vs_noop_mse_gain": 0.15,
            "gt_beats_noop": True,
            "right_vs_noop": {"latent_rms": 0.4, "pixel_diff_all": 0.1, "pixel_diff_sprite": 0.3, "pixel_diff_bg": 0.05},
            "right_vs_left": {"latent_rms": 0.5, "pixel_diff_all": 0.12, "pixel_diff_sprite": 0.35, "pixel_diff_bg": 0.06},
            "right_jump_vs_right": {"latent_rms": 0.3, "pixel_diff_all": 0.08, "pixel_diff_sprite": 0.25, "pixel_diff_bg": 0.04},
        },
        "action_alignment": {
            "horizon": 8,
            "has_action_transition": True,
            "mse_by_shift": {"-1": 0.15, "0": 0.10, "1": 0.18},
            "best_shift": 0,
        },
        "timing": {"wm_step_ms": 50.0, "vae_decode_step_ms": 20.0, "num_steps": 60},
    }

    agg = aggregate_suite_results(clip_results=[dummy_clip], horizons=(1,), temporal_stride=1)
    assert agg["teacher_forced_1step"]["skill_vs_copy"] == pytest.approx(0.75)
    assert agg["rollout_mean"]["dynamics_share_sprite"] == pytest.approx(2.0 / 3.0)
    assert agg["counterfactual"]["gt_beats_noop_rate"] == pytest.approx(1.0)
    assert agg["action_alignment"]["best_shift"] == 0
    assert agg["timing"]["fps"] == pytest.approx(1000.0 / 70.0)
