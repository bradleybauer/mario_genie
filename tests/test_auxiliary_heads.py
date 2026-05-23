"""Tests for auxiliary heads (next-frame predictor and temporal smoothness)."""
from __future__ import annotations

import torch
import pytest

from src.models.auxiliary_heads import (
    NextFramePredictor,
    align_actions_to_latent_time,
    temporal_smoothness_loss,
)


# ---------------------------------------------------------------------------
# Shape constants matching a typical video VAE setup
# ---------------------------------------------------------------------------
B = 2
C = 16            # latent_channels
T_LAT = 10        # latent temporal frames
H, W = 7, 7       # spatial latent size
T_INPUT = 19       # input frames (clip_frames=16 + context_frames=3)
NUM_ACTIONS = 42
PROJECTED_C = C // 2
FLATTENED_PROJECTED_DIM = PROJECTED_C * H * W


@pytest.fixture
def posterior_mean() -> torch.Tensor:
    return torch.randn(B, C, T_LAT, H, W, requires_grad=True)


@pytest.fixture
def actions() -> torch.Tensor:
    return torch.randint(0, NUM_ACTIONS, (B, T_INPUT))


# ---------------------------------------------------------------------------
# Temporal alignment helpers
# ---------------------------------------------------------------------------

class TestAlignActionsToLatentTime:
    def test_output_shape(self, actions: torch.Tensor) -> None:
        aligned = align_actions_to_latent_time(actions, T_LAT)
        assert aligned.shape == (B, T_LAT)

    def test_selects_even_indices(self, actions: torch.Tensor) -> None:
        aligned = align_actions_to_latent_time(actions, T_LAT)
        for k in range(T_LAT):
            assert (aligned[:, k] == actions[:, 2 * k]).all()


# ---------------------------------------------------------------------------
# NextFramePredictor
# ---------------------------------------------------------------------------

class TestNextFramePredictor:
    def test_output_shapes(self, posterior_mean: torch.Tensor, actions: torch.Tensor) -> None:
        predictor = NextFramePredictor(
            latent_dim=C,
            latent_height=H,
            latent_width=W,
            num_actions=NUM_ACTIONS,
        )
        preds, targets = predictor(posterior_mean, actions)
        assert preds.shape == (B, T_LAT - 1, FLATTENED_PROJECTED_DIM)
        assert targets.shape == (B, T_LAT - 1, FLATTENED_PROJECTED_DIM)

    def test_gradient_flows_to_encoder(self, posterior_mean: torch.Tensor, actions: torch.Tensor) -> None:
        predictor = NextFramePredictor(
            latent_dim=C,
            latent_height=H,
            latent_width=W,
            num_actions=NUM_ACTIONS,
        )
        preds, targets = predictor(posterior_mean, actions)
        loss = torch.nn.functional.mse_loss(preds, targets)
        loss.backward()
        assert posterior_mean.grad is not None
        assert posterior_mean.grad.abs().sum() > 0

    def test_loss_is_scalar(self, posterior_mean: torch.Tensor, actions: torch.Tensor) -> None:
        predictor = NextFramePredictor(
            latent_dim=C,
            latent_height=H,
            latent_width=W,
            num_actions=NUM_ACTIONS,
        )
        preds, targets = predictor(posterior_mean, actions)
        loss = torch.nn.functional.mse_loss(preds, targets)
        assert loss.ndim == 0
        assert loss.item() >= 0


# ---------------------------------------------------------------------------
# Temporal Smoothness
# ---------------------------------------------------------------------------

class TestTemporalSmoothness:
    def test_returns_scalar(self, posterior_mean: torch.Tensor) -> None:
        loss = temporal_smoothness_loss(posterior_mean)
        assert loss.ndim == 0

    def test_range(self, posterior_mean: torch.Tensor) -> None:
        loss = temporal_smoothness_loss(posterior_mean)
        # 1 - cosine_sim: range [0, 2] but typically [0, 1] for non-adversarial inputs
        assert 0.0 <= loss.item() <= 2.0

    def test_identical_frames_near_zero(self) -> None:
        # If all temporal frames are identical, temporal smoothness should be ~0
        z = torch.randn(1, C, 1, H, W).expand(1, C, T_LAT, H, W).clone()
        z.requires_grad_(True)
        loss = temporal_smoothness_loss(z)
        assert loss.item() < 1e-5

    def test_gradient_flows(self, posterior_mean: torch.Tensor) -> None:
        loss = temporal_smoothness_loss(posterior_mean)
        loss.backward()
        assert posterior_mean.grad is not None
