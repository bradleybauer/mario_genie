from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

pytest.importorskip("diffusers")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
project_root_str = str(PROJECT_ROOT)
if project_root_str not in sys.path:
    sys.path.insert(0, project_root_str)

from src.models.video_dit import VideoLatentDiTDiffusers


def _make_model(**kwargs) -> VideoLatentDiTDiffusers:
    defaults = dict(
        latent_channels=8,
        num_actions=16,
        action_frame_count=2,
        d_model=32,
        num_encoder_layers=2,
        num_decoder_layers=2,
        num_heads=4,
        max_latents=32,
    )
    defaults.update(kwargs)
    return VideoLatentDiTDiffusers(**defaults)


def test_forward_output_shape() -> None:
    model = _make_model()
    B, C, ctx, fut, H, W = 2, 8, 4, 1, 4, 4
    noisy_latents = torch.randn(B, C, ctx + fut, H, W)
    actions = torch.randint(0, 16, (B, ctx + fut, 2), dtype=torch.long)
    timesteps = torch.rand(B)

    velocity = model(noisy_latents, actions, timesteps)

    assert velocity.shape == (B, C, fut, H, W)


def test_forward_single_timestep_broadcasts() -> None:
    model = _make_model(latent_channels=4, num_actions=8, d_model=24)
    B, ctx, fut = 3, 3, 1
    noisy_latents = torch.randn(B, 4, ctx + fut, 3, 3)
    actions = torch.randint(0, 8, (B, ctx + fut, 2), dtype=torch.long)

    velocity = model(noisy_latents, actions, torch.tensor([0.5]))

    assert velocity.shape == (B, 4, fut, 3, 3)


def test_uses_diffusers_timestep_scale() -> None:
    model = _make_model()

    assert model.time_proj.scale == 1000.0


def test_encode_decode_matches_forward() -> None:
    """encode_history + decode_future must produce the same result as forward()."""
    model = _make_model()
    model.eval()
    B, C, ctx, fut, H, W = 2, 8, 4, 1, 4, 4
    noisy_latents = torch.randn(B, C, ctx + fut, H, W)
    actions = torch.randint(0, 16, (B, ctx + fut, 2), dtype=torch.long)
    timesteps = torch.rand(B)

    with torch.no_grad():
        vel_forward = model(noisy_latents, actions, timesteps)

        encoded = model.encode_history(noisy_latents[:, :, :ctx], actions[:, :ctx])
        vel_split = model.decode_future(
            noisy_latents[:, :, ctx:], actions, timesteps, encoded
        )

    assert torch.allclose(vel_forward, vel_split, atol=1e-5)


def test_encode_history_cached_across_steps() -> None:
    """Calling decode_future multiple times with the same encoded_history is consistent."""
    model = _make_model()
    model.eval()
    B, C, ctx, fut, H, W = 1, 8, 4, 1, 3, 3
    history = torch.randn(B, C, ctx, H, W)
    history_actions = torch.randint(0, 16, (B, ctx, 2), dtype=torch.long)
    future = torch.randn(B, C, fut, H, W)
    actions = torch.randint(0, 16, (B, ctx + fut, 2), dtype=torch.long)

    with torch.no_grad():
        encoded = model.encode_history(history, history_actions)
        t = torch.tensor([0.5])
        v1 = model.decode_future(future, actions, t, encoded)
        v2 = model.decode_future(future, actions, t, encoded)

    assert torch.allclose(v1, v2)


def test_dropped_action_conditioning_is_invariant_to_action_ids() -> None:
    model = _make_model()
    model.eval()
    B, C, ctx, fut, H, W = 2, 8, 4, 1, 4, 4
    noisy_latents = torch.randn(B, C, ctx + fut, H, W)
    actions_a = torch.randint(0, 16, (B, ctx + fut, 2), dtype=torch.long)
    actions_b = torch.randint(0, 16, (B, ctx + fut, 2), dtype=torch.long)
    timesteps = torch.rand(B)
    dropped = torch.zeros(B)

    with torch.no_grad():
        vel_a = model(
            noisy_latents,
            actions_a,
            timesteps,
            action_cond_scale=dropped,
        )
        vel_b = model(
            noisy_latents,
            actions_b,
            timesteps,
            action_cond_scale=dropped,
        )

    assert torch.allclose(vel_a, vel_b, atol=1e-5)


def test_action_tokens_include_temporal_position() -> None:
    model = _make_model()
    actions = torch.tensor([[[3, 7]]], dtype=torch.long)

    with torch.no_grad():
        model.temporal_pos[:, 0].fill_(0.0)
        model.temporal_pos[:, 5].fill_(1.0)
        token_at_zero = model._encode_actions(actions, start_latent=0, dtype=torch.float32)
        token_at_five = model._encode_actions(actions, start_latent=5, dtype=torch.float32)

    assert not torch.allclose(token_at_zero, token_at_five)


def test_encode_decode_matches_forward_when_actions_dropped() -> None:
    model = _make_model()
    model.eval()
    B, C, ctx, fut, H, W = 2, 8, 4, 1, 4, 4
    noisy_latents = torch.randn(B, C, ctx + fut, H, W)
    actions = torch.randint(0, 16, (B, ctx + fut, 2), dtype=torch.long)
    timesteps = torch.rand(B)
    dropped = torch.zeros(B)

    with torch.no_grad():
        vel_forward = model(
            noisy_latents,
            actions,
            timesteps,
            action_cond_scale=dropped,
        )

        encoded = model.encode_history(
            noisy_latents[:, :, :ctx],
            actions[:, :ctx],
            action_cond_scale=dropped,
        )
        vel_split = model.decode_future(
            noisy_latents[:, :, ctx:],
            actions,
            timesteps,
            encoded,
            action_cond_scale=dropped,
        )

    assert torch.allclose(vel_forward, vel_split, atol=1e-5)


def test_rejects_total_frames_exceeding_max_latents() -> None:
    model = _make_model(max_latents=4)
    noisy_latents = torch.randn(1, 8, 5, 2, 2)
    actions = torch.randint(0, 16, (1, 5, 2), dtype=torch.long)

    with pytest.raises(ValueError, match="exceeds max_latents"):
        model(noisy_latents, actions, torch.tensor([0.3]))


def test_rejects_missing_history_or_future_latent() -> None:
    model = _make_model()
    noisy_latents = torch.randn(1, 8, 1, 4, 4)
    actions = torch.randint(0, 16, (1, 1, 2), dtype=torch.long)

    with pytest.raises(ValueError, match="at least one history latent and one future latent"):
        model(noisy_latents, actions, torch.tensor([0.5]))


def test_treats_last_latent_as_the_single_future() -> None:
    model = _make_model()
    noisy_latents = torch.randn(1, 8, 6, 4, 4)
    actions = torch.randint(0, 16, (1, 6, 2), dtype=torch.long)

    velocity = model(noisy_latents, actions, torch.tensor([0.5]))

    assert velocity.shape == (1, 8, 1, 4, 4)


def test_rejects_scalar_action_timesteps() -> None:
    model = _make_model()
    noisy_latents = torch.randn(1, 8, 5, 4, 4)
    actions = torch.randint(0, 16, (1, 5), dtype=torch.long)

    with pytest.raises(ValueError, match="action_frame_count"):
        model(noisy_latents, actions, torch.tensor([0.5]))
