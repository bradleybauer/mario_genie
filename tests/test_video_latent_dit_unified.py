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

from src.models.video_dit_unified import VideoLatentDiTUnified


def _make_model(**kwargs) -> VideoLatentDiTUnified:
    defaults = dict(
        latent_channels=8,
        num_actions=16,
        action_frame_count=2,
        d_model=32,
        num_layers=2,
        num_heads=4,
        max_latents=32,
    )
    defaults.update(kwargs)
    return VideoLatentDiTUnified(**defaults)


def test_unified_forward_output_shape() -> None:
    model = _make_model()
    batch, channels, context_latents, height, width = 2, 8, 4, 4, 4
    latents = torch.randn(batch, channels, context_latents + 1, height, width)
    actions = torch.randint(0, 16, (batch, context_latents + 1, 2), dtype=torch.long)
    timesteps = torch.rand(batch)

    velocity = model(latents, actions, timesteps)

    assert velocity.shape == (batch, channels, 1, height, width)


def test_unified_uses_diffusers_timestep_scale() -> None:
    model = _make_model()

    assert model.time_proj.scale == 1000.0


def test_unified_action_tokens_include_temporal_position() -> None:
    model = _make_model()
    actions = torch.tensor([[[3, 7]]], dtype=torch.long)

    with torch.no_grad():
        model.temporal_pos[:, 0].fill_(0.0)
        model.temporal_pos[:, 5].fill_(1.0)
        token_at_zero = model._encode_actions(actions, start_latent=0, dtype=torch.float32)
        token_at_five = model._encode_actions(actions, start_latent=5, dtype=torch.float32)

    assert not torch.allclose(token_at_zero, token_at_five)


def test_unified_rejects_scalar_action_timesteps() -> None:
    model = _make_model()
    context_latents = 4
    latents = torch.randn(1, 8, context_latents + 1, 4, 4)
    actions = torch.randint(0, 16, (1, context_latents + 1), dtype=torch.long)

    with pytest.raises(ValueError, match="action_frame_count"):
        model(latents, actions, torch.tensor([0.5]))


def test_unified_rejects_missing_history_or_future_latent() -> None:
    model = _make_model()
    latents = torch.randn(1, 8, 1, 4, 4)
    actions = torch.randint(0, 16, (1, 1, 2), dtype=torch.long)

    with pytest.raises(ValueError, match="at least one history latent and one future latent"):
        model(latents, actions, torch.tensor([0.5]))


def test_unified_dit_gradient_checkpointing_matches_gradients() -> None:
    torch.manual_seed(19)
    model_ref = _make_model()
    model_ckpt = _make_model()
    model_ckpt.load_state_dict(model_ref.state_dict())
    model_ckpt.set_gradient_checkpointing(True)

    latents = torch.randn(2, 8, 5, 2, 2)
    actions = torch.randint(0, 16, (2, 5, 2), dtype=torch.long)
    timesteps = torch.rand(2)

    out_ref = model_ref(latents, actions, timesteps)
    out_ref.pow(2).mean().backward()

    out_ckpt = model_ckpt(latents, actions, timesteps)
    out_ckpt.pow(2).mean().backward()

    assert torch.allclose(out_ref, out_ckpt, atol=1e-5)
    for (name, p_ref), (_, p_ckpt) in zip(model_ref.named_parameters(), model_ckpt.named_parameters()):
        assert p_ckpt.grad is not None, f"Missing grad for {name}"
        assert torch.allclose(p_ref.grad, p_ckpt.grad, atol=1e-5), f"Grad mismatch for {name}"
