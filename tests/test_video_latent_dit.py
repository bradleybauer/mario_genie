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

from src.models.video_dit import CachedHistoryCrossAttention, VideoLatentDiTDiffusers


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


def test_decode_cache_matches_encoded_history_tensor() -> None:
    model = _make_model()
    model.eval()
    B, C, ctx, fut, H, W = 1, 8, 4, 1, 3, 3
    history = torch.randn(B, C, ctx, H, W)
    history_actions = torch.randint(0, 16, (B, ctx, 2), dtype=torch.long)
    future = torch.randn(B, C, fut, H, W)
    actions = torch.randint(0, 16, (B, ctx + fut, 2), dtype=torch.long)
    t = torch.tensor([0.5])

    with torch.no_grad():
        encoded = model.encode_history(history, history_actions)
        cached = model.prepare_decode_cache(encoded)
        uncached_velocity = model.decode_future(future, actions, t, encoded)
        cached_velocity = model.decode_future(future, actions, t, cached)

    assert torch.allclose(uncached_velocity, cached_velocity, atol=1e-5)


def test_temporal_rope_forward_output_shape() -> None:
    model = _make_model(position_encoding="temporal_rope")
    B, C, ctx, fut, H, W = 2, 8, 4, 1, 4, 4
    noisy_latents = torch.randn(B, C, ctx + fut, H, W)
    actions = torch.randint(0, 16, (B, ctx + fut, 2), dtype=torch.long)
    timesteps = torch.rand(B)

    velocity = model(noisy_latents, actions, timesteps)

    assert velocity.shape == (B, C, fut, H, W)


def test_temporal_rope_decode_cache_matches_encoded_history_tensor() -> None:
    model = _make_model(position_encoding="temporal_rope")
    model.eval()
    B, C, ctx, fut, H, W = 1, 8, 4, 1, 3, 3
    history = torch.randn(B, C, ctx, H, W)
    history_actions = torch.randint(0, 16, (B, ctx, 2), dtype=torch.long)
    future = torch.randn(B, C, fut, H, W)
    actions = torch.randint(0, 16, (B, ctx + fut, 2), dtype=torch.long)
    t = torch.tensor([0.5])

    with torch.no_grad():
        encoded = model.encode_history(history, history_actions)
        cached = model.prepare_decode_cache(encoded, height=H, width=W)
        uncached_velocity = model.decode_future(future, actions, t, encoded)
        cached_velocity = model.decode_future(future, actions, t, cached)

    assert torch.allclose(uncached_velocity, cached_velocity, atol=1e-5)


def test_spatial_rope_forward_output_shape() -> None:
    model = _make_model(position_encoding="temporal_rope", spatial_position_encoding="rope")
    B, C, ctx, fut, H, W = 2, 8, 4, 1, 4, 4
    noisy_latents = torch.randn(B, C, ctx + fut, H, W)
    actions = torch.randint(0, 16, (B, ctx + fut, 2), dtype=torch.long)
    timesteps = torch.rand(B)

    velocity = model(noisy_latents, actions, timesteps)

    assert velocity.shape == (B, C, fut, H, W)


def test_spatial_rope_decode_cache_matches_encoded_history_tensor() -> None:
    model = _make_model(position_encoding="temporal_rope", spatial_position_encoding="rope")
    model.eval()
    B, C, ctx, fut, H, W = 1, 8, 4, 1, 3, 3
    history = torch.randn(B, C, ctx, H, W)
    history_actions = torch.randint(0, 16, (B, ctx, 2), dtype=torch.long)
    future = torch.randn(B, C, fut, H, W)
    actions = torch.randint(0, 16, (B, ctx + fut, 2), dtype=torch.long)
    t = torch.tensor([0.5])

    with torch.no_grad():
        encoded = model.encode_history(history, history_actions)
        cached = model.prepare_decode_cache(encoded, height=H, width=W)
        uncached_velocity = model.decode_future(future, actions, t, encoded)
        cached_velocity = model.decode_future(future, actions, t, cached)

    assert torch.allclose(uncached_velocity, cached_velocity, atol=1e-5)


def test_spatial_rope_positional_encoding_does_not_inject_spatial_values() -> None:
    model = _make_model(position_encoding="temporal_rope", spatial_position_encoding="rope")
    encoder_attn = model.encoder_blocks[0].self_attn
    decoder_attn = model.decoder_blocks[0].history_cross_attn

    pos = model._positional_encoding(
        2,
        2,
        start_latent=5,
        num_latents=1,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )

    assert model.spatial_coord_proj is None
    assert isinstance(encoder_attn, CachedHistoryCrossAttention)
    assert encoder_attn.q_spatial_abs is not None
    assert encoder_attn.k_spatial_abs is not None
    assert decoder_attn.q_spatial_abs is not None
    assert decoder_attn.k_spatial_abs is not None
    assert torch.count_nonzero(pos) == 0


def test_spatial_rope_decode_cache_requires_grid_shape() -> None:
    model = _make_model(position_encoding="learned", spatial_position_encoding="rope")
    encoded = torch.randn(1, 4, model.d_model)

    with pytest.raises(ValueError, match="height and width"):
        model.prepare_decode_cache(encoded)


def test_temporal_rope_video_positions_do_not_use_learned_temporal_slots() -> None:
    model = _make_model(position_encoding="temporal_rope")
    assert model.temporal_pos is None
    with torch.no_grad():
        pos_at_zero = model._positional_encoding(
            2,
            2,
            start_latent=0,
            num_latents=1,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        pos_at_five = model._positional_encoding(
            2,
            2,
            start_latent=5,
            num_latents=1,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )

    assert torch.allclose(pos_at_zero, pos_at_five)


def test_temporal_rope_decode_cache_requires_grid_shape() -> None:
    model = _make_model(position_encoding="temporal_rope")
    encoded = torch.randn(1, 4, model.d_model)

    with pytest.raises(ValueError, match="height and width"):
        model.prepare_decode_cache(encoded)


def test_action_tokens_include_temporal_position() -> None:
    model = _make_model()
    actions = torch.tensor([[[3, 7]]], dtype=torch.long)

    with torch.no_grad():
        assert model.temporal_pos is not None
        model.temporal_pos[:, 0].fill_(0.0)
        model.temporal_pos[:, 5].fill_(1.0)
        token_at_zero = model._encode_actions(actions, start_latent=0, dtype=torch.float32)
        token_at_five = model._encode_actions(actions, start_latent=5, dtype=torch.float32)

    assert not torch.allclose(token_at_zero, token_at_five)


def test_temporal_rope_action_tokens_do_not_use_learned_temporal_slots() -> None:
    model = _make_model(position_encoding="temporal_rope")
    assert model.temporal_pos is None
    actions = torch.tensor([[[3, 7]]], dtype=torch.long)

    with torch.no_grad():
        token_at_zero = model._encode_actions(actions, start_latent=0, dtype=torch.float32)
        token_at_five = model._encode_actions(actions, start_latent=5, dtype=torch.float32)

    assert torch.allclose(token_at_zero, token_at_five)


def test_full_rope_split_dit_all_parameters_receive_gradients() -> None:
    model = _make_model(
        position_encoding="temporal_rope",
        spatial_position_encoding="rope",
        action_position_encoding="temporal_rope",
    )
    assert model.temporal_pos is None
    latents = torch.randn(2, 8, 5, 2, 2)
    actions = torch.randint(0, 16, (2, 5, 2), dtype=torch.long)
    timesteps = torch.rand(2)

    model(latents, actions, timesteps).pow(2).mean().backward()
    unused = [name for name, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert unused == []


def test_temporal_rope_action_cross_attention_uses_rope_attention() -> None:
    model = _make_model(position_encoding="temporal_rope")

    assert isinstance(model.encoder_blocks[0].action_cross_attn, CachedHistoryCrossAttention)
    assert isinstance(model.decoder_blocks[0].action_cross_attn, CachedHistoryCrossAttention)


def test_action_position_encoding_can_use_learned_with_temporal_rope_video() -> None:
    model = _make_model(position_encoding="temporal_rope", action_position_encoding="learned")
    actions = torch.tensor([[[3, 7]]], dtype=torch.long)

    with torch.no_grad():
        model.temporal_pos[:, 0].fill_(0.0)
        model.temporal_pos[:, 5].fill_(1.0)
        token_at_zero = model._encode_actions(actions, start_latent=0, dtype=torch.float32)
        token_at_five = model._encode_actions(actions, start_latent=5, dtype=torch.float32)

    assert model.action_position_encoding == "learned"
    assert not isinstance(model.encoder_blocks[0].action_cross_attn, CachedHistoryCrossAttention)
    assert not isinstance(model.decoder_blocks[0].action_cross_attn, CachedHistoryCrossAttention)
    assert not torch.allclose(token_at_zero, token_at_five)


def test_action_position_encoding_can_use_rope_with_learned_video() -> None:
    model = _make_model(position_encoding="learned", action_position_encoding="temporal_rope")
    B, C, ctx, fut, H, W = 2, 8, 4, 1, 4, 4
    noisy_latents = torch.randn(B, C, ctx + fut, H, W)
    actions = torch.randint(0, 16, (B, ctx + fut, 2), dtype=torch.long)
    timesteps = torch.rand(B)

    velocity = model(noisy_latents, actions, timesteps)

    assert model.position_encoding == "learned"
    assert model.action_position_encoding == "temporal_rope"
    assert isinstance(model.encoder_blocks[0].action_cross_attn, CachedHistoryCrossAttention)
    assert isinstance(model.decoder_blocks[0].action_cross_attn, CachedHistoryCrossAttention)
    assert velocity.shape == (B, C, fut, H, W)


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


def test_split_dit_gradient_checkpointing_matches_gradients() -> None:
    torch.manual_seed(17)
    model_ref = _make_model(
        position_encoding="temporal_rope",
        spatial_position_encoding="rope",
        action_position_encoding="temporal_rope",
    )
    model_ckpt = _make_model(
        position_encoding="temporal_rope",
        spatial_position_encoding="rope",
        action_position_encoding="temporal_rope",
    )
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
        if p_ref.grad is None:
            assert p_ckpt.grad is None
        else:
            assert p_ckpt.grad is not None, f"Missing grad for {name}"
            assert torch.allclose(p_ref.grad, p_ckpt.grad, atol=1e-5), f"Grad mismatch for {name}"
