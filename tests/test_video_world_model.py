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

from src.models.video_world_model import (
    VideoLatentCausalARWorldModel,
    VideoLatentDeterministicWorldModel,
    VideoLatentDeterministicWorldModelCached,
    VideoLatentDeterministicWorldModelDecoderOnly,
)


def _make_model(**kwargs) -> VideoLatentDeterministicWorldModel:
    defaults = dict(
        latent_channels=8,
        num_actions=16,
        action_frame_count=2,
        d_model=32,
        num_layers=3,
        num_heads=4,
        max_latents=32,
    )
    defaults.update(kwargs)
    return VideoLatentDeterministicWorldModel(**defaults)


def _make_cached_model(**kwargs) -> VideoLatentDeterministicWorldModelCached:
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
    return VideoLatentDeterministicWorldModelCached(**defaults)


def _make_decoder_only_model(**kwargs) -> VideoLatentDeterministicWorldModelDecoderOnly:
    defaults = dict(
        latent_channels=8,
        num_actions=16,
        action_frame_count=2,
        d_model=32,
        num_layers=3,
        num_heads=4,
        max_latents=32,
    )
    defaults.update(kwargs)
    return VideoLatentDeterministicWorldModelDecoderOnly(**defaults)


def test_forward_output_shape() -> None:
    model = _make_model()
    batch, channels, context_latents, height, width = 2, 8, 4, 4, 4
    latents = torch.randn(batch, channels, context_latents + 1, height, width)
    actions = torch.randint(0, 16, (batch, context_latents + 1, 2), dtype=torch.long)

    pred = model(latents, actions)

    assert pred.shape == (batch, channels, 1, height, width)


def test_zero_initialized_residual_predicts_last_context_latent() -> None:
    model = _make_model()
    model.eval()
    latents = torch.randn(2, 8, 5, 3, 3)
    actions = torch.randint(0, 16, (2, 5, 2), dtype=torch.long)

    with torch.no_grad():
        pred = model(latents, actions)

    assert torch.allclose(pred, latents[:, :, -2:-1])


def test_temporal_rope_forward_output_shape() -> None:
    model = _make_model(position_encoding="temporal_rope")
    batch, channels, context_latents, height, width = 2, 8, 4, 4, 4
    latents = torch.randn(batch, channels, context_latents + 1, height, width)
    actions = torch.randint(0, 16, (batch, context_latents + 1, 2), dtype=torch.long)

    pred = model(latents, actions)

    assert pred.shape == (batch, channels, 1, height, width)


def test_temporal_rope_video_positions_do_not_use_learned_temporal_slots() -> None:
    model = _make_model(position_encoding="temporal_rope")
    with torch.no_grad():
        model.temporal_pos[:, 0].fill_(0.0)
        model.temporal_pos[:, 5].fill_(1.0)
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


def test_action_tokens_include_temporal_position() -> None:
    model = _make_model()
    actions = torch.tensor([[[3, 7]]], dtype=torch.long)

    with torch.no_grad():
        model.temporal_pos[:, 0].fill_(0.0)
        model.temporal_pos[:, 5].fill_(1.0)
        token_at_zero = model._encode_actions(actions, start_latent=0, dtype=torch.float32)
        token_at_five = model._encode_actions(actions, start_latent=5, dtype=torch.float32)

    assert not torch.allclose(token_at_zero, token_at_five)


def test_rejects_total_frames_exceeding_max_latents() -> None:
    model = _make_model(max_latents=4)
    latents = torch.randn(1, 8, 5, 2, 2)
    actions = torch.randint(0, 16, (1, 5, 2), dtype=torch.long)

    with pytest.raises(ValueError, match="exceeds max_latents"):
        model(latents, actions)


def test_cached_forward_output_shape() -> None:
    model = _make_cached_model()
    batch, channels, context_latents, height, width = 2, 8, 4, 4, 4
    latents = torch.randn(batch, channels, context_latents + 1, height, width)
    actions = torch.randint(0, 16, (batch, context_latents + 1, 2), dtype=torch.long)

    pred = model(latents, actions)

    assert pred.shape == (batch, channels, 1, height, width)


def test_cached_zero_initialized_residual_predicts_last_context_latent() -> None:
    model = _make_cached_model()
    model.eval()
    latents = torch.randn(2, 8, 5, 3, 3)
    actions = torch.randint(0, 16, (2, 5, 2), dtype=torch.long)

    with torch.no_grad():
        pred = model(latents, actions)

    assert torch.allclose(pred, latents[:, :, -2:-1])


def test_cached_encode_decode_matches_forward() -> None:
    model = _make_cached_model()
    model.eval()
    batch, channels, context_latents, height, width = 2, 8, 4, 4, 4
    latents = torch.randn(batch, channels, context_latents + 1, height, width)
    actions = torch.randint(0, 16, (batch, context_latents + 1, 2), dtype=torch.long)

    with torch.no_grad():
        pred_forward = model(latents, actions)
        encoded = model.encode_history(latents[:, :, :context_latents], actions[:, :context_latents])
        pred_split = model.decode_next(latents[:, :, context_latents - 1:context_latents], actions, encoded)

    assert torch.allclose(pred_forward, pred_split, atol=1e-5)


def test_cached_decode_cache_matches_encoded_history_tensor() -> None:
    model = _make_cached_model(position_encoding="temporal_rope")
    model.eval()
    batch, channels, context_latents, height, width = 1, 8, 4, 3, 3
    latents = torch.randn(batch, channels, context_latents + 1, height, width)
    actions = torch.randint(0, 16, (batch, context_latents + 1, 2), dtype=torch.long)

    with torch.no_grad():
        encoded = model.encode_history(latents[:, :, :context_latents], actions[:, :context_latents])
        cached = model.prepare_decode_cache(encoded, height=height, width=width)
        uncached_pred = model.decode_next(latents[:, :, context_latents - 1:context_latents], actions, encoded)
        cached_pred = model.decode_next(latents[:, :, context_latents - 1:context_latents], actions, cached)

    assert torch.allclose(uncached_pred, cached_pred, atol=1e-5)


def test_cached_temporal_rope_video_positions_do_not_use_learned_temporal_slots() -> None:
    model = _make_cached_model(position_encoding="temporal_rope")
    with torch.no_grad():
        model.temporal_pos[:, 0].fill_(0.0)
        model.temporal_pos[:, 5].fill_(1.0)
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


def test_cached_temporal_rope_decode_cache_requires_grid_shape() -> None:
    model = _make_cached_model(position_encoding="temporal_rope")
    encoded = torch.randn(1, 4, model.d_model)

    with pytest.raises(ValueError, match="height and width"):
        model.prepare_decode_cache(encoded)


def test_decoder_only_forward_output_shape() -> None:
    model = _make_decoder_only_model()
    batch, channels, context_latents, height, width = 2, 8, 4, 4, 4
    latents = torch.randn(batch, channels, context_latents + 1, height, width)
    actions = torch.randint(0, 16, (batch, context_latents + 1, 2), dtype=torch.long)

    pred = model(latents, actions)

    assert pred.shape == (batch, channels, 1, height, width)


def test_decoder_only_zero_initialized_residual_predicts_last_context_latent() -> None:
    model = _make_decoder_only_model()
    model.eval()
    latents = torch.randn(2, 8, 5, 3, 3)
    actions = torch.randint(0, 16, (2, 5, 2), dtype=torch.long)

    with torch.no_grad():
        pred = model(latents, actions)

    assert torch.allclose(pred, latents[:, :, -2:-1])


def test_decoder_only_cached_decode_matches_forward() -> None:
    model = _make_decoder_only_model(position_encoding="temporal_rope")
    model.eval()
    batch, channels, context_latents, height, width = 1, 8, 4, 3, 3
    latents = torch.randn(batch, channels, context_latents + 1, height, width)
    actions = torch.randint(0, 16, (batch, context_latents + 1, 2), dtype=torch.long)

    with torch.no_grad():
        pred_forward = model(latents, actions)
        cache = model.encode_history(latents[:, :, :context_latents], actions[:, :context_latents])
        pred_cached = model.decode_next(latents[:, :, context_latents - 1:context_latents], actions, cache)

    assert torch.allclose(pred_forward, pred_cached, atol=1e-5)


def test_decoder_only_forward_ignores_target_latent_content() -> None:
    model = _make_decoder_only_model()
    model.eval()
    latents = torch.randn(1, 8, 5, 3, 3)
    changed = latents.clone()
    changed[:, :, -1:] = torch.randn_like(changed[:, :, -1:]) * 10.0
    actions = torch.randint(0, 16, (1, 5, 2), dtype=torch.long)

    with torch.no_grad():
        pred = model(latents, actions)
        pred_changed = model(changed, actions)

    assert torch.allclose(pred, pred_changed, atol=1e-5)


def test_decoder_only_temporal_rope_video_positions_do_not_use_learned_temporal_slots() -> None:
    model = _make_decoder_only_model(position_encoding="temporal_rope")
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


def test_decoder_only_temporal_rope_actions_do_not_use_learned_temporal_slots() -> None:
    model = _make_decoder_only_model(position_encoding="temporal_rope", max_latents=8)
    assert model.temporal_pos is None
    actions = torch.tensor([[[3, 7]]], dtype=torch.long)
    with torch.no_grad():
        tok_0 = model._encode_actions(actions, start_latent=0, dtype=torch.float32)
        tok_5 = model._encode_actions(actions, start_latent=5, dtype=torch.float32)
        tok_50 = model._encode_actions(actions, start_latent=50, dtype=torch.float32)

    assert torch.allclose(tok_0, tok_5)
    assert torch.allclose(tok_0, tok_50)


def test_decoder_only_temporal_rope_all_parameters_receive_gradients() -> None:
    model = _make_decoder_only_model(position_encoding="temporal_rope", max_latents=8)
    latents = torch.randn(2, 8, 5, 2, 2)
    actions = torch.randint(0, 16, (2, 5, 2), dtype=torch.long)

    loss = model(latents, actions).pow(2).mean()
    loss.backward()

    unused = [name for name, param in model.named_parameters() if param.requires_grad and param.grad is None]
    assert unused == []


def test_decoder_only_rolling_cache_matches_full_forward_over_multistep_rollout() -> None:
    torch.manual_seed(0)
    model = _make_decoder_only_model(position_encoding="temporal_rope", max_latents=16)
    with torch.no_grad():
        torch.nn.init.normal_(model.output_proj.weight, std=0.05)
        torch.nn.init.normal_(model.output_proj.bias, std=0.01)
    model.eval()

    batch, channels, seed_len, rollout_steps, height, width = 1, 8, 4, 5, 3, 3
    seed_latents = torch.randn(batch, channels, seed_len, height, width)
    all_actions = torch.randint(0, 16, (batch, seed_len + rollout_steps, 2), dtype=torch.long)

    with torch.no_grad():
        ref_hist = seed_latents
        ref_preds = []
        for step in range(rollout_steps):
            t_cur = seed_len + step
            model_in = torch.cat((ref_hist, ref_hist[:, :, -1:]), dim=2)
            pred = model(model_in, all_actions[:, : t_cur + 1])
            ref_preds.append(pred)
            ref_hist = torch.cat((ref_hist, pred), dim=2)

        cache = model.init_rolling_cache(
            seed_latents,
            all_actions[:, :seed_len],
            max_cache_latents=seed_len + rollout_steps,
        )
        cached_preds = []
        for step in range(rollout_steps):
            next_act = all_actions[:, seed_len + step : seed_len + step + 1]
            pred, cache = model.step_rolling_cache(next_act, cache)
            cached_preds.append(pred)

    ref_tensor = torch.cat(ref_preds, dim=2)
    cached_tensor = torch.cat(cached_preds, dim=2)
    assert torch.allclose(ref_tensor, cached_tensor, atol=1e-5)


def test_decoder_only_rolling_cache_evicts_and_runs_past_max_latents() -> None:
    torch.manual_seed(1)
    model = _make_decoder_only_model(position_encoding="temporal_rope", max_latents=8)
    with torch.no_grad():
        torch.nn.init.normal_(model.output_proj.weight, std=0.02)
    model.eval()

    batch, channels, seed_len, height, width = 1, 8, 4, 3, 3
    seed_latents = torch.randn(batch, channels, seed_len, height, width)
    seed_actions = torch.randint(0, 16, (batch, seed_len, 2), dtype=torch.long)

    with torch.no_grad():
        cache = model.init_rolling_cache(seed_latents, seed_actions, max_cache_latents=4)
        for step in range(12):
            next_act = torch.randint(0, 16, (batch, 1, 2), dtype=torch.long)
            pred, cache = model.step_rolling_cache(next_act, cache)
            assert pred.shape == (batch, channels, 1, height, width)
            assert torch.isfinite(pred).all()
            assert cache.cached_latents == 4
            assert cache.kv[0].shape[2] == 4 * height * width
            assert cache.next_position == seed_len + step + 1


def test_decoder_only_rolling_cache_rejects_learned_position_encoding() -> None:
    model = _make_decoder_only_model(position_encoding="learned", max_latents=8)
    seed_latents = torch.randn(1, 8, 4, 2, 2)
    seed_actions = torch.randint(0, 16, (1, 4, 2), dtype=torch.long)

    with pytest.raises(ValueError, match="temporal_rope"):
        model.init_rolling_cache(seed_latents, seed_actions)


def test_decoder_only_forward_cached_rollout_matches_step_rolling_cache_and_grads() -> None:
    torch.manual_seed(7)
    model = _make_decoder_only_model(position_encoding="temporal_rope", max_latents=8)
    with torch.no_grad():
        torch.nn.init.normal_(model.output_proj.weight, std=0.05)
        torch.nn.init.normal_(model.output_proj.bias, std=0.01)

    batch, channels, ctx, rollout, height, width = 2, 8, 4, 4, 2, 2
    seed_latents = torch.randn(batch, channels, ctx, height, width)
    all_actions = torch.randint(0, 16, (batch, ctx + rollout, 2), dtype=torch.long)

    model.eval()
    with torch.no_grad():
        pred_fast = model(seed_latents, all_actions, rollout_latents=rollout)
        cache = model.init_rolling_cache(seed_latents, all_actions[:, :ctx], max_cache_latents=ctx)
        step_preds = []
        for off in range(rollout):
            p, cache = model.step_rolling_cache(all_actions[:, ctx + off : ctx + off + 1], cache)
            step_preds.append(p)
        pred_ref = torch.cat(step_preds, dim=2)

    assert pred_fast.shape == (batch, channels, rollout, height, width)
    assert torch.allclose(pred_fast, pred_ref, atol=1e-5)

    # Differentiability & 100% parameter gradient coverage (required for DDP)
    model.train()
    pred_train = model(seed_latents, all_actions, rollout_latents=rollout)
    pred_train.pow(2).mean().backward()
    unused = [name for name, param in model.named_parameters() if param.requires_grad and param.grad is None]
    assert unused == []


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for FlexAttention check")
def test_decoder_only_flex_attention_matches_dense_sdpa_on_cuda() -> None:
    import src.models.video_world_model as vwm

    torch.manual_seed(3)
    device = torch.device("cuda")
    model = VideoLatentDeterministicWorldModelDecoderOnly(
        latent_channels=8,
        num_actions=16,
        action_frame_count=1,
        d_model=64,
        num_layers=2,
        num_heads=4,
        max_latents=16,
        position_encoding="temporal_rope",
    ).to(device).eval()
    with torch.no_grad():
        torch.nn.init.normal_(model.output_proj.weight, std=0.05)

    latents = torch.randn(1, 8, 6, 7, 7, device=device)  # 6*49 = 294 tokens >= 128
    actions = torch.randint(0, 16, (1, 6, 1), device=device, dtype=torch.long)

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        out_flex = model(latents, actions)
        orig = vwm._HAS_FLEX_ATTENTION
        vwm._HAS_FLEX_ATTENTION = False
        try:
            out_sdpa = model(latents, actions)
        finally:
            vwm._HAS_FLEX_ATTENTION = orig

    assert torch.allclose(out_flex.float(), out_sdpa.float(), atol=2e-2)


@pytest.mark.parametrize("factory", [_make_model, _make_cached_model, _make_decoder_only_model])
def test_deterministic_world_models_gradient_checkpointing_matches_gradients(factory) -> None:
    torch.manual_seed(11)
    model_ref = factory(position_encoding="temporal_rope", max_latents=8)
    model_ckpt = factory(position_encoding="temporal_rope", max_latents=8)
    model_ckpt.load_state_dict(model_ref.state_dict())
    model_ckpt.set_gradient_checkpointing(True)

    latents = torch.randn(2, 8, 5, 2, 2)
    actions = torch.randint(0, 16, (2, 5, 2), dtype=torch.long)

    out_ref = model_ref(latents, actions)
    out_ref.pow(2).mean().backward()

    out_ckpt = model_ckpt(latents, actions)
    out_ckpt.pow(2).mean().backward()

    assert torch.allclose(out_ref, out_ckpt, atol=1e-5)
    for (name, p_ref), (_, p_ckpt) in zip(model_ref.named_parameters(), model_ckpt.named_parameters()):
        assert p_ckpt.grad is not None, f"Missing grad for {name}"
        assert torch.allclose(p_ref.grad, p_ckpt.grad, atol=1e-5), f"Grad mismatch for {name}"


def test_decoder_only_cached_rollout_with_gradient_checkpointing() -> None:
    torch.manual_seed(13)
    model_ref = _make_decoder_only_model(position_encoding="temporal_rope", max_latents=8)
    model_ckpt = _make_decoder_only_model(position_encoding="temporal_rope", max_latents=8)
    with torch.no_grad():
        torch.nn.init.normal_(model_ref.output_proj.weight, std=0.05)
    model_ckpt.load_state_dict(model_ref.state_dict())
    model_ckpt.set_gradient_checkpointing(True)

    seed = torch.randn(2, 8, 4, 2, 2)
    actions = torch.randint(0, 16, (2, 7, 2), dtype=torch.long)

    out_ref = model_ref(seed, actions, rollout_latents=3)
    out_ref.pow(2).mean().backward()

    out_ckpt = model_ckpt(seed, actions, rollout_latents=3)
    out_ckpt.pow(2).mean().backward()

    assert torch.allclose(out_ref, out_ckpt, atol=1e-5)
    for (name, p_ref), (_, p_ckpt) in zip(model_ref.named_parameters(), model_ckpt.named_parameters()):
        assert p_ckpt.grad is not None, f"Missing grad for {name}"
        assert torch.allclose(p_ref.grad, p_ckpt.grad, atol=1e-5), f"Grad mismatch for {name}"


def _make_causal_ar_model(**kwargs) -> VideoLatentCausalARWorldModel:
    defaults = dict(
        latent_channels=8,
        num_actions=16,
        action_frame_count=2,
        d_model=32,
        num_layers=3,
        num_heads=4,
        max_latents=32,
        position_encoding="temporal_rope",
    )
    defaults.update(kwargs)
    return VideoLatentCausalARWorldModel(**defaults)


def test_causal_ar_forward_and_zero_init_residual() -> None:
    model = _make_causal_ar_model()
    model.eval()
    latents = torch.randn(2, 8, 5, 3, 3)
    actions = torch.randint(0, 16, (2, 5, 2), dtype=torch.long)

    with torch.no_grad():
        pred = model(latents, actions)
        roll, tf = model(latents[:, :, :4], actions, rollout_latents=1, return_teacher_forced=True)

    assert pred.shape == (2, 8, 1, 3, 3)
    assert torch.allclose(pred, latents[:, :, -2:-1])
    assert torch.allclose(roll, latents[:, :, 3:4])
    assert tf.shape == (2, 8, 3, 3, 3)
    assert torch.allclose(tf, latents[:, :, :3])


def test_causal_ar_rolling_cache_matches_full_forward_and_forward_rollout() -> None:
    torch.manual_seed(21)
    model = _make_causal_ar_model(position_encoding="temporal_rope", max_latents=16)
    with torch.no_grad():
        torch.nn.init.normal_(model.output_proj.weight, std=0.05)
        torch.nn.init.normal_(model.output_proj.bias, std=0.01)
    model.eval()

    batch, channels, seed_len, rollout_steps, height, width = 1, 8, 4, 5, 3, 3
    seed_latents = torch.randn(batch, channels, seed_len, height, width)
    all_actions = torch.randint(0, 16, (batch, seed_len + rollout_steps, 2), dtype=torch.long)

    with torch.no_grad():
        ref_hist = seed_latents
        ref_preds = []
        for step in range(rollout_steps):
            t_cur = seed_len + step
            model_in = torch.cat((ref_hist, ref_hist[:, :, -1:]), dim=2)
            pred = model(model_in, all_actions[:, : t_cur + 1])
            ref_preds.append(pred)
            ref_hist = torch.cat((ref_hist, pred), dim=2)
        ref_tensor = torch.cat(ref_preds, dim=2)

        cache = model.init_rolling_cache(
            seed_latents,
            all_actions[:, :seed_len],
            max_cache_latents=seed_len + rollout_steps,
        )
        cached_preds = []
        for step in range(rollout_steps):
            next_act = all_actions[:, seed_len + step : seed_len + step + 1]
            pred, cache = model.step_rolling_cache(next_act, cache)
            cached_preds.append(pred)
        cached_tensor = torch.cat(cached_preds, dim=2)

        bounded_cache = model.init_rolling_cache(
            seed_latents,
            all_actions[:, :seed_len],
            max_cache_latents=seed_len,
        )
        bounded_preds = []
        for step in range(rollout_steps):
            next_act = all_actions[:, seed_len + step : seed_len + step + 1]
            pred, bounded_cache = model.step_rolling_cache(next_act, bounded_cache)
            bounded_preds.append(pred)
        bounded_tensor = torch.cat(bounded_preds, dim=2)

        roll_fast, tf_preds = model(
            seed_latents,
            all_actions,
            rollout_latents=rollout_steps,
            return_teacher_forced=True,
        )

    assert torch.allclose(ref_tensor, cached_tensor, atol=1e-5)
    assert torch.allclose(bounded_tensor, roll_fast, atol=1e-5)
    assert tf_preds.shape == (batch, channels, seed_len - 1, height, width)


def test_causal_ar_rolling_cache_evicts_and_runs_past_max_latents() -> None:
    torch.manual_seed(22)
    model = _make_causal_ar_model(position_encoding="temporal_rope", max_latents=8)
    with torch.no_grad():
        torch.nn.init.normal_(model.output_proj.weight, std=0.02)
    model.eval()

    batch, channels, seed_len, height, width = 1, 8, 4, 3, 3
    seed_latents = torch.randn(batch, channels, seed_len, height, width)
    seed_actions = torch.randint(0, 16, (batch, seed_len, 2), dtype=torch.long)

    with torch.no_grad():
        cache = model.init_rolling_cache(seed_latents, seed_actions, max_cache_latents=4)
        for step in range(12):
            next_act = torch.randint(0, 16, (batch, 1, 2), dtype=torch.long)
            pred, cache = model.step_rolling_cache(next_act, cache)
            assert pred.shape == (batch, channels, 1, height, width)
            assert torch.isfinite(pred).all()
            assert cache.cached_latents == 3
            assert cache.kv[0].shape[2] == 3 * height * width
            assert cache.next_position == seed_len + step


def test_causal_ar_all_parameters_receive_gradients_and_checkpointing_matches() -> None:
    torch.manual_seed(23)
    model_ref = _make_causal_ar_model(position_encoding="temporal_rope", max_latents=8)
    model_ckpt = _make_causal_ar_model(position_encoding="temporal_rope", max_latents=8)
    with torch.no_grad():
        torch.nn.init.normal_(model_ref.output_proj.weight, std=0.05)
    model_ckpt.load_state_dict(model_ref.state_dict())
    model_ckpt.set_gradient_checkpointing(True)
    assert model_ref.temporal_pos is None

    seed = torch.randn(2, 8, 4, 2, 2)
    actions = torch.randint(0, 16, (2, 7, 2), dtype=torch.long)

    roll_ref, tf_ref = model_ref(seed, actions, rollout_latents=3, return_teacher_forced=True)
    (roll_ref.pow(2).mean() + tf_ref.pow(2).mean()).backward()

    roll_ckpt, tf_ckpt = model_ckpt(seed, actions, rollout_latents=3, return_teacher_forced=True)
    (roll_ckpt.pow(2).mean() + tf_ckpt.pow(2).mean()).backward()

    assert torch.allclose(roll_ref, roll_ckpt, atol=1e-5)
    assert torch.allclose(tf_ref, tf_ckpt, atol=1e-5)
    unused = [name for name, p in model_ref.named_parameters() if p.requires_grad and p.grad is None]
    assert unused == []
    for (name, p_ref), (_, p_ckpt) in zip(model_ref.named_parameters(), model_ckpt.named_parameters()):
        assert p_ckpt.grad is not None, f"Missing grad for {name}"
        assert torch.allclose(p_ref.grad, p_ckpt.grad, atol=1e-5), f"Grad mismatch for {name}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for FlexAttention check")
def test_causal_ar_flex_attention_matches_dense_sdpa_on_cuda() -> None:
    import src.models.video_world_model as vwm

    torch.manual_seed(24)
    device = torch.device("cuda")
    model = VideoLatentCausalARWorldModel(
        latent_channels=8,
        num_actions=16,
        action_frame_count=1,
        d_model=64,
        num_layers=2,
        num_heads=4,
        max_latents=16,
        position_encoding="temporal_rope",
    ).to(device).eval()
    with torch.no_grad():
        torch.nn.init.normal_(model.output_proj.weight, std=0.05)

    seed = torch.randn(1, 8, 6, 7, 7, device=device)
    actions = torch.randint(0, 16, (1, 9, 1), device=device, dtype=torch.long)

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        roll_flex, tf_flex = model(seed, actions, rollout_latents=3, return_teacher_forced=True)
        orig = vwm._HAS_FLEX_ATTENTION
        vwm._HAS_FLEX_ATTENTION = False
        try:
            roll_sdpa, tf_sdpa = model(seed, actions, rollout_latents=3, return_teacher_forced=True)
        finally:
            vwm._HAS_FLEX_ATTENTION = orig

    assert torch.allclose(roll_flex.float(), roll_sdpa.float(), atol=2e-2)
    assert torch.allclose(tf_flex.float(), tf_sdpa.float(), atol=2e-2)

