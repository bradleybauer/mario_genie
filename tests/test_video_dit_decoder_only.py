from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

pytest.importorskip("diffusers")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train.video_dit_decoder_only import (
    LogitNormalTimestepSampler,
    compute_masked_flow_loss,
    sample_diffusion_forcing_batch,
)
from src.models.video_dit_decoder_only import VideoLatentDiTDecoderOnly


def _make_model(**kwargs) -> VideoLatentDiTDecoderOnly:
    defaults = dict(
        latent_channels=8,
        num_actions=16,
        action_frame_count=2,
        action_dim=16,
        d_model=32,
        num_layers=3,
        num_heads=4,
        max_latents=16,
        position_encoding="temporal_rope",
        spatial_position_encoding="rope",
    )
    defaults.update(kwargs)
    return VideoLatentDiTDecoderOnly(**defaults)


def test_forward_output_shape_and_per_frame_timesteps() -> None:
    model = _make_model()
    B, C, T, H, W = 2, 8, 6, 3, 3
    latents = torch.randn(B, C, T, H, W)
    actions = torch.randint(0, 16, (B, T, 2), dtype=torch.long)
    timesteps = torch.rand(B, T)

    out = model(latents, actions, timesteps)
    assert out.shape == (B, C, T, H, W)


def test_causality_future_frame_cannot_affect_past_frame() -> None:
    torch.manual_seed(0)
    model = _make_model()
    with torch.no_grad():
        torch.nn.init.normal_(model.output_proj.weight, std=0.05)
        for block in model.blocks:
            torch.nn.init.normal_(block.adaLN_modulation[1].weight, std=0.02)
    model.eval()

    latents = torch.randn(1, 8, 5, 3, 3)
    actions = torch.randint(0, 16, (1, 5, 2), dtype=torch.long)
    timesteps = torch.tensor([[0.0, 0.2, 0.5, 0.8, 0.9]])

    changed_latents = latents.clone()
    changed_latents[:, :, 3:] = torch.randn_like(changed_latents[:, :, 3:]) * 10.0
    changed_actions = actions.clone()
    changed_actions[:, 3:] = (changed_actions[:, 3:] + 1) % 16

    with torch.no_grad():
        out_a = model(latents, actions, timesteps)
        out_b = model(changed_latents, changed_actions, timesteps)

    assert torch.allclose(out_a[:, :, :3], out_b[:, :, :3], atol=1e-5)
    assert not torch.allclose(out_a[:, :, 3:], out_b[:, :, 3:])


def test_cached_velocity_matches_full_forward_exact() -> None:
    torch.manual_seed(1)
    model = _make_model()
    with torch.no_grad():
        torch.nn.init.normal_(model.output_proj.weight, std=0.05)
        for block in model.blocks:
            torch.nn.init.normal_(block.adaLN_modulation[1].weight, std=0.02)
    model.eval()

    B, C, ctx, chunk, H, W = 1, 8, 4, 2, 3, 3
    history = torch.randn(B, C, ctx, H, W)
    noisy_future = torch.randn(B, C, chunk, H, W)
    actions = torch.randint(0, 16, (B, ctx + chunk, 2), dtype=torch.long)
    t_future = torch.tensor([[0.4, 0.7]])
    t_full = torch.cat((torch.zeros(B, ctx), t_future), dim=1)

    with torch.no_grad():
        full_out = model(torch.cat((history, noisy_future), dim=2), actions, t_full)[:, :, ctx:]
        cache = model.init_rolling_cache(history, actions[:, :ctx], max_cache_latents=ctx)
        cached_out = model.predict_velocity_cached(
            noisy_future,
            actions[:, ctx:],
            t_future,
            cache.kv,
            position=cache.next_position,
        )

    assert torch.allclose(full_out, cached_out, atol=1e-5)


def test_rolling_cache_evicts_and_runs_past_max_latents() -> None:
    torch.manual_seed(2)
    model = _make_model(max_latents=8)
    with torch.no_grad():
        torch.nn.init.normal_(model.output_proj.weight, std=0.02)
    model.eval()

    seed = torch.randn(1, 8, 4, 3, 3)
    seed_actions = torch.randint(0, 16, (1, 4, 2), dtype=torch.long)

    with torch.no_grad():
        cache = model.init_rolling_cache(seed, seed_actions, max_cache_latents=4)
        for step in range(10):  # Runs to position 14 > max_latents=8
            next_act = torch.randint(0, 16, (1, 1, 2), dtype=torch.long)
            pred, cache = model.step_rolling_cache(next_act, cache, ode_steps=2, ode_sampler="heun")
            assert pred.shape == (1, 8, 1, 3, 3)
            assert torch.isfinite(pred).all()
            assert cache.cached_latents == 4
            assert cache.kv[0].shape[2] == 4 * 9
            assert cache.next_position == 4 + step + 1


def test_rope_mode_has_no_unused_parameters_and_full_gradient_coverage() -> None:
    model = _make_model(position_encoding="temporal_rope", spatial_position_encoding="rope")
    assert model.temporal_pos is None
    assert model.spatial_coord_proj is None

    latents = torch.randn(2, 8, 5, 2, 2)
    actions = torch.randint(0, 16, (2, 5, 2), dtype=torch.long)
    timesteps = torch.rand(2, 5)

    loss = model(latents, actions, timesteps).pow(2).mean()
    loss.backward()
    unused = [name for name, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert unused == []


def test_gradient_checkpointing_matches_gradients() -> None:
    torch.manual_seed(5)
    m_ref = _make_model()
    m_ckpt = _make_model()
    with torch.no_grad():
        torch.nn.init.normal_(m_ref.output_proj.weight, std=0.05)
        for block in m_ref.blocks:
            torch.nn.init.normal_(block.adaLN_modulation[1].weight, std=0.02)
    m_ckpt.load_state_dict(m_ref.state_dict())
    m_ckpt.set_gradient_checkpointing(True)

    latents = torch.randn(2, 8, 5, 2, 2)
    actions = torch.randint(0, 16, (2, 5, 2), dtype=torch.long)
    timesteps = torch.rand(2, 5)

    out_ref = m_ref(latents, actions, timesteps)
    out_ref.pow(2).mean().backward()

    out_ckpt = m_ckpt(latents, actions, timesteps)
    out_ckpt.pow(2).mean().backward()

    assert torch.allclose(out_ref, out_ckpt, atol=1e-5)
    for (name, p_ref), (_, p_ckpt) in zip(m_ref.named_parameters(), m_ckpt.named_parameters()):
        assert p_ckpt.grad is not None, f"Missing grad for {name}"
        assert torch.allclose(p_ref.grad, p_ckpt.grad, atol=1e-5), f"Grad mismatch for {name}"


def test_diffusion_forcing_sampler_and_masked_loss() -> None:
    torch.manual_seed(9)
    x0 = torch.randn(4, 8, 12, 2, 2)
    sampler = LogitNormalTimestepSampler()
    x_t, v_target, timesteps, eps, loss_mask = sample_diffusion_forcing_batch(
        x0,
        sampler,
        clean_history_prob=0.5,
        clean_history_tail=2,
        df_clean_frame_prob=0.25,
        df_max_clean_prefix=4,
    )
    assert x_t.shape == x0.shape
    assert v_target.shape == x0.shape
    assert timesteps.shape == (4, 12)
    assert loss_mask.shape == (4, 12)
    # Every sample must have at least one clean frame (t=0) and at least one noisy supervised frame
    assert (timesteps[:, 0] == 0.0).all()
    assert (loss_mask.sum(dim=1) >= 1).all()
    loss = compute_masked_flow_loss(torch.zeros_like(v_target), v_target, loss_mask, loss_type="mse", huber_delta=0.03)
    assert torch.isfinite(loss) and loss.item() > 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for FlexAttention check")
def test_flex_attention_matches_dense_sdpa_on_cuda() -> None:
    import src.models.video_dit_decoder_only as vd

    torch.manual_seed(11)
    device = torch.device("cuda")
    model = VideoLatentDiTDecoderOnly(
        latent_channels=8,
        num_actions=16,
        action_frame_count=1,
        action_dim=16,
        d_model=64,
        num_layers=2,
        num_heads=4,
        max_latents=16,
        position_encoding="temporal_rope",
        spatial_position_encoding="rope",
    ).to(device).eval()
    with torch.no_grad():
        torch.nn.init.normal_(model.output_proj.weight, std=0.05)
        for block in model.blocks:
            torch.nn.init.normal_(block.adaLN_modulation[1].weight, std=0.02)

    latents = torch.randn(1, 8, 6, 7, 7, device=device)
    actions = torch.randint(0, 16, (1, 6, 1), device=device, dtype=torch.long)
    timesteps = torch.rand(1, 6, device=device)

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        out_flex = model(latents, actions, timesteps)
        orig = vd._HAS_FLEX_ATTENTION
        vd._HAS_FLEX_ATTENTION = False
        try:
            out_sdpa = model(latents, actions, timesteps)
        finally:
            vd._HAS_FLEX_ATTENTION = orig

    assert torch.allclose(out_flex.float(), out_sdpa.float(), atol=2e-2)


def test_ram_tokens_causality_cached_equivalence_eviction_and_grads() -> None:
    torch.manual_seed(21)
    model = _make_model(num_ram_tokens=4, ram_state_dim=16, max_latents=12)
    with torch.no_grad():
        torch.nn.init.normal_(model.output_proj.weight, std=0.05)
        for block in model.blocks:
            torch.nn.init.normal_(block.adaLN_modulation[1].weight, std=0.02)
    model.eval()

    B, C, ctx, chunk, H, W = 1, 8, 4, 2, 3, 3
    history = torch.randn(B, C, ctx, H, W)
    noisy_future = torch.randn(B, C, chunk, H, W)
    actions = torch.randint(0, 16, (B, ctx + chunk, 2), dtype=torch.long)
    ram_toks = torch.randn(B, ctx + chunk, 4, 16)
    t_future = torch.tensor([[0.3, 0.7]])
    t_full = torch.cat((torch.zeros(B, ctx), t_future), dim=1)

    with torch.no_grad():
        # 1) Causality on RAM tokens: changing future RAM tokens cannot affect past video velocity
        ram_mod = ram_toks.clone()
        ram_mod[:, 3:] = torch.randn_like(ram_mod[:, 3:]) * 10.0
        out_a = model(torch.cat((history, noisy_future), dim=2), actions, t_full, ram_tokens=ram_toks)
        out_b = model(torch.cat((history, noisy_future), dim=2), actions, t_full, ram_tokens=ram_mod)
        assert torch.allclose(out_a[:, :, :3], out_b[:, :, :3], atol=1e-5)
        assert not torch.allclose(out_a[:, :, 3:], out_b[:, :, 3:])

        # 2) Exact cached velocity equivalence with RAM tokens
        cache = model.init_rolling_cache(
            history,
            actions[:, :ctx],
            max_cache_latents=ctx,
            history_ram_tokens=ram_toks[:, :ctx],
        )
        cached_out = model.predict_velocity_cached(
            noisy_future,
            actions[:, ctx:],
            t_future,
            cache.kv,
            position=cache.next_position,
            ram_tokens=ram_toks[:, ctx:],
        )
        assert torch.allclose(out_a[:, :, ctx:], cached_out, atol=1e-5)

        # 3) Rolling eviction past max_latents with RAM tokens
        for step in range(10):
            na = torch.randint(0, 16, (1, 1, 2), dtype=torch.long)
            nr = torch.randn(1, 1, 4, 16)
            pred, cache = model.step_rolling_cache(
                na, cache, ode_steps=2, ode_sampler="heun", next_ram_tokens=nr
            )
            assert pred.shape == (1, C, 1, H, W)
            assert cache.cached_latents == ctx
            assert cache.kv[0].shape[2] == ctx * (4 + H * W)

    # 4) 100% parameter gradient coverage including ram_proj and ram_token_pos
    model.train()
    out_tr = model(torch.cat((history, noisy_future), dim=2), actions, t_full, ram_tokens=ram_toks)
    out_tr.pow(2).mean().backward()
    unused = [name for name, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert unused == []
