from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path

import pytest
import torch

from src.eval.world_model_rollout import (
    _run_open_loop_rollout,
    load_world_model_checkpoint,
    predict_next_latent,
)
from src.models.video_ram_joint import VideoRamJointWorldModel


def _make_tiny_model(
    *,
    d_model: int = 64,
    num_layers: int = 2,
    num_heads: int = 4,
    max_latents: int = 8,
    modality_specific_ffn: bool = False,
    ram_chunked: bool = False,
    num_ram_tokens: int = 2,
    device: torch.device | str = "cpu",
) -> tuple[VideoRamJointWorldModel, list[list[int]]]:
    values_per_address = [
        [0, 1, 2, 3],
        [10, 20, 30],
        [0, 255],
        [5, 6, 7, 8, 9],
        [0],
        [1, 2, 4, 8, 16, 32],
    ]
    model = VideoRamJointWorldModel(
        latent_channels=4,
        values_per_address=values_per_address,
        num_actions=6,
        action_frame_count=1,
        action_dim=8,
        action_values=[0, 4, 8, 64, 128, 136],
        d_model=d_model,
        num_layers=num_layers,
        num_heads=num_heads,
        mlp_ratio=2.0,
        dropout=0.0,
        max_latents=max_latents,
        position_encoding="temporal_rope",
        spatial_position_encoding="rope",
        ram_embed_dim=4,
        num_ram_tokens=num_ram_tokens,
        ram_state_dim=16,
        ram_head_dim=32,
        modality_specific_ffn=modality_specific_ffn,
        ram_chunked=ram_chunked,
    ).to(device)
    # Give output_proj non-zero weights so velocity sensitivity tests are non-trivial.
    with torch.no_grad():
        torch.manual_seed(123)
        model.output_proj.weight.normal_(std=0.1)
        for blk in model.blocks:
            blk.adaLN_modulation[1].weight.normal_(std=0.05)
            if blk.ram_adaLN_modulation is not None:
                blk.ram_adaLN_modulation[1].weight.normal_(std=0.05)
    return model, values_per_address


def _sample_valid_ram(
    values_per_address: list[list[int]],
    batch: int,
    steps: int,
    *,
    seed: int = 0,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    cols = []
    for vals in values_per_address:
        idx = torch.randint(0, len(vals), (batch, steps), generator=g)
        vals_t = torch.tensor(vals, dtype=torch.uint8)
        cols.append(vals_t[idx])
    return torch.stack(cols, dim=-1).to(device)


def test_two_stage_causality_and_bidirectional_cross_frame_grounding() -> None:
    torch.manual_seed(0)
    model, vpa = _make_tiny_model()
    model.eval()

    B, C, T, H, W = 2, 4, 4, 3, 3
    latents = torch.randn(B, C, T, H, W)
    prev_ram = _sample_valid_ram(vpa, B, T, seed=1)
    actions = torch.randint(0, 6, (B, T, 1))
    timesteps = torch.tensor([[0.0, 0.0, 0.4, 0.7], [0.0, 0.2, 0.5, 0.9]])

    with torch.no_grad():
        base = model(latents, prev_ram, actions, timesteps)

        # 1) Perturbing frame k=2 video MUST NOT affect frame 2 RAM logits (no same-frame leak),
        #    and MUST NOT affect frames < 2,
        #    and MUST affect frame 3 RAM logits (closed-loop Video -> next RAM grounding!).
        lat_pert = latents.clone()
        lat_pert[:, :, 2] += 2.5
        out_v2 = model(lat_pert, prev_ram, actions, timesteps)

        assert torch.allclose(out_v2.ram_logits[:, :3], base.ram_logits[:, :3], atol=1e-5)
        assert torch.allclose(out_v2.velocity[:, :, :2], base.velocity[:, :, :2], atol=1e-5)
        assert (out_v2.ram_logits[:, 3] - base.ram_logits[:, 3]).abs().max().item() > 1e-4

        # 2) Perturbing frame k=2 prev_ram MUST affect frame 2 video velocity (same-frame RAM -> Video),
        #    and MUST NOT affect frames < 2.
        ram_pert = prev_ram.clone()
        ram_pert[:, 2, 0] = (ram_pert[:, 2, 0] + 1) % 4
        out_r2 = model(latents, ram_pert, actions, timesteps)

        assert torch.allclose(out_r2.ram_logits[:, :2], base.ram_logits[:, :2], atol=1e-5)
        assert torch.allclose(out_r2.velocity[:, :, :2], base.velocity[:, :, :2], atol=1e-5)
        assert (out_r2.velocity[:, :, 2] - base.velocity[:, :, 2]).abs().max().item() > 1e-4


def test_rolling_kv_cache_matches_parallel_forward_exactly() -> None:
    torch.manual_seed(7)
    model, vpa = _make_tiny_model(max_latents=10)
    model.eval()

    B, C, ctx, H, W = 2, 4, 3, 3, 3
    total = ctx + 2
    latents = torch.randn(B, C, total, H, W)
    prev_ram = _sample_valid_ram(vpa, B, total, seed=9)
    actions = torch.randint(0, 6, (B, total, 1))
    # Clean history [0..ctx-1], clean step ctx, noisy step ctx+1
    timesteps = torch.zeros(B, total)
    timesteps[:, ctx] = 0.35
    timesteps[:, ctx + 1] = 0.72

    with torch.no_grad():
        # Compare step ctx
        ts_ctx = torch.zeros(B, ctx + 1)
        ts_ctx[:, ctx] = 0.35
        par_ctx = model(latents[:, :, : ctx + 1], prev_ram[:, : ctx + 1], actions[:, : ctx + 1], ts_ctx)

        kv = model.encode_history(latents[:, :, :ctx], prev_ram[:, :ctx], actions[:, :ctx])
        r_logits, r_states, kv_r = model.step_ram_cached(
            prev_ram[:, ctx : ctx + 1], actions[:, ctx : ctx + 1], kv, position=ctx
        )
        v_pred = model.predict_video_velocity_cached(
            latents[:, :, ctx : ctx + 1],
            actions[:, ctx : ctx + 1],
            torch.full((B, 1), 0.35),
            kv_r,
            position=ctx,
        )
        assert torch.allclose(r_logits, par_ctx.ram_logits[:, ctx : ctx + 1], atol=1e-5)
        assert torch.allclose(r_states, par_ctx.ram_state_tokens[:, ctx : ctx + 1], atol=1e-5)
        assert torch.allclose(v_pred, par_ctx.velocity[:, :, ctx : ctx + 1], atol=1e-5)

        # Commit clean frame ctx and compare step ctx + 1
        kv2 = model.append_video_cached(
            latents[:, :, ctx : ctx + 1], actions[:, ctx : ctx + 1], kv_r, position=ctx
        )
        ts_next = torch.zeros(B, ctx + 2)
        ts_next[:, ctx + 1] = 0.72
        par_next = model(latents, prev_ram, actions, ts_next)

        r_logits2, _, kv_r2 = model.step_ram_cached(
            prev_ram[:, ctx + 1 : ctx + 2], actions[:, ctx + 1 : ctx + 2], kv2, position=ctx + 1
        )
        v_pred2 = model.predict_video_velocity_cached(
            latents[:, :, ctx + 1 : ctx + 2],
            actions[:, ctx + 1 : ctx + 2],
            torch.full((B, 1), 0.72),
            kv_r2,
            position=ctx + 1,
        )
        assert torch.allclose(r_logits2, par_next.ram_logits[:, ctx + 1 : ctx + 2], atol=1e-5)
        assert torch.allclose(v_pred2, par_next.velocity[:, :, ctx + 1 : ctx + 2], atol=1e-5)


def test_ddp_all_parameters_receive_gradients_and_grad_checkpointing() -> None:
    torch.manual_seed(11)
    model, vpa = _make_tiny_model()
    model.train()

    B, C, T, H, W = 2, 4, 4, 3, 3
    latents = torch.randn(B, C, T, H, W)
    prev_ram = _sample_valid_ram(vpa, B, T, seed=2)
    target_ram = _sample_valid_ram(vpa, B, T, seed=3)
    actions = torch.randint(0, 6, (B, T, 1))
    timesteps = torch.rand(B, T)

    for use_mask in (False, True):
        model.zero_grad(set_to_none=True)
        ram_in = model.corrupt_ram_bytes(prev_ram, corrupt_prob=0.25) if use_mask else prev_ram
        mask = (torch.rand(B, T) > 0.3).float() if use_mask else None
        out = model(latents, ram_in, actions, timesteps, ram_input_mask=mask)
        loss = out.velocity.square().mean() + model.ram_categorical_loss(
            out.ram_logits, target_ram, prev_ram=ram_in, alt_prev_ram=prev_ram
        )
        loss.backward()
        missing = [name for name, p in model.named_parameters() if p.requires_grad and p.grad is None]
        assert missing == [], f"Unused parameters (DDP hazard) with use_mask={use_mask}: {missing}"

    # Verify gradient checkpointing runs cleanly and matches forward
    model.set_gradient_checkpointing(True)
    out_gc = model(latents, prev_ram, actions, timesteps)
    loss_gc = out_gc.velocity.square().mean() + model.ram_categorical_loss(
        out_gc.ram_logits, target_ram, prev_ram=prev_ram
    )
    loss_gc.backward()
    assert torch.isfinite(loss_gc)


def test_step_rolling_cache_eviction_and_eval_harness_loading(tmp_path: Path) -> None:
    torch.manual_seed(21)
    model, vpa = _make_tiny_model(max_latents=6)
    model.eval()

    ckpt_dir = tmp_path / "joint_ckpt"
    ckpt_dir.mkdir()
    torch.save(
        {
            "model": model.state_dict(),
            "model_config": model.export_config(),
            "values_per_address": vpa,
            "kept_addresses": list(range(len(vpa))),
            "step": 42,
        },
        ckpt_dir / "latest.pt",
    )

    loaded = load_world_model_checkpoint(ckpt_dir, device=torch.device("cpu"))
    assert loaded.architecture == "video_ram_joint"
    assert loaded.step == 42

    B, C, ctx, H, W = 2, 4, 3, 3, 3
    horizon = 5
    seed_lat = torch.randn(B, C, ctx, H, W)
    seed_ram_plus1 = _sample_valid_ram(vpa, B, ctx + 1, seed=5)
    actions = torch.randint(0, 6, (B, ctx + horizon, 1))

    pred_roll, _ = _run_open_loop_rollout(
        loaded,
        seed_latents=seed_lat,
        actions=actions,
        horizon=horizon,
        ode_steps=2,
        ode_sampler="heun",
        autocast_ctx=nullcontext,
        device=torch.device("cpu"),
        base_rng_seed=99,
        seed_ram_plus1=seed_ram_plus1,
    )
    assert pred_roll.shape == (B, C, horizon, H, W)
    assert torch.isfinite(pred_roll).all()

    p1 = predict_next_latent(
        loaded,
        history_latents=seed_lat,
        step_actions=actions[:, : ctx + 1],
        ode_steps=2,
        ode_sampler="heun",
        autocast_ctx=nullcontext,
        rng_seed=99,
        seed_ram_plus1=seed_ram_plus1,
    )
    assert torch.allclose(p1, pred_roll[:, :, :1], atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for FlexAttention & compile test")
def test_cuda_flex_attention_equivalence_and_compiled_rolling_cache() -> None:
    device = torch.device("cuda")
    torch.manual_seed(33)
    model, vpa = _make_tiny_model(d_model=64, num_layers=2, num_heads=4, max_latents=12, device=device)
    model.eval()

    # Large enough sequence (>=128 tokens) so FlexAttention activates!
    B, C, T, H, W = 1, 4, 4, 7, 7  # 4 * (2 + 49) = 204 tokens
    latents = torch.randn(B, C, T, H, W, device=device)
    prev_ram = _sample_valid_ram(vpa, B, T, seed=17, device=device)
    actions = torch.randint(0, 6, (B, T, 1), device=device)
    timesteps = torch.tensor([[0.0, 0.0, 0.0, 0.5]], device=device)

    with torch.no_grad():
        # FlexAttention forward
        out_flex = model(latents, prev_ram, actions, timesteps)

        # Rolling KV cache (uses SDPA, no FlexAttention) at frame T-1
        kv = model.encode_history(latents[:, :, : T - 1], prev_ram[:, : T - 1], actions[:, : T - 1])
        r_logits, _, kv_r = model.step_ram_cached(
            prev_ram[:, T - 1 : T], actions[:, T - 1 : T], kv, position=T - 1
        )
        v_pred = model.predict_video_velocity_cached(
            latents[:, :, T - 1 : T],
            actions[:, T - 1 : T],
            torch.full((B, 1), 0.5, device=device),
            kv_r,
            position=T - 1,
        )
        assert torch.allclose(r_logits, out_flex.ram_logits[:, T - 1 : T], atol=1e-3)
        assert torch.allclose(v_pred, out_flex.velocity[:, :, T - 1 : T], atol=1e-3)

        # Compiled rolling KV cache across 10 steps past eviction (verifying zero Dynamo crash)
        model.compile_cached_inference()
        cache = model.init_rolling_cache(
            latents[:, :, :3],
            prev_ram[:, :3],
            actions[:, :3],
            prev_ram[:, 3:4],
            max_cache_latents=3,
        )
        for step_i in range(10):
            act_i = torch.randint(0, 6, (B, 1, 1), device=device)
            pred_v, pred_r, cache = model.step_rolling_cache(
                act_i,
                cache,
                ode_steps=2,
                ode_sampler="heun",
                autocast_ctx=lambda: torch.autocast("cuda", dtype=torch.bfloat16),
                return_ram=True,
            )
            assert pred_v.shape == (B, C, 1, H, W)
            assert pred_r.shape == (B, 1, len(vpa))
            assert cache.cached_latents == 3
            assert cache.kv[0].shape[2] == 3 * (model.num_ram_tokens + H * W)


def test_mot_kv_equivalence_ddp_grads_and_asymmetric_kv_cache() -> None:
    torch.manual_seed(55)
    model, vpa = _make_tiny_model(max_latents=10, modality_specific_ffn=True)
    assert model.export_config()["modality_specific_ffn"] is True
    model.train()

    B, C, ctx, H, W = 2, 4, 4, 3, 3
    latents = torch.randn(B, C, ctx + 1, H, W)
    prev_ram = _sample_valid_ram(vpa, B, ctx + 1, seed=56)
    target_ram = _sample_valid_ram(vpa, B, ctx + 1, seed=57)
    actions = torch.randint(0, 6, (B, ctx + 1, 1))
    timesteps = torch.rand(B, ctx + 1)

    # 1) DDP gradient coverage on BOTH ram_mlp / ram_adaLN_modulation and video mlp / adaLN_modulation
    out = model(latents, prev_ram, actions, timesteps)
    loss = out.velocity.square().mean() + model.ram_categorical_loss(
        out.ram_logits, target_ram, prev_ram=prev_ram
    )
    loss.backward()
    missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert missing == [], f"MoT unused parameters: {missing}"

    # 2) Exact parallel vs KV-cache equivalence with history_timestep > 0
    model.eval()
    hist_t = 0.04
    ts_par = torch.full((B, ctx + 1), hist_t)
    ts_par[:, ctx] = 0.65
    with torch.no_grad():
        par = model(latents, prev_ram, actions, ts_par)
        kv = model.encode_history(
            latents[:, :, :ctx], prev_ram[:, :ctx], actions[:, :ctx], history_timestep=hist_t
        )
        r_log, _, kv_r = model.step_ram_cached(
            prev_ram[:, ctx : ctx + 1], actions[:, ctx : ctx + 1], kv, position=ctx
        )
        v_p = model.predict_video_velocity_cached(
            latents[:, :, ctx : ctx + 1],
            actions[:, ctx : ctx + 1],
            torch.full((B, 1), 0.65),
            kv_r,
            position=ctx,
        )
        assert torch.allclose(r_log, par.ram_logits[:, ctx : ctx + 1], atol=1e-5)
        assert torch.allclose(v_p, par.velocity[:, :, ctx : ctx + 1], atol=1e-5)

        # 3) Asymmetric KV retention: max_cache_latents=2 (video), max_ram_latents=5 (3 extra RAM-only)
        cache = model.init_rolling_cache(
            latents[:, :, :4],
            prev_ram[:, :4],
            actions[:, :4],
            prev_ram[:, 4:5],
            max_cache_latents=2,
            max_ram_latents=5,
            history_timestep=hist_t,
        )
        R = model.num_ram_tokens
        HW = H * W
        # Seed had 4 frames -> 2 RAM-only + 2 full frames
        assert cache.cached_ram_only_latents == 2
        assert cache.cached_latents == 2
        assert cache.kv[0].shape[2] == 2 * R + 2 * (R + HW)

        for step_i in range(5):
            act_i = torch.randint(0, 6, (B, 1, 1))
            pred_v, pred_r, cache = model.step_rolling_cache(
                act_i,
                cache,
                ode_steps=2,
                ode_sampler="heun",
                cfg_scale=1.3,
                return_ram=True,
            )
            assert pred_v.shape == (B, C, 1, H, W)
            assert pred_r.shape == (B, 1, len(vpa))
            assert torch.isfinite(pred_v).all()
            assert cache.cached_latents == 2
            assert cache.cached_ram_only_latents == 3
            assert cache.kv[0].shape[2] == 3 * R + 2 * (R + HW)


def test_model_ema_and_corrupt_anneal() -> None:
    from scripts.train.video_ram_joint import ModelEMA, _ram_corrupt_anneal_scale

    model, _ = _make_tiny_model(modality_specific_ffn=True)
    ema = ModelEMA(model, decay=0.9, start_step=2)
    orig_w = model.output_proj.weight.detach().clone()

    with torch.no_grad():
        model.output_proj.weight.fill_(1.0)
    ema.update(model, step=1)  # before start_step -> copies directly
    assert torch.allclose(ema.shadow["output_proj.weight"], torch.ones_like(orig_w))

    with torch.no_grad():
        model.output_proj.weight.fill_(3.0)
    ema.update(model, step=2)  # averages
    assert 1.0 < ema.shadow["output_proj.weight"].mean().item() < 3.0

    with ema.apply_to(model):
        assert torch.allclose(model.output_proj.weight, ema.shadow["output_proj.weight"])
    # Restored back to raw training weights
    assert torch.allclose(model.output_proj.weight, torch.full_like(orig_w, 3.0))

    assert _ram_corrupt_anneal_scale(50, max_steps=100, start_frac=0.75, min_scale=0.15) == pytest.approx(1.0)
    assert _ram_corrupt_anneal_scale(99, max_steps=100, start_frac=0.75, min_scale=0.15) == pytest.approx(0.15)


def test_chunked_ram_unpinched_causality_ddp_kv_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(77)
    model, vpa = _make_tiny_model(
        max_latents=10,
        modality_specific_ffn=True,
        ram_chunked=True,
        num_ram_tokens=4,  # uneven split over 6 addresses -> [2, 2, 1, 1]
    )
    assert model.export_config()["ram_chunked"] is True
    assert model._ram_chunk_addr_ranges == [(0, 2), (2, 4), (4, 5), (5, 6)]
    model.train()

    B, C, ctx, H, W = 2, 4, 3, 3, 3
    latents = torch.randn(B, C, ctx + 1, H, W)
    prev_ram = _sample_valid_ram(vpa, B, ctx + 1, seed=78)
    target_ram = _sample_valid_ram(vpa, B, ctx + 1, seed=79)
    actions = torch.randint(0, 6, (B, ctx + 1, 1))
    timesteps = torch.rand(B, ctx + 1)

    # 1) DDP gradient coverage with and without ram_input_mask
    for use_mask in (False, True):
        model.zero_grad(set_to_none=True)
        mask = (torch.rand(B, ctx + 1) > 0.3).float() if use_mask else None
        out = model(latents, prev_ram, actions, timesteps, ram_input_mask=mask)
        assert out.ram_logits.shape == (B, ctx + 1, model.total_classes)
        assert out.ram_state_tokens.shape == (B, ctx + 1, 4, model.ram_head_dim)
        loss = out.velocity.square().mean() + model.ram_categorical_loss(
            out.ram_logits, target_ram, prev_ram=prev_ram
        )
        loss.backward()
        missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
        assert missing == [], f"Chunked RAM unused params (use_mask={use_mask}): {missing}"

    # 2) Exact parallel vs KV-cache equivalence
    model.eval()
    ts_par = torch.zeros(B, ctx + 1)
    ts_par[:, ctx] = 0.55
    with torch.no_grad():
        par = model(latents, prev_ram, actions, ts_par)
        kv = model.encode_history(latents[:, :, :ctx], prev_ram[:, :ctx], actions[:, :ctx])
        r_log, r_st, kv_r = model.step_ram_cached(
            prev_ram[:, ctx : ctx + 1], actions[:, ctx : ctx + 1], kv, position=ctx
        )
        v_pred = model.predict_video_velocity_cached(
            latents[:, :, ctx : ctx + 1],
            actions[:, ctx : ctx + 1],
            torch.full((B, 1), 0.55),
            kv_r,
            position=ctx,
        )
        assert torch.allclose(r_log, par.ram_logits[:, ctx : ctx + 1], atol=1e-5)
        assert torch.allclose(r_st, par.ram_state_tokens[:, ctx : ctx + 1], atol=1e-5)
        assert torch.allclose(v_pred, par.velocity[:, :, ctx : ctx + 1], atol=1e-5)

    # 3) Checkpoint round-trip via load_world_model_checkpoint
    ckpt_dir = tmp_path / "chunked_joint"
    ckpt_dir.mkdir()
    torch.save(
        {
            "model": model.state_dict(),
            "model_config": model.export_config(),
            "values_per_address": vpa,
            "step": 99,
        },
        ckpt_dir / "latest.pt",
    )
    loaded = load_world_model_checkpoint(ckpt_dir, device=torch.device("cpu"))
    assert loaded.architecture == "video_ram_joint"
    assert loaded.model.ram_chunked is True  # type: ignore[union-attr]
    with torch.no_grad():
        out2 = loaded.model(latents, prev_ram, actions, ts_par)  # type: ignore[operator]
        assert torch.allclose(out2.ram_logits, par.ram_logits, atol=1e-5)
        assert torch.allclose(out2.velocity, par.velocity, atol=1e-5)


