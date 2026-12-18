from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.ram_world_model import RAMWorldModel, build_semantic_column_indices


def _make_model(**kwargs) -> RAMWorldModel:
    values_per_address = [
        [0, 1, 2, 3],
        [0, 5, 10, 20, 40, 80],
        list(range(16)),
        [0, 255],
        [1, 2, 4, 8, 16, 32, 64, 128],
    ]
    defaults = dict(
        values_per_address=values_per_address,
        num_actions=8,
        action_values=[0, 4, 8, 16, 64, 128, 136, 200],
        embed_dim=4,
        d_model=32,
        num_layers=2,
        num_heads=4,
        action_dim=16,
        num_state_tokens=2,
        state_dim=16,
        head_dim=24,
        stay_gate_init_bias=3.0,
    )
    defaults.update(kwargs)
    return RAMWorldModel(**defaults)


def _sample_ram(model: RAMWorldModel, values_per_address: list[list[int]], B: int, T: int) -> torch.Tensor:
    out = torch.empty((B, T, len(values_per_address)), dtype=torch.uint8)
    for col, vals in enumerate(values_per_address):
        idx = torch.randint(0, len(vals), (B, T))
        out[:, :, col] = torch.tensor(vals, dtype=torch.uint8)[idx]
    return out


def test_forward_shapes_and_stay_gate_starts_as_copy_baseline() -> None:
    torch.manual_seed(0)
    vals = [[0, 1, 2, 3], [0, 5, 10, 20], [0, 1, 2, 3, 4, 5], [0, 255]]
    model = _make_model(values_per_address=vals, stay_gate_init_bias=6.0).eval()
    ram = _sample_ram(model, vals, B=2, T=5)
    actions = torch.randint(0, 8, (2, 5), dtype=torch.long)

    with torch.no_grad():
        out = model(ram, actions)
        pred = model.logits_to_values(out.logits)

    assert out.logits.shape == (2, 5, model.total_classes)
    assert out.state_tokens.shape == (2, 5, 2, 16)
    assert pred.dtype == torch.uint8
    assert torch.equal(pred, ram)


def test_causality_future_ram_cannot_affect_past_predictions() -> None:
    torch.manual_seed(1)
    vals = [[0, 1, 2, 3], [0, 5, 10, 20], [0, 1, 2, 3, 4, 5], [0, 255]]
    model = _make_model(values_per_address=vals).eval()
    ram = _sample_ram(model, vals, B=1, T=6)
    actions = torch.randint(0, 8, (1, 6), dtype=torch.long)

    ram_mod = ram.clone()
    ram_mod[:, 3:] = ram[:, :3]
    act_mod = actions.clone()
    act_mod[:, 3:] = (act_mod[:, 3:] + 1) % 8

    with torch.no_grad():
        out_a = model(ram, actions)
        out_b = model(ram_mod, act_mod)

    assert torch.allclose(out_a.logits[:, :3], out_b.logits[:, :3], atol=1e-5)
    assert torch.allclose(out_a.state_tokens[:, :3], out_b.state_tokens[:, :3], atol=1e-5)


def test_rolling_cache_matches_full_forward_over_multistep_rollout() -> None:
    torch.manual_seed(2)
    vals = [[0, 1, 2, 3], [0, 5, 10, 20], [0, 1, 2, 3, 4, 5], [0, 255]]
    model = _make_model(values_per_address=vals, stay_gate_init_bias=0.5).eval()
    with torch.no_grad():
        torch.nn.init.normal_(model.value_head.weight, std=0.3)

    seed_ram = _sample_ram(model, vals, B=1, T=4)
    all_actions = torch.randint(0, 8, (1, 9), dtype=torch.long)

    with torch.no_grad():
        # Reference: recompute full causal forward pass at each rollout step
        ref_ram = seed_ram
        ref_preds = []
        ref_states = []
        for off in range(5):
            out = model(ref_ram, all_actions[:, 1 : 4 + off + 1])
            p = model.logits_to_values(out.logits[:, -1:])
            ref_preds.append(p)
            ref_states.append(out.state_tokens[:, -1:])
            ref_ram = torch.cat((ref_ram, p), dim=1)

        # Rolling KV cache (large enough cap -> zero eviction -> exact match)
        cache = model.init_rolling_cache(seed_ram, all_actions[:, :4], max_cache_frames=16)
        kv_preds = []
        kv_states = []
        for off in range(5):
            p, st, cache = model.step_rolling_cache(all_actions[:, 4 + off : 4 + off + 1], cache)
            kv_preds.append(p)
            kv_states.append(st)

    assert torch.equal(torch.cat(ref_preds, dim=1), torch.cat(kv_preds, dim=1))
    assert torch.allclose(torch.cat(ref_states, dim=1), torch.cat(kv_states, dim=1), atol=1e-5)


def test_rolling_cache_evicts_cleanly_over_long_rollout() -> None:
    torch.manual_seed(3)
    vals = [[0, 1, 2, 3], [0, 5, 10, 20], [0, 1, 2, 3, 4, 5], [0, 255]]
    model = _make_model(values_per_address=vals).eval()
    seed_ram = _sample_ram(model, vals, B=1, T=5)
    seed_act = torch.randint(0, 8, (1, 5), dtype=torch.long)

    with torch.no_grad():
        cache = model.init_rolling_cache(seed_ram, seed_act, max_cache_frames=4)
        for step in range(20):
            na = torch.randint(0, 8, (1, 1), dtype=torch.long)
            pred, st, cache = model.step_rolling_cache(na, cache)
            assert pred.shape == (1, 1, 4)
            assert st.shape == (1, 1, 2, 16)
            assert cache.cached_frames == 4
            assert cache.kv[0].shape[2] == 4
            assert cache.next_position == 4 + step + 1


def test_categorical_loss_all_params_receive_grads_and_change_boost_works() -> None:
    torch.manual_seed(4)
    vals = [[0, 1, 2, 3], [0, 5, 10, 20], [0, 1, 2, 3, 4, 5], [0, 255]]
    model = _make_model(values_per_address=vals)
    model.set_gradient_checkpointing(True)
    ram = _sample_ram(model, vals, B=2, T=6)
    actions = torch.randint(0, 8, (2, 6), dtype=torch.long)

    out = model(ram[:, :-1], actions[:, 1:])
    loss, _ = model.categorical_loss(
        out.logits,
        ram[:, 1:],
        prev_ram=ram[:, :-1],
        focal_gamma=1.0,
        change_boost=5.0,
    )
    assert torch.isfinite(loss) and loss.item() > 0.0
    loss.backward()

    unused = [name for name, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert unused == []


def test_build_semantic_column_indices() -> None:
    kept = [0x0086, 0x00CE, 0x07F8, 0x00FB, 0x075A]
    groups = build_semantic_column_indices(kept)
    assert groups["player"] == [0, 1]
    assert groups["timers_hud"] == [2]
    assert groups["audio"] == [3]
    assert groups["score_world"] == [4]


def test_forward_with_rollout_matches_step_rolling_cache_and_has_full_grads() -> None:
    torch.manual_seed(9)
    vals = [[0, 1, 2, 3], [0, 5, 10, 20], [0, 1, 2, 3, 4, 5], [0, 255]]
    model = _make_model(values_per_address=vals, stay_gate_init_bias=0.5).eval()
    with torch.no_grad():
        torch.nn.init.normal_(model.value_head.weight, std=0.3)

    B, T, K = 2, 4, 5
    full_ram = _sample_ram(model, vals, B=B, T=T + K)
    full_actions = torch.randint(0, 8, (B, T + K), dtype=torch.long)

    with torch.no_grad():
        out = model(full_ram[:, :T], full_actions[:, 1:], rollout_frames=K)
        assert out.logits.shape == (B, T + K - 1, model.total_classes)
        assert out.state_tokens.shape == (B, T + K - 1, 2, 16)
        assert out.rollout_input_ram is not None
        assert out.rollout_input_ram.shape == (B, K, len(vals))
        roll_preds = model.logits_to_values(out.logits[:, T - 1 :])

        # Compare exact step-by-step rolling cache (cap=T to match eviction window)
        cache = model.init_rolling_cache(full_ram[:, :T], full_actions[:, :T], max_cache_frames=T)
        ref_preds = []
        ref_states = []
        for off in range(K):
            p, st, cache = model.step_rolling_cache(full_actions[:, T + off : T + off + 1], cache)
            ref_preds.append(p)
            ref_states.append(st)

    assert torch.equal(roll_preds, torch.cat(ref_preds, dim=1))
    assert torch.allclose(out.state_tokens[:, T - 1 :], torch.cat(ref_states, dim=1), atol=1e-5)

    # Verify differentiability + gradient checkpointing + 100% parameter grad coverage
    model.train()
    model.set_gradient_checkpointing(True)
    out_tr = model(full_ram[:, :T], full_actions[:, 1:], rollout_frames=K)
    tf_loss, _ = model.categorical_loss(
        out_tr.logits[:, :T],
        full_ram[:, 1 : T + 1],
        prev_ram=full_ram[:, :T],
    )
    roll_loss, _ = model.categorical_loss(
        out_tr.logits[:, T - 1 :],
        full_ram[:, T : T + K],
        prev_ram=out_tr.rollout_input_ram,
        alt_prev_ram=full_ram[:, T - 1 : T + K - 1],
    )
    (tf_loss + roll_loss).backward()
    unused = [name for name, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert unused == []
