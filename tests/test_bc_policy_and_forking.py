from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from scripts.collect.fork_savestates import (
    TitleScreenStartTapper,
    build_fork_jobs,
    build_noise_action_probs,
    build_smb1_score_coin_fuzz,
    build_smb1_timer_fuzz,
    discover_savestates,
    mask_non_start_screen_start_button,
    parse_ram_patch_arg,
    score_savestates_by_upcoming_surprise,
)
from src.models.bc_policy import (
    RAMBCPolicy,
    StickyNoiseController,
    format_mesen_action_byte,
    load_bc_policy,
)


def test_bc_policy_forward_sample_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(0)
    vpa = [[0, 1, 2], [0, 10, 20, 30], [0, 255], [0, 1]]
    action_values = [0, 4, 8, 128, 136]
    model = RAMBCPolicy(
        values_per_address=vpa,
        num_actions=len(action_values),
        action_values=action_values,
        context_frames=4,
        embed_dim=4,
        frame_dim=16,
        d_hidden=32,
        num_blocks=2,
        dropout=0.0,
    )
    ram_w = torch.zeros((3, 4, 4), dtype=torch.uint8)
    prev_a = torch.randint(0, len(action_values), (3, 3))

    logits = model(ram_w, prev_a)
    assert logits.shape == (3, len(action_values))
    assert torch.isfinite(logits).all()

    logits_noprev = model(ram_w, None)
    assert logits_noprev.shape == (3, len(action_values))

    act_idx, act_byte, prob = model.sample_action(ram_w, prev_a, greedy=True)
    assert act_idx.shape == (3,)
    assert all(int(b) in action_values for b in act_byte.tolist())
    assert torch.all((prob > 0) & (prob <= 1.0))

    ckpt_path = tmp_path / "bc" / "best.pt"
    ckpt_path.parent.mkdir()
    torch.save(
        {
            "model": model.state_dict(),
            "model_config": model.export_config(),
            "values_per_address": vpa,
            "kept_addresses": [0x000E, 0x0086, 0x075A, 0x0770],
            "step": 123,
        },
        ckpt_path,
    )
    loaded = load_bc_policy(ckpt_path.parent, device=torch.device("cpu"))
    assert loaded.step == 123
    assert loaded.kept_addresses == [0x000E, 0x0086, 0x075A, 0x0770]
    assert torch.allclose(loaded.model(ram_w, prev_a), logits, atol=1e-5)


def test_sticky_noise_controller_and_action_formatting() -> None:
    assert format_mesen_action_byte(0) == "NOOP"
    assert format_mesen_action_byte(8 | 64 | 128) == "RIGHT+B+A"

    action_values = [0, 4, 8, 128]
    ctrl_zero = StickyNoiseController(action_values, noise_prob=0.0, seed=1)
    for _ in range(50):
        idx, byte_v, is_n = ctrl_zero.step(2)
        assert idx == 2 and byte_v == 8 and not is_n

    ctrl = StickyNoiseController(action_values, noise_prob=0.25, sticky_min=8, sticky_max=16, seed=7)
    flags = [ctrl.step(2)[2] for _ in range(2000)]
    frac = sum(flags) / len(flags)
    assert 0.12 < frac < 0.42


def test_ram_patch_parsing_ppu_sync_and_surprise_savestate_picker(tmp_path: Path) -> None:
    assert parse_ram_patch_arg(["0x075A=0,P:0x206D:4,R:0x07FA=3"]) == [
        ("R", 0x075A, 0),
        ("P", 0x206D, 4),
        ("R", 0x07FA, 3),
    ]

    rng = np.random.default_rng(42)
    fuzz = build_smb1_score_coin_fuzz(rng)
    ram_map = {a: v for sp, a, v in fuzz if sp == "R"}
    ppu_map = {a: v for sp, a, v in fuzz if sp == "P"}
    # Exact RAM <-> PPU HUD sync for score digits and coins (including binary CoinTally 0x075E)
    for i in range(5):
        assert ram_map[0x07DE + i] == ppu_map[0x2063 + i]
    assert ppu_map[0x2068] == 0
    assert ram_map[0x07ED] == ppu_map[0x206D]
    assert ram_map[0x07EE] == ppu_map[0x206E]
    assert ram_map[0x075E] == ram_map[0x07ED] * 10 + ram_map[0x07EE]

    tfuzz = build_smb1_timer_fuzz(5)
    assert ("R", 0x07FA, 5) in tfuzz and ("P", 0x207C, 5) in tfuzz

    # Synthetic recording with a rare byte flip near frame 400 (must outscore quiet frame 60!)
    T = 1000
    ram = np.zeros((T, 16), dtype=np.uint8)
    ram[:, 0] = np.arange(T, dtype=np.uint8)  # high-freq counter (p_i = 1.0 -> ignored)
    ram[450:, 5] = 1  # single rare transition (p_i = 0.001) right after savestate at frame 360!
    frames = np.arange(T, dtype=np.uint32)
    np.save(tmp_path / "rec1.ram.npy", ram)
    np.save(tmp_path / "rec1.frames.npy", frames)

    states_dir = tmp_path / "rec1_states"
    states_dir.mkdir()
    for f in (60, 360, 700):
        (states_dir / f"frame_{f:08d}.mss").write_bytes(b"fake")
    discovered = discover_savestates(tmp_path)
    assert len(discovered) == 3
    assert [d[2] for d in discovered] == [60, 360, 700]

    paths, scores = score_savestates_by_upcoming_surprise(
        discovered, lookahead_frames=200, cache_path=tmp_path / "cache.json"
    )
    assert len(paths) == 3
    # Savestate at frame 360 (90f before rare flip at 450) must score much higher than quiet frames 60 & 700
    assert scores[1] > scores[0] * 10.0 and scores[1] > scores[2] * 10.0

    jobs = build_fork_jobs(
        all_states=discovered,
        output_dir=tmp_path / "out",
        num_states=16,
        branches_per_state=2,
        fork_frames=1000,
        warmup_frames=30,
        fuzz_preset="smb1_mechanics",
        surprise_ratio=0.65,
        surprise_lookahead=200,
        surprise_cache_path=tmp_path / "cache.json",
        extra_patches=[],
        noise_prob=0.2,
        sticky_min=6,
        sticky_max=20,
        temperature=0.8,
        greedy=False,
        seed=42,
    )
    assert len(jobs) == 32
    assert all(j.num_frames == 1000 for j in jobs)
    assert any(j.warmup_frames == 30 and j.mem_patches for j in jobs)
    has_lives0 = any(("R", 0x075A, 0) in j.mem_patches for j in jobs)
    has_timer_ppu = any(any(sp == "P" and a == 0x207C and 4 <= v <= 6 for sp, a, v in j.mem_patches) for j in jobs)
    assert has_lives0 and has_timer_ppu


def test_start_button_blocked_in_noise_and_midgame_allowed_on_title() -> None:
    action_values = [0, 8, 16, 24, 32, 128]  # NOOP, RIGHT, START, RIGHT+START, SELECT, A
    probs = build_noise_action_probs(action_values)
    # START (16), RIGHT+START (24), and SELECT (32) must have 0 probability in noise bursts
    assert probs[2] == 0.0 and probs[3] == 0.0 and probs[4] == 0.0
    ctrl = StickyNoiseController(action_values, noise_prob=1.0, sticky_min=1, sticky_max=3, seed=5, action_probs=probs)
    for _ in range(200):
        _, b, _ = ctrl.step(0)
        assert (b & (16 | 32)) == 0

    ram_game = np.zeros(2048, dtype=np.uint8)
    ram_game[0x0770] = 1  # gameplay
    assert mask_non_start_screen_start_button(16, ram_game, is_smb1=True) == 0
    assert mask_non_start_screen_start_button(24, ram_game, is_smb1=True) == 8  # keeps RIGHT, strips START

    ram_title_loading = np.zeros(2048, dtype=np.uint8)
    ram_title_loading[0x0770] = 0
    ram_title_loading[0x0772] = 0  # title screen initializing (not ready for START yet)

    ram_title = np.zeros(2048, dtype=np.uint8)
    ram_title[0x0770] = 0  # title/start screen
    ram_title[0x0772] = 1  # interactive title screen
    assert mask_non_start_screen_start_button(16, ram_title, is_smb1=True) == 16

    # Single-tap TitleScreenStartTapper: ignores loading frames, fires ONE 3-frame tap per visit
    tapper = TitleScreenStartTapper(dwell_min=5, dwell_max=5, tap_frames=3, seed=1)
    assert all(tapper.step(0, ram_title_loading, is_smb1=True) == (0, False) for _ in range(10))
    outputs = [tapper.step(0, ram_title, is_smb1=True) for _ in range(20)]
    tapped_frames = [i for i, (b, inj) in enumerate(outputs) if inj and b == 16]
    assert tapped_frames == [4, 5, 6]
    # Leaving title screen (gameplay) resets tapper for any future title-screen visit
    assert tapper.step(0, ram_game, is_smb1=True) == (0, False)
    outputs2 = [tapper.step(0, ram_title, is_smb1=True) for _ in range(12)]
    assert [i for i, (b, inj) in enumerate(outputs2) if inj and b == 16] == [4, 5, 6]


