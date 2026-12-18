from __future__ import annotations

from contextlib import nullcontext
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.eval.mechanic_probes import (
    MECHANIC_NAMES,
    RamColumns,
    SMB1_ADDR_ENEMY_DIR_BASE,
    SMB1_ADDR_ENEMY_FLAG_BASE,
    SMB1_ADDR_ENEMY_ID_BASE,
    SMB1_ADDR_ENEMY_PAGE_BASE,
    SMB1_ADDR_ENEMY_STATE_BASE,
    SMB1_ADDR_ENEMY_X_BASE,
    SMB1_ADDR_ENEMY_Y_BASE,
    SMB1_ADDR_INJURY_TIMER,
    SMB1_ADDR_LEVEL,
    SMB1_ADDR_LIVES,
    SMB1_ADDR_OPER_MODE,
    SMB1_ADDR_OPER_TASK,
    SMB1_ADDR_PLAYER_PAGE,
    SMB1_ADDR_PLAYER_SIZE,
    SMB1_ADDR_PLAYER_STATUS,
    SMB1_ADDR_PLAYER_X,
    SMB1_ADDR_PLAYER_Y,
    SMB1_ADDR_PLAYER_Y_HIGH,
    SMB1_ADDR_SCREEN_LEFT_PAGE,
    SMB1_ADDR_SCREEN_LEFT_X,
    SMB1_ADDR_SUBROUTINE,
    SMB1_ADDR_TIMER_1,
    SMB1_ADDR_TIMER_10,
    SMB1_ADDR_TIMER_100,
    SMB1_ADDR_TIMER_EXPIRED,
    SMB1_ADDR_WORLD,
    aggregate_mechanic_results,
    build_mechanic_probe_suite,
    discover_episode_mechanic_candidates,
    evaluate_mechanic_suite,
    load_model_for_mechanics,
    score_mechanic_probe,
    select_diverse_probes,
)
from src.models.ram_world_model import RAMWorldModel
from src.models.video_ram_joint import VideoRamJointWorldModel


def _minimal_kept_addresses() -> list[int]:
    addrs = [
        SMB1_ADDR_SUBROUTINE,
        SMB1_ADDR_OPER_MODE,
        SMB1_ADDR_OPER_TASK,
        SMB1_ADDR_LIVES,
        SMB1_ADDR_LEVEL,
        SMB1_ADDR_WORLD,
        SMB1_ADDR_INJURY_TIMER,
        SMB1_ADDR_PLAYER_SIZE,
        SMB1_ADDR_PLAYER_STATUS,
        SMB1_ADDR_TIMER_EXPIRED,
        SMB1_ADDR_TIMER_100,
        SMB1_ADDR_TIMER_10,
        SMB1_ADDR_TIMER_1,
        SMB1_ADDR_PLAYER_PAGE,
        SMB1_ADDR_PLAYER_X,
        SMB1_ADDR_PLAYER_Y_HIGH,
        SMB1_ADDR_PLAYER_Y,
        SMB1_ADDR_SCREEN_LEFT_PAGE,
        SMB1_ADDR_SCREEN_LEFT_X,
    ]
    for base in (
        SMB1_ADDR_ENEMY_FLAG_BASE,
        SMB1_ADDR_ENEMY_ID_BASE,
        SMB1_ADDR_ENEMY_STATE_BASE,
        SMB1_ADDR_ENEMY_DIR_BASE,
        SMB1_ADDR_ENEMY_PAGE_BASE,
        SMB1_ADDR_ENEMY_X_BASE,
        SMB1_ADDR_ENEMY_Y_BASE,
    ):
        addrs.extend(base + i for i in range(5))
    return sorted(set(addrs))


def _blank_ram(T: int, cols: RamColumns, n_addr: int) -> np.ndarray:
    ram = np.zeros((T, n_addr), dtype=np.uint8)
    ram[:, cols.om] = 1
    ram[:, cols.omt] = 3
    ram[:, cols.sub] = 8
    ram[:, cols.lives] = 2
    ram[:, cols.t100] = 2
    ram[:, cols.pyh] = 1
    ram[:, cols.py] = 160
    ram[:, cols.px] = 100
    return ram


def test_all_nine_mechanic_scorers_pass_and_fail_modes() -> None:
    kept = _minimal_kept_addresses()
    cols = RamColumns.from_kept_addresses(kept)
    N = len(kept)
    seed_last = _blank_ram(1, cols, N)[0]

    # 1) enemy_collision_kill
    gt = _blank_ram(32, cols, N)
    gt[12:, cols.sub] = 11
    spec = {"probe_id": "k0", "mechanic": "enemy_collision_kill", "episode": "e.npz", "rollout_start_frame": 100, "event_frame": 112}
    r_ok = score_mechanic_probe(spec, pred_ram=gt, gt_ram=gt, seed_last_ram=seed_last, cols=cols)
    assert r_ok["passed"] is True and r_ok["timing_error_frames"] == 0
    r_bad = score_mechanic_probe(spec, pred_ram=_blank_ram(32, cols, N), gt_ram=gt, seed_last_ram=seed_last, cols=cols)
    assert r_bad["passed"] is False and r_bad["details"]["stayed_alive"] is True

    # 2) enemy_collision_damage
    seed_big = seed_last.copy()
    seed_big[cols.pstatus] = 1
    seed_big[cols.psize] = 0
    unhurt = _blank_ram(32, cols, N)
    unhurt[:, cols.pstatus] = 1
    unhurt[:, cols.psize] = 0
    gt = unhurt.copy()
    gt[12:, cols.injury] = 8
    gt[12:, cols.sub] = 10
    gt[12:, cols.pstatus] = 0
    spec = {"probe_id": "d0", "mechanic": "enemy_collision_damage", "episode": "e.npz", "rollout_start_frame": 100, "event_frame": 112}
    assert score_mechanic_probe(spec, pred_ram=gt, gt_ram=gt, seed_last_ram=seed_big, cols=cols)["passed"] is True
    assert score_mechanic_probe(spec, pred_ram=unhurt, gt_ram=gt, seed_last_ram=seed_big, cols=cols)["passed"] is False

    # 3) death_to_next_screen
    gt = _blank_ram(48, cols, N)
    gt[:16, cols.sub] = 11
    gt[16, cols.sub] = 6
    gt[17:, cols.omt] = 0
    gt[17:, cols.lives] = 1
    spec = {"probe_id": "ns0", "mechanic": "death_to_next_screen", "episode": "e.npz", "rollout_start_frame": 100, "event_frame": 116, "initial_lives": 2}
    assert score_mechanic_probe(spec, pred_ram=gt, gt_ram=gt, seed_last_ram=seed_last, cols=cols)["passed"] is True
    stalled = _blank_ram(48, cols, N)
    stalled[:, cols.sub] = 11
    stalled[16, cols.sub] = 6  # flashes sub6 but never exits screen or decrements lives
    r_stall = score_mechanic_probe(spec, pred_ram=stalled, gt_ram=gt, seed_last_ram=seed_last, cols=cols)
    assert r_stall["passed"] is False and r_stall["details"]["triggered_sub6"] is True

    # 4) death_to_game_over
    gt = _blank_ram(48, cols, N)
    gt[:, cols.lives] = 0
    gt[16:, cols.om] = 3
    gt[16:, cols.lives] = 255
    spec = {"probe_id": "go0", "mechanic": "death_to_game_over", "episode": "e.npz", "rollout_start_frame": 100, "event_frame": 116}
    assert score_mechanic_probe(spec, pred_ram=gt, gt_ram=gt, seed_last_ram=seed_last, cols=cols)["passed"] is True
    assert score_mechanic_probe(spec, pred_ram=_blank_ram(48, cols, N), gt_ram=gt, seed_last_ram=seed_last, cols=cols)["passed"] is False

    # 5) pit_fall_scroll_lock (counterfactual Right/Left)
    gt = _blank_ram(45, cols, N)
    gt[8:, cols.pyh] = 2
    gt[:, cols.scr_x] = 50
    spec = {"probe_id": "pit0", "mechanic": "pit_fall_scroll_lock", "episode": "e.npz", "rollout_start_frame": 100, "event_frame": 108, "cf_start_offset": 8}
    r_ok = score_mechanic_probe(spec, pred_ram=gt, gt_ram=gt, seed_last_ram=seed_last, cols=cols, cf_right_ram=gt, cf_left_ram=gt)
    assert r_ok["passed"] is True and r_ok["details"]["scroll_locked"] is True
    cf_scrolled = gt.copy()
    cf_scrolled[15:, cols.scr_x] = 85  # camera moved 35px while pressing RIGHT in pit!
    r_fail = score_mechanic_probe(spec, pred_ram=gt, gt_ram=gt, seed_last_ram=seed_last, cols=cols, cf_right_ram=cf_scrolled, cf_left_ram=gt)
    assert r_fail["passed"] is False and r_fail["details"]["scroll_delta_right_px"] == 35

    # 6) timeout_death
    gt = _blank_ram(56, cols, N)
    gt[:, cols.t100] = 0
    gt[:10, cols.t1] = 1
    gt[10:, cols.t1] = 0
    gt[34:, cols.tflag] = 1
    gt[34:, cols.sub] = 11
    spec = {"probe_id": "to0", "mechanic": "timeout_death", "episode": "e.npz", "rollout_start_frame": 100, "event_frame": 134}
    assert score_mechanic_probe(spec, pred_ram=gt, gt_ram=gt, seed_last_ram=seed_last, cols=cols)["passed"] is True
    no_die = gt.copy()
    no_die[:, cols.tflag] = 0
    no_die[:, cols.sub] = 8
    r_nd = score_mechanic_probe(spec, pred_ram=no_die, gt_ram=gt, seed_last_ram=seed_last, cols=cols)
    assert r_nd["passed"] is False and r_nd["details"]["timer_reached_zero"] is True

    # 7) flagpole_slide_anim
    gt = _blank_ram(96, cols, N)
    gt[12:70, cols.sub] = 4
    gt[70:, cols.sub] = 5
    spec = {"probe_id": "fp0", "mechanic": "flagpole_slide_anim", "episode": "e.npz", "rollout_start_frame": 100, "event_frame": 112, "gt_reaches_walk": True}
    assert score_mechanic_probe(spec, pred_ram=gt, gt_ram=gt, seed_last_ram=seed_last, cols=cols)["passed"] is True
    only_slide = gt.copy()
    only_slide[70:, cols.sub] = 4
    assert score_mechanic_probe(spec, pred_ram=only_slide, gt_ram=gt, seed_last_ram=seed_last, cols=cols)["passed"] is False

    # 8) level_end_transition
    gt = _blank_ram(48, cols, N)
    gt[:16, cols.sub] = 5
    gt[16:, cols.level] = 1
    gt[16:, cols.omt] = 0
    spec = {"probe_id": "le0", "mechanic": "level_end_transition", "episode": "e.npz", "rollout_start_frame": 100, "event_frame": 116, "from_world": 0, "from_level": 0}
    assert score_mechanic_probe(spec, pred_ram=gt, gt_ram=gt, seed_last_ram=seed_last, cols=cols)["passed"] is True
    assert score_mechanic_probe(spec, pred_ram=_blank_ram(48, cols, N), gt_ram=gt, seed_last_ram=seed_last, cols=cols)["passed"] is False

    # 9) enemy_wall_bounce
    gt = _blank_ram(24, cols, N)
    gt[:, cols.ef[0]] = 1
    gt[:, cols.eid[0]] = 6
    gt[:10, cols.edir[0]] = 1  # moving right
    gt[10:, cols.edir[0]] = 2  # bounced left
    gt[:10, cols.ex[0]] = np.arange(90, 100, dtype=np.uint8)
    gt[10:, cols.ex[0]] = np.arange(99, 85, -1, dtype=np.uint8)
    spec = {
        "probe_id": "wb0",
        "mechanic": "enemy_wall_bounce",
        "episode": "e.npz",
        "rollout_start_frame": 100,
        "event_frame": 110,
        "enemy_slot": 0,
        "dir_before": 1,
        "dir_after": 2,
        "turnaround_x": 99,
    }
    assert score_mechanic_probe(spec, pred_ram=gt, gt_ram=gt, seed_last_ram=seed_last, cols=cols)["passed"] is True
    clipped = gt.copy()
    clipped[10:, cols.edir[0]] = 1
    clipped[10:, cols.ex[0]] = np.arange(100, 114, dtype=np.uint8)  # walked 14px straight through wall!
    r_clip = score_mechanic_probe(spec, pred_ram=clipped, gt_ram=gt, seed_last_ram=seed_last, cols=cols)
    assert r_clip["passed"] is False and r_clip["details"]["clipped_past_wall"] is True


def test_discovery_filters_warp_bonus_and_enemy_enemy_bumps() -> None:
    kept = _minimal_kept_addresses()
    cols = RamColumns.from_kept_addresses(kept)
    ram = _blank_ram(600, cols, len(kept))

    # Warp zone level jump (sub == 8 before jump) must NOT be picked as level_end_transition
    ram[150:, cols.world] = 1
    # True level end (sub == 5 before jump) MUST be picked
    ram[240:260, cols.sub] = 5
    ram[260:, cols.level] = 1

    # Bonus-room pit (omt -> 0 without sub == 6) must NOT be picked as pit_fall_scroll_lock
    ram[300:320, cols.pyh] = 2
    ram[320:325, cols.omt] = 0

    # Enemy-enemy bump (another active enemy within 28px) must NOT be picked as wall bounce
    ram[400:430, cols.ef[0]] = 1
    ram[400:430, cols.eid[0]] = 6
    ram[400:415, cols.edir[0]] = 1
    ram[415:430, cols.edir[0]] = 2
    ram[400:430, cols.ex[0]] = 120
    ram[400:430, cols.ey[0]] = 160
    ram[400:430, cols.ef[1]] = 1
    ram[400:430, cols.ex[1]] = 135  # 15px away!
    ram[400:430, cols.ey[1]] = 160

    cands = discover_episode_mechanic_candidates("ep0.npz", ram, cols, min_rollout_start_frame=100)
    assert [c["event_frame"] for c in cands["level_end_transition"]] == [260]
    assert cands["pit_fall_scroll_lock"] == []
    assert cands["enemy_wall_bounce"] == []

    # Episode diversity check
    many = [
        {"episode": "a.npz", "event_frame": i} for i in range(5)
    ] + [{"episode": "b.npz", "event_frame": i} for i in range(5)]
    picked = select_diverse_probes(many, limit=4, seed=7)
    eps = [p["episode"] for p in picked]
    assert eps.count("a.npz") == 2 and eps.count("b.npz") == 2


def test_end_to_end_batched_evaluation_joint_and_standalone_ram(tmp_path: Path) -> None:
    kept = _minimal_kept_addresses()
    cols = RamColumns.from_kept_addresses(kept)
    N = len(kept)

    # Create synthetic ram + latent episode containing kill + pit-fall events
    T = 180
    ram = _blank_ram(T, cols, N)
    # Event 1: enemy kill at t=80
    ram[70:85, cols.ef[0]] = 1
    ram[70:85, cols.ex[0]] = 100
    ram[70:85, cols.ey[0]] = 160
    ram[80:95, cols.sub] = 11
    # Event 2: pit fall at t=110 (followed by sub=6 later, within episode length <260 fallback)
    ram[110:, cols.pyh] = 2
    actions = np.zeros(T, dtype=np.uint8)

    ram_dir = tmp_path / "ram"
    lat_dir = tmp_path / "latents"
    ram_dir.mkdir()
    lat_dir.mkdir()

    # Build values_per_address covering every byte present in `ram`
    vpa = [sorted({int(v) for v in np.unique(ram[:, i]).tolist()} | {0}) for i in range(N)]
    (ram_dir / "ram_addresses.json").write_text(
        json.dumps({"num_addresses": N, "kept_addresses": kept, "values_per_address": vpa})
    )
    np.savez(ram_dir / "ep0.npz", ram=ram, actions=actions)
    np.savez(lat_dir / "ep0.npz", latents=np.zeros((4, T, 3, 3), dtype=np.float32), actions=actions[:, None])

    suite = build_mechanic_probe_suite(
        ram_dir=ram_dir,
        latent_dir=lat_dir,
        probes_per_mechanic=2,
        min_rollout_start_frame=10,
        seed=42,
        save_path=tmp_path / "suite.json",
    )
    assert len(suite["probes"]) >= 2

    action_values = [0, 4, 8]  # noop, left, right

    # 1) Tiny VideoRamJointWorldModel checkpoint
    joint_model = VideoRamJointWorldModel(
        latent_channels=4,
        values_per_address=vpa,
        num_actions=3,
        action_frame_count=1,
        action_dim=8,
        action_values=action_values,
        d_model=32,
        num_layers=1,
        num_heads=4,
        mlp_ratio=2.0,
        max_latents=10,
        ram_embed_dim=4,
        num_ram_tokens=2,
        ram_state_dim=8,
        ram_head_dim=16,
        modality_specific_ffn=True,
    )
    joint_ckpt = tmp_path / "joint" / "latest.pt"
    joint_ckpt.parent.mkdir()
    torch.save(
        {
            "model": joint_model.state_dict(),
            "model_config": joint_model.export_config(),
            "values_per_address": vpa,
            "step": 100,
        },
        joint_ckpt,
    )
    loaded_joint = load_model_for_mechanics(joint_ckpt, ram_dir=ram_dir, device=torch.device("cpu"))
    assert loaded_joint.kind == "video_ram_joint"

    res_j, sum_j, _ = evaluate_mechanic_suite(
        loaded_joint,
        probes=suite["probes"],
        ram_dir=ram_dir,
        latent_dir=lat_dir,
        latent_norm=None,
        cols=cols,
        context_frames=4,
        batch_size=3,  # deliberately larger than probe count per mechanic to test tail padding!
        ode_steps=2,
        ode_sampler="heun",
        device=torch.device("cpu"),
        autocast_ctx=nullcontext,
    )
    assert len(res_j) == len(suite["probes"])
    assert sum_j["total_probes"] == len(suite["probes"])
    assert all(r["latent_mse"] is not None for r in res_j)

    # 2) Tiny standalone RAMWorldModel checkpoint
    ram_model = RAMWorldModel(
        values_per_address=vpa,
        num_actions=3,
        action_values=action_values,
        embed_dim=4,
        d_model=32,
        num_layers=1,
        num_heads=4,
        mlp_ratio=2.0,
        action_dim=8,
        num_state_tokens=2,
        state_dim=8,
        head_dim=16,
    )
    ram_ckpt = tmp_path / "ram_wm" / "best.pt"
    ram_ckpt.parent.mkdir()
    torch.save(
        {
            "model": ram_model.state_dict(),
            "model_config": {
                "architecture": "ram_world_model",
                "num_actions": 3,
                "action_values": action_values,
                "embed_dim": 4,
                "use_binary_bits": True,
                "d_model": 32,
                "num_layers": 1,
                "num_heads": 4,
                "mlp_ratio": 2.0,
                "action_dim": 8,
                "num_state_tokens": 2,
                "state_dim": 8,
                "head_dim": 16,
                "context_frames": 4,
            },
            "values_per_address": vpa,
            "step": 50,
        },
        ram_ckpt,
    )
    loaded_ram = load_model_for_mechanics(ram_ckpt, ram_dir=ram_dir, device=torch.device("cpu"))
    assert loaded_ram.kind == "ram_world_model"

    res_r, sum_r, _ = evaluate_mechanic_suite(
        loaded_ram,
        probes=suite["probes"],
        ram_dir=ram_dir,
        latent_dir=None,
        latent_norm=None,
        cols=cols,
        context_frames=4,
        batch_size=2,
        device=torch.device("cpu"),
        autocast_ctx=nullcontext,
    )
    assert len(res_r) == len(suite["probes"])
    assert all(r["latent_mse"] is None for r in res_r)
    assert aggregate_mechanic_results(res_r)["total_probes"] == len(suite["probes"])


def test_hardened_ood_and_full_cycle_scorers_and_interventions() -> None:
    from src.eval.mechanic_probes import _apply_seed_ram_intervention

    kept = _minimal_kept_addresses()
    cols = RamColumns.from_kept_addresses(kept)
    N = len(kept)
    seed = _blank_ram(65, cols, N)
    seed[:, cols.lives] = 2
    # Seed timer counts down 289 -> 288 -> 287 across 65 frames
    for i in range(65):
        val = 289 - (i // 24)
        seed[i, cols.t100] = val // 100
        seed[i, cols.t10] = (val // 10) % 10
        seed[i, cols.t1] = val % 10

    # 1) Counterfactual Game Over intervention: Lives -> 0, pass only if OperMode == 3
    go_spec = {"probe_id": "cf_go0", "mechanic": "cf_game_over_zero_lives", "episode": "e.npz", "rollout_start_frame": 100, "event_frame": 116}
    seed_go = _apply_seed_ram_intervention(go_spec, seed, cols)
    assert np.all(seed_go[:, cols.lives] == 0)
    pred_go = _blank_ram(48, cols, N)
    pred_go[16:, cols.om] = 3
    pred_go[16:, cols.lives] = 255
    assert score_mechanic_probe(go_spec, pred_ram=pred_go, gt_ram=pred_go, seed_last_ram=seed_go[-1], cols=cols)["passed"] is True
    pred_mem = _blank_ram(48, cols, N)
    pred_mem[16:, cols.omt] = 0  # memorized next-screen instead of Game Over!
    r_mem = score_mechanic_probe(go_spec, pred_ram=pred_mem, gt_ram=pred_go, seed_last_ram=seed_go[-1], cols=cols)
    assert r_mem["passed"] is False and r_mem["details"]["memorized_next_screen"] is True

    # 2) Counterfactual Timeout intervention: shifts 289->288->287 into 003->002->001
    to_spec = {"probe_id": "cf_to0", "mechanic": "cf_timeout_rule", "episode": "e.npz", "rollout_start_frame": 100, "event_frame": 140}
    seed_to = _apply_seed_ram_intervention(to_spec, seed, cols)
    assert int(seed_to[0, cols.t1]) == 3 and int(seed_to[-1, cols.t1]) == 1 and int(seed_to[-1, cols.t100]) == 0
    pred_to = _blank_ram(64, cols, N)
    pred_to[:, cols.t100] = 0
    pred_to[:16, cols.t1] = 1
    pred_to[16:, cols.t1] = 0
    pred_to[40:, cols.sub] = 11
    pred_to[40:, cols.tflag] = 1
    assert score_mechanic_probe(to_spec, pred_ram=pred_to, gt_ram=pred_to, seed_last_ram=seed_to[-1], cols=cols)["passed"] is True
    # Unrelated death while timer never reached 000 must fail
    pred_unrelated_die = _blank_ram(64, cols, N)
    pred_unrelated_die[10:, cols.sub] = 11
    assert score_mechanic_probe(to_spec, pred_ram=pred_unrelated_die, gt_ram=pred_to, seed_last_ram=seed_to[-1], cols=cols)["passed"] is False

    # 3) Full death cycle (must both enter sub==11 AND complete screen exit)
    dc_spec = {"probe_id": "dc0", "mechanic": "death_full_cycle", "episode": "e.npz", "rollout_start_frame": 100, "event_frame": 112, "initial_lives": 2}
    pred_dc = _blank_ram(260, cols, N)
    pred_dc[12:230, cols.sub] = 11
    pred_dc[230:, cols.omt] = 0
    pred_dc[230:, cols.lives] = 1
    assert score_mechanic_probe(dc_spec, pred_ram=pred_dc, gt_ram=pred_dc, seed_last_ram=seed[-1], cols=cols)["passed"] is True
    pred_stall = _blank_ram(260, cols, N)
    pred_stall[12:, cols.sub] = 11  # stalls forever in death!
    r_st = score_mechanic_probe(dc_spec, pred_ram=pred_stall, gt_ram=pred_dc, seed_last_ram=seed[-1], cols=cols)
    assert r_st["passed"] is False and r_st["details"]["stalled_mid_death"] is True

    # 4) Full pit death + scroll lock (must lock scroll until exit AND complete pit death)
    pf_spec = {"probe_id": "pf0", "mechanic": "pit_full_death_cf", "episode": "e.npz", "rollout_start_frame": 100, "event_frame": 108, "initial_lives": 2, "cf_start_offset": 8}
    pred_pf = _blank_ram(280, cols, N)
    pred_pf[8:, cols.pyh] = 2
    pred_pf[:, cols.scr_x] = 60
    pred_pf[250:, cols.sub] = 6
    pred_pf[252:, cols.omt] = 0
    pred_pf[252:, cols.scr_x] = 0  # screen reset AFTER exit must NOT trigger false scroll-drift failure!
    assert score_mechanic_probe(pf_spec, pred_ram=pred_pf, gt_ram=pred_pf, seed_last_ram=seed[-1], cols=cols, cf_right_ram=pred_pf, cf_left_ram=pred_pf)["passed"] is True
    pred_no_exit = pred_pf.copy()
    pred_no_exit[250:, cols.sub] = 8
    pred_no_exit[252:, cols.omt] = 3
    pred_no_exit[252:, cols.scr_x] = 60
    assert score_mechanic_probe(pf_spec, pred_ram=pred_no_exit, gt_ram=pred_pf, seed_last_ram=seed[-1], cols=cols, cf_right_ram=pred_no_exit, cf_left_ram=pred_no_exit)["passed"] is False

    # 5) Full flagpole cycle (slide 4 -> walk 5 -> level/world increment)
    fl_spec = {"probe_id": "fl0", "mechanic": "flagpole_full_cycle", "episode": "e.npz", "rollout_start_frame": 100, "event_frame": 112, "from_world": 0, "from_level": 0}
    pred_fl = _blank_ram(640, cols, N)
    pred_fl[12:80, cols.sub] = 4
    pred_fl[80:530, cols.sub] = 5
    pred_fl[530:, cols.level] = 1
    assert score_mechanic_probe(fl_spec, pred_ram=pred_fl, gt_ram=pred_fl, seed_last_ram=seed[-1], cols=cols)["passed"] is True
    pred_fl_stall = pred_fl.copy()
    pred_fl_stall[530:, cols.level] = 0
    assert score_mechanic_probe(fl_spec, pred_ram=pred_fl_stall, gt_ram=pred_fl, seed_last_ram=seed[-1], cols=cols)["passed"] is False

