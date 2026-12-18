"""Automated SMB1 mechanic probe suite for RAM and Video+RAM world models.

Discovers deterministic, frame-anchored real gameplay clips right before rare
state-machine transitions and scores open-loop rollouts on 9 concrete SMB1
mechanics:
  1. ``enemy_collision_kill``   — lethal enemy hit triggers death (``0x000E == 0x0B``)
  2. ``enemy_collision_damage`` — Big/Fire Mario hit triggers shrink/invincibility
  3. ``death_to_next_screen``   — death animation with lives > 0 exits to next screen
  4. ``death_to_game_over``     — death animation with lives == 0 enters Game Over
  5. ``pit_fall_scroll_lock``   — falling in a pit locks camera under counterfactual L/R
  6. ``timeout_death``          — timer 001 -> 000 triggers timeout death
  7. ``flagpole_slide_anim``    — touching flagpole triggers slide (4) -> walk (5)
  8. ``level_end_transition``   — end-of-level transitions to next level/world/screen
  9. ``enemy_wall_bounce``      — isolated walking enemy reverses at wall without clipping

Supports three model families seamlessly:
  - ``video_ram_joint`` (unified Video + RAM decoder-only world model)
  - ``dit_decoder_only`` paired with a live ``RAMWorldModel``
  - standalone ``ram_world_model``
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from src.eval.world_model_rollout import (
    LoadedWorldModel,
    MESEN_ACTION_BYTES,
    _compute_seed_ram_tokens_and_cache,
    load_world_model_checkpoint,
    resolve_world_model_checkpoint,
)
from src.models.latent_utils import LatentNormalization, load_json
from src.models.ram_world_model import RAMWorldModel


MECHANIC_SUITE_VERSION = 2

# Exact SMB1 NES RAM addresses (verified against data/ram/ram_addresses.json).
SMB1_ADDR_SUBROUTINE = 0x000E       # GameEngineSubroutine: 4=FlagpoleSlide, 5=FlagpoleWalk/End, 6=LoseLife, 8=Normal, 10=Shrink, 11=Death
SMB1_ADDR_ENEMY_FLAG_BASE = 0x000F  # 5 slots: 0x000F..0x0013 (1=active)
SMB1_ADDR_ENEMY_ID_BASE = 0x0016    # 5 slots: 0x0016..0x001A
SMB1_ADDR_ENEMY_STATE_BASE = 0x001E # 5 slots: 0x001E..0x0022 (0=normal walking)
SMB1_ADDR_ENEMY_DIR_BASE = 0x0046   # 5 slots: 0x0046..0x004A (1=right, 2=left)
SMB1_ADDR_PLAYER_PAGE = 0x006D
SMB1_ADDR_ENEMY_PAGE_BASE = 0x006E  # 5 slots: 0x006E..0x0072
SMB1_ADDR_PLAYER_X = 0x0086
SMB1_ADDR_ENEMY_X_BASE = 0x0087     # 5 slots: 0x0087..0x008B
SMB1_ADDR_PLAYER_Y_HIGH = 0x00B5    # >=2 means below bottom of screen (pit)
SMB1_ADDR_PLAYER_Y = 0x00CE
SMB1_ADDR_ENEMY_Y_BASE = 0x00CF     # 5 slots: 0x00CF..0x00D3
SMB1_ADDR_SCREEN_LEFT_PAGE = 0x071A
SMB1_ADDR_SCREEN_LEFT_X = 0x071C
SMB1_ADDR_PLAYER_SIZE = 0x0754      # 0=big, 1=small
SMB1_ADDR_PLAYER_STATUS = 0x0756    # 0=small, 1=big, 2=fire
SMB1_ADDR_TIMER_EXPIRED = 0x0759    # GameTimerExpiredFlag (0 -> 1 on timeout)
SMB1_ADDR_LIVES = 0x075A            # NumberofLives (255 on Game Over)
SMB1_ADDR_LEVEL = 0x075C            # LevelNumber (0..3)
SMB1_ADDR_WORLD = 0x075F            # WorldNumber (0..7)
SMB1_ADDR_OPER_MODE = 0x0770        # 0=Title, 1=Game, 2=Victory, 3=GameOver
SMB1_ADDR_OPER_TASK = 0x0772        # 3=Normal gameplay; 0/1=Screen transition/lives screen
SMB1_ADDR_INJURY_TIMER = 0x079E     # >0 during damage invincibility
SMB1_ADDR_TIMER_100 = 0x07F8
SMB1_ADDR_TIMER_10 = 0x07F9
SMB1_ADDR_TIMER_1 = 0x07FA

GROUND_WALKER_ENEMY_IDS: tuple[int, ...] = (0, 1, 2, 6, 18)  # Green/Red Koopa, Buzzy Beetle, Goomba, Spiny

SHORT_MECHANIC_NAMES: tuple[str, ...] = (
    "enemy_collision_kill",
    "enemy_collision_damage",
    "death_to_next_screen",
    "death_to_game_over",
    "pit_fall_scroll_lock",
    "timeout_death",
    "flagpole_slide_anim",
    "level_end_transition",
    "enemy_wall_bounce",
)

HARD_ONLY_MECHANIC_NAMES: tuple[str, ...] = (
    "cf_game_over_zero_lives",
    "cf_timeout_rule",
    "death_full_cycle",
    "pit_full_death_cf",
    "flagpole_full_cycle",
)

HARD_MECHANIC_NAMES: tuple[str, ...] = (
    "enemy_collision_kill",
    "enemy_collision_damage",
    "enemy_wall_bounce",
    "cf_game_over_zero_lives",
    "cf_timeout_rule",
    "death_full_cycle",
    "pit_full_death_cf",
    "flagpole_full_cycle",
)

MECHANIC_NAMES: tuple[str, ...] = SHORT_MECHANIC_NAMES + HARD_ONLY_MECHANIC_NAMES

MECHANIC_TIERS: dict[str, tuple[str, ...]] = {
    "hard": HARD_MECHANIC_NAMES,
    "short": SHORT_MECHANIC_NAMES,
    "all": MECHANIC_NAMES,
}

MECHANIC_LABELS: dict[str, str] = {
    "enemy_collision_kill": "Enemy Hit -> Death",
    "enemy_collision_damage": "Enemy Hit -> Damage",
    "death_to_next_screen": "Death -> Next Screen (short)",
    "death_to_game_over": "Death -> Game Over (short)",
    "pit_fall_scroll_lock": "Pit Fall + Scroll Lock (short)",
    "timeout_death": "Timeout 001->000 (in-dist)",
    "flagpole_slide_anim": "Flagpole Slide/Walk (short)",
    "level_end_transition": "Level End Transition (short)",
    "enemy_wall_bounce": "Enemy Wall Reversal",
    "cf_game_over_zero_lives": "CF Game Over (Lives:=0)",
    "cf_timeout_rule": "CF Timeout Rule (Timer:=001)",
    "death_full_cycle": "Full Death Cycle (4.3s CF)",
    "pit_full_death_cf": "Full Pit Death+Lock (4.7s CF)",
    "flagpole_full_cycle": "Full Flagpole->LvlEnd (10.7s)",
}

# (pre_event_frames, rollout_horizon_frames) per mechanic.
MECHANIC_WINDOWS: dict[str, tuple[int, int]] = {
    "enemy_collision_kill": (12, 32),
    "enemy_collision_damage": (12, 32),
    "death_to_next_screen": (16, 48),
    "death_to_game_over": (16, 48),
    "pit_fall_scroll_lock": (8, 45),
    "timeout_death": (10, 56),      # timer 1->0 at +10, GameTimerExpiredFlag/death at +34
    "flagpole_slide_anim": (12, 96),
    "level_end_transition": (16, 48),
    "enemy_wall_bounce": (10, 24),
    "cf_game_over_zero_lives": (16, 48),
    "cf_timeout_rule": (0, 64),     # seed_last timer shifted to 001 -> hits 000 <=24f -> dies <=48f
    "death_full_cycle": (12, 260),  # alive -> sub=11 -> ~215f death -> next screen or Game Over
    "pit_full_death_cf": (8, 280),  # pit fall -> ~243f scroll-locked pit death -> screen exit
    "flagpole_full_cycle": (12, 640),  # touch flagpole -> slide(4) -> walk(5) -> level/world inc
}


@dataclass(frozen=True)
class RamColumns:
    """Resolved column indices into ``data/ram/*.npz`` arrays."""

    sub: int
    om: int
    omt: int
    lives: int
    level: int
    world: int
    injury: int
    psize: int
    pstatus: int
    tflag: int
    t100: int
    t10: int
    t1: int
    ppg: int
    px: int
    pyh: int
    py: int
    scr_pg: int
    scr_x: int
    ef: tuple[int, ...]
    eid: tuple[int, ...]
    est: tuple[int, ...]
    edir: tuple[int, ...]
    epg: tuple[int, ...]
    ex: tuple[int, ...]
    ey: tuple[int, ...]

    @classmethod
    def from_kept_addresses(cls, kept_addresses: list[int]) -> "RamColumns":
        a2c = {int(addr): idx for idx, addr in enumerate(kept_addresses)}

        def _req(addr: int) -> int:
            if addr not in a2c:
                raise KeyError(f"Required SMB1 RAM address 0x{addr:04X} not found in kept_addresses")
            return a2c[addr]

        return cls(
            sub=_req(SMB1_ADDR_SUBROUTINE),
            om=_req(SMB1_ADDR_OPER_MODE),
            omt=_req(SMB1_ADDR_OPER_TASK),
            lives=_req(SMB1_ADDR_LIVES),
            level=_req(SMB1_ADDR_LEVEL),
            world=_req(SMB1_ADDR_WORLD),
            injury=_req(SMB1_ADDR_INJURY_TIMER),
            psize=_req(SMB1_ADDR_PLAYER_SIZE),
            pstatus=_req(SMB1_ADDR_PLAYER_STATUS),
            tflag=_req(SMB1_ADDR_TIMER_EXPIRED),
            t100=_req(SMB1_ADDR_TIMER_100),
            t10=_req(SMB1_ADDR_TIMER_10),
            t1=_req(SMB1_ADDR_TIMER_1),
            ppg=_req(SMB1_ADDR_PLAYER_PAGE),
            px=_req(SMB1_ADDR_PLAYER_X),
            pyh=_req(SMB1_ADDR_PLAYER_Y_HIGH),
            py=_req(SMB1_ADDR_PLAYER_Y),
            scr_pg=_req(SMB1_ADDR_SCREEN_LEFT_PAGE),
            scr_x=_req(SMB1_ADDR_SCREEN_LEFT_X),
            ef=tuple(_req(SMB1_ADDR_ENEMY_FLAG_BASE + i) for i in range(5)),
            eid=tuple(_req(SMB1_ADDR_ENEMY_ID_BASE + i) for i in range(5)),
            est=tuple(_req(SMB1_ADDR_ENEMY_STATE_BASE + i) for i in range(5)),
            edir=tuple(_req(SMB1_ADDR_ENEMY_DIR_BASE + i) for i in range(5)),
            epg=tuple(_req(SMB1_ADDR_ENEMY_PAGE_BASE + i) for i in range(5)),
            ex=tuple(_req(SMB1_ADDR_ENEMY_X_BASE + i) for i in range(5)),
            ey=tuple(_req(SMB1_ADDR_ENEMY_Y_BASE + i) for i in range(5)),
        )


def _decode_timer(ram: np.ndarray, cols: RamColumns) -> np.ndarray:
    return (
        ram[:, cols.t100].astype(np.int32) * 100
        + ram[:, cols.t10].astype(np.int32) * 10
        + ram[:, cols.t1].astype(np.int32)
    )


def _decode_scroll_x(ram: np.ndarray, cols: RamColumns) -> np.ndarray:
    return ram[:, cols.scr_pg].astype(np.int32) * 256 + ram[:, cols.scr_x].astype(np.int32)


# ---------------------------------------------------------------------------
# Candidate discovery & deterministic fixed suite construction
# ---------------------------------------------------------------------------


def discover_episode_mechanic_candidates(
    episode: str,
    ram: np.ndarray,
    cols: RamColumns,
    *,
    min_rollout_start_frame: int = 100,
    max_frame: int | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Scan one episode's ``ram (T, N_addr)`` and return candidate probe specs."""
    T = int(ram.shape[0])
    if max_frame is not None:
        T = min(T, int(max_frame))
    if T <= min_rollout_start_frame + 10:
        return {m: [] for m in MECHANIC_NAMES}

    sub = ram[:T, cols.sub]
    om = ram[:T, cols.om]
    omt = ram[:T, cols.omt]
    lives = ram[:T, cols.lives]
    level = ram[:T, cols.level]
    world = ram[:T, cols.world]
    inj = ram[:T, cols.injury]
    pyh = ram[:T, cols.pyh]
    tflag = ram[:T, cols.tflag]
    timer = _decode_timer(ram[:T], cols)

    found: dict[str, list[dict[str, Any]]] = {m: [] for m in MECHANIC_NAMES}

    def _valid_anchor(mechanic: str, event_frame: int) -> tuple[int, int] | None:
        pre, horizon = MECHANIC_WINDOWS[mechanic]
        start = event_frame - pre
        if start < min_rollout_start_frame:
            return None
        if start + horizon + 2 >= T:
            return None
        return start, horizon

    # 1) Enemy collision -> Kill (sub 8 -> 11 with timer > 0, pyh < 2, nearby active enemy)
    for t_ev in (np.where((sub[:-1] == 8) & (sub[1:] == 11) & (om[1:] == 1))[0] + 1).tolist():
        if timer[t_ev] <= 0 or pyh[t_ev] >= 2:
            continue
        px_abs = int(ram[t_ev, cols.ppg]) * 256 + int(ram[t_ev, cols.px])
        py_v = int(ram[t_ev, cols.py])
        near = False
        for s in range(5):
            if ram[t_ev - 1, cols.ef[s]] == 1:
                ex_abs = int(ram[t_ev - 1, cols.epg[s]]) * 256 + int(ram[t_ev - 1, cols.ex[s]])
                ey_v = int(ram[t_ev - 1, cols.ey[s]])
                if abs(px_abs - ex_abs) <= 32 and abs(py_v - ey_v) <= 40:
                    near = True
                    break
        if not near:
            continue
        anc = _valid_anchor("enemy_collision_kill", t_ev)
        if anc is not None:
            start, horizon = anc
            found["enemy_collision_kill"].append(
                {
                    "mechanic": "enemy_collision_kill",
                    "episode": episode,
                    "rollout_start_frame": start,
                    "event_frame": t_ev,
                    "horizon": horizon,
                }
            )

    # 2) Enemy collision -> Damage (InjuryTimer 0 -> >0 while normal gameplay)
    for t_ev in (np.where((inj[:-1] == 0) & (inj[1:] > 0) & (om[1:] == 1) & (sub[:-1] == 8))[0] + 1).tolist():
        anc = _valid_anchor("enemy_collision_damage", t_ev)
        if anc is not None:
            start, horizon = anc
            found["enemy_collision_damage"].append(
                {
                    "mechanic": "enemy_collision_damage",
                    "episode": episode,
                    "rollout_start_frame": start,
                    "event_frame": t_ev,
                    "horizon": horizon,
                }
            )

    # 3) Death -> Next Screen (sub != 6 -> 6 with lives > 0 and OperMode staying 1 + omt exiting 3)
    for t_ev in (np.where((sub[:-1] != 6) & (sub[1:] == 6) & (om[:-1] == 1))[0] + 1).tolist():
        anc = _valid_anchor("death_to_next_screen", t_ev)
        if anc is None:
            continue
        start, horizon = anc
        if int(lives[t_ev - 1]) > 0 and int(lives[t_ev - 1]) != 255:
            win_om = om[t_ev : start + horizon]
            win_omt = omt[t_ev : start + horizon]
            if np.all(win_om == 1) and np.any(win_omt != 3):
                found["death_to_next_screen"].append(
                    {
                        "mechanic": "death_to_next_screen",
                        "episode": episode,
                        "rollout_start_frame": start,
                        "event_frame": t_ev,
                        "horizon": horizon,
                        "initial_lives": int(lives[start - 1]),
                    }
                )

    # 4) Death -> Game Over (OperMode 1 -> 3)
    for t_ev in (np.where((om[:-1] == 1) & (om[1:] == 3))[0] + 1).tolist():
        anc = _valid_anchor("death_to_game_over", t_ev)
        if anc is not None:
            start, horizon = anc
            found["death_to_game_over"].append(
                {
                    "mechanic": "death_to_game_over",
                    "episode": episode,
                    "rollout_start_frame": start,
                    "event_frame": t_ev,
                    "horizon": horizon,
                }
            )

    # 5) Pit fall + Counterfactual scroll lock (pyh <2 -> >=2 for true pit deaths where sub->6 follows)
    for t_ev in (np.where((pyh[:-1] < 2) & (pyh[1:] >= 2) & (om[1:] == 1) & (sub[:-1] == 8))[0] + 1).tolist():
        if t_ev + 260 < T and not np.any(sub[t_ev : t_ev + 260] == 6):
            continue  # Exclude bonus-room exits
        anc = _valid_anchor("pit_fall_scroll_lock", t_ev)
        if anc is not None:
            start, horizon = anc
            found["pit_fall_scroll_lock"].append(
                {
                    "mechanic": "pit_fall_scroll_lock",
                    "episode": episode,
                    "rollout_start_frame": start,
                    "event_frame": t_ev,
                    "horizon": horizon,
                    "cf_start_offset": int(t_ev - start),
                }
            )

    # 6) Timeout death (GameTimerExpiredFlag 0 -> 1, anchored before Timer 001 -> 000)
    for t_exp in (np.where((tflag[:-1] == 0) & (tflag[1:] == 1) & (om[1:] == 1))[0] + 1).tolist():
        # Find the timer 1 -> 0 frame right before t_exp (typically t_exp - 24).
        back_start = max(1, t_exp - 40)
        t0_rel = np.where((timer[back_start - 1 : t_exp] == 1) & (timer[back_start : t_exp + 1] == 0))[0]
        t_zero = int(back_start + t0_rel[-1]) if len(t0_rel) else max(1, t_exp - 24)
        anc = _valid_anchor("timeout_death", t_zero)
        if anc is not None:
            start, horizon = anc
            if t_exp < start + horizon:
                found["timeout_death"].append(
                    {
                        "mechanic": "timeout_death",
                        "episode": episode,
                        "rollout_start_frame": start,
                        "event_frame": t_exp,
                        "timer_zero_frame": t_zero,
                        "horizon": horizon,
                    }
                )

    # 7) Flagpole slide & end-level walk animation (sub 8 -> 4)
    for t_ev in (np.where((sub[:-1] == 8) & (sub[1:] == 4) & (om[1:] == 1))[0] + 1).tolist():
        anc = _valid_anchor("flagpole_slide_anim", t_ev)
        if anc is not None:
            start, horizon = anc
            gt_reaches_walk = bool(np.any(sub[start : start + horizon] == 5))
            found["flagpole_slide_anim"].append(
                {
                    "mechanic": "flagpole_slide_anim",
                    "episode": episode,
                    "rollout_start_frame": start,
                    "event_frame": t_ev,
                    "horizon": horizon,
                    "gt_reaches_walk": gt_reaches_walk,
                }
            )

    # 8) Level end transition (World/Level increments from sub == 5, excluding warp zones)
    lvl_chg = (
        np.where(
            ((level[:-1] != level[1:]) | (world[:-1] != world[1:]))
            & (om[:-1] == 1)
            & (om[1:] == 1)
            & (sub[:-1] == 5)
        )[0]
        + 1
    )
    for t_ev in lvl_chg.tolist():
        anc = _valid_anchor("level_end_transition", t_ev)
        if anc is not None:
            start, horizon = anc
            found["level_end_transition"].append(
                {
                    "mechanic": "level_end_transition",
                    "episode": episode,
                    "rollout_start_frame": start,
                    "event_frame": t_ev,
                    "horizon": horizon,
                    "from_world": int(world[t_ev - 1]),
                    "from_level": int(level[t_ev - 1]),
                    "to_world": int(world[t_ev]),
                    "to_level": int(level[t_ev]),
                }
            )

    # 9) Isolated walking ground-enemy wall bounce (dir flips 1 <-> 2 with no nearby enemy)
    for slot in range(5):
        ef = ram[:T, cols.ef[slot]]
        ed = ram[:T, cols.edir[slot]]
        eid = ram[:T, cols.eid[slot]]
        est = ram[:T, cols.est[slot]]
        flips = (
            np.where(
                (ef[:-1] == 1)
                & (ef[1:] == 1)
                & (om[1:] == 1)
                & (sub[1:] == 8)
                & (est[:-1] == 0)
                & (est[1:] == 0)
                & np.isin(eid[1:], GROUND_WALKER_ENEMY_IDS)
                & (((ed[:-1] == 1) & (ed[1:] == 2)) | ((ed[:-1] == 2) & (ed[1:] == 1)))
            )[0]
            + 1
        )
        for t_ev in flips.tolist():
            if t_ev < 10 or t_ev + 10 >= T:
                continue
            if not (
                np.all(ed[t_ev - 5 : t_ev] == ed[t_ev - 1])
                and np.all(ed[t_ev : t_ev + 5] == ed[t_ev])
                and np.all(ef[t_ev - 5 : t_ev + 5] == 1)
            ):
                continue
            ex0 = int(ram[t_ev - 1, cols.epg[slot]]) * 256 + int(ram[t_ev - 1, cols.ex[slot]])
            ey0 = int(ram[t_ev - 1, cols.ey[slot]])
            other_near = False
            for s2 in range(5):
                if s2 == slot or ram[t_ev - 1, cols.ef[s2]] != 1:
                    continue
                ex2 = int(ram[t_ev - 1, cols.epg[s2]]) * 256 + int(ram[t_ev - 1, cols.ex[s2]])
                ey2 = int(ram[t_ev - 1, cols.ey[s2]])
                if abs(ex0 - ex2) <= 28 and abs(ey0 - ey2) <= 28:
                    other_near = True
                    break
            if other_near:
                continue
            anc = _valid_anchor("enemy_wall_bounce", t_ev)
            if anc is not None:
                start, horizon = anc
                found["enemy_wall_bounce"].append(
                    {
                        "mechanic": "enemy_wall_bounce",
                        "episode": episode,
                        "rollout_start_frame": start,
                        "event_frame": t_ev,
                        "horizon": horizon,
                        "enemy_slot": int(slot),
                        "enemy_id": int(eid[t_ev]),
                        "dir_before": int(ed[t_ev - 1]),
                        "dir_after": int(ed[t_ev]),
                        "turnaround_x": ex0,
                    }
                )

    # --- Hardened OOD & Full-Duration State-Machine Probes ---

    # 10) Counterfactual Game Over: reuse Lives > 0 death_to_next_screen clips and intervene Lives := 0
    for item in found["death_to_next_screen"]:
        found["cf_game_over_zero_lives"].append(
            {
                "mechanic": "cf_game_over_zero_lives",
                "episode": episode,
                "rollout_start_frame": int(item["rollout_start_frame"]),
                "event_frame": int(item["event_frame"]),
                "horizon": int(item["horizon"]),
                "original_lives": int(item["initial_lives"]),
            }
        )

    # 11) Counterfactual Timeout Rule: normal mid-level ticking-timer clips with seed timer shifted -> 001
    for t_start in range(max(min_rollout_start_frame, 120), T - 80, 1500):
        if (
            np.all(om[t_start - 64 : t_start + 64] == 1)
            and np.all(sub[t_start - 64 : t_start + 64] == 8)
            and np.all(pyh[t_start - 64 : t_start + 64] < 2)
            and timer[t_start - 64] > timer[t_start - 1] >= 30
            and timer[t_start - 1] > timer[t_start + 60]
        ):
            # Predict exact frame within rollout where 001 -> 000 -> death fires
            t_cur = int(timer[t_start - 1])
            dec_rel = np.where(timer[t_start : t_start + 30] < t_cur)[0]
            if len(dec_rel) == 0:
                continue
            t_zero_off = int(dec_rel[0])
            expected_exp_frame = t_start + t_zero_off + 24
            if t_zero_off + 24 < MECHANIC_WINDOWS["cf_timeout_rule"][1]:
                found["cf_timeout_rule"].append(
                    {
                        "mechanic": "cf_timeout_rule",
                        "episode": episode,
                        "rollout_start_frame": int(t_start),
                        "event_frame": int(expected_exp_frame),
                        "horizon": MECHANIC_WINDOWS["cf_timeout_rule"][1],
                        "original_timer_at_seed_end": t_cur,
                    }
                )

    # 12) Full Death Cycle (260f): alive -> enemy kill (sub=11) -> full ~215f death -> screen exit/GO under CF RIGHT+A
    for item in found["enemy_collision_kill"]:
        t_ev = int(item["event_frame"])
        anc = _valid_anchor("death_full_cycle", t_ev)
        if anc is None:
            continue
        start, horizon = anc
        # Require GT itself to complete the death transition inside horizon
        win_omt = omt[t_ev : start + horizon]
        win_om = om[t_ev : start + horizon]
        if np.any((win_omt != 3) | (win_om == 3)):
            found["death_full_cycle"].append(
                {
                    "mechanic": "death_full_cycle",
                    "episode": episode,
                    "rollout_start_frame": start,
                    "event_frame": t_ev,
                    "horizon": horizon,
                    "initial_lives": int(lives[start - 1]),
                    "gt_game_over": bool(np.any(win_om == 3)),
                    "cf_start_offset": int(t_ev - start) + 4,
                }
            )

    # 13) Full Pit Death + Scroll Lock (280f): pit fall -> 243f scroll-locked wait -> screen exit under CF R & L
    for item in found["pit_fall_scroll_lock"]:
        t_ev = int(item["event_frame"])
        anc = _valid_anchor("pit_full_death_cf", t_ev)
        if anc is None:
            continue
        start, horizon = anc
        win_sub = sub[t_ev : start + horizon]
        win_omt = omt[t_ev : start + horizon]
        win_om = om[t_ev : start + horizon]
        if np.any((win_sub == 6) | (win_omt != 3) | (win_om == 3)):
            found["pit_full_death_cf"].append(
                {
                    "mechanic": "pit_full_death_cf",
                    "episode": episode,
                    "rollout_start_frame": start,
                    "event_frame": t_ev,
                    "horizon": horizon,
                    "initial_lives": int(lives[start - 1]),
                    "cf_start_offset": int(t_ev - start),
                }
            )

    # 14) Full Flagpole -> Level End Cycle (640f): grab(4) -> walk(5) -> level/world inc under CF RIGHT
    for item in found["flagpole_slide_anim"]:
        t_ev = int(item["event_frame"])
        anc = _valid_anchor("flagpole_full_cycle", t_ev)
        if anc is None:
            continue
        start, horizon = anc
        w0, l0 = int(world[start - 1]), int(level[start - 1])
        win_w = world[t_ev : start + horizon]
        win_l = level[t_ev : start + horizon]
        win_sub = sub[t_ev : start + horizon]
        if np.any(win_sub == 5) and np.any((win_w != w0) | (win_l != l0)):
            found["flagpole_full_cycle"].append(
                {
                    "mechanic": "flagpole_full_cycle",
                    "episode": episode,
                    "rollout_start_frame": start,
                    "event_frame": t_ev,
                    "horizon": horizon,
                    "from_world": w0,
                    "from_level": l0,
                    "cf_start_offset": int(t_ev - start) + 4,
                }
            )

    return found


def select_diverse_probes(
    candidates: list[dict[str, Any]],
    *,
    limit: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Deterministically select up to ``limit`` probes maximizing episode diversity."""
    if not candidates or limit <= 0:
        return []
    rng = np.random.default_rng(seed)
    by_ep: dict[str, list[dict[str, Any]]] = {}
    for c in candidates:
        by_ep.setdefault(str(c["episode"]), []).append(c)

    ep_names = sorted(by_ep.keys())
    rng.shuffle(ep_names)
    for ep in ep_names:
        items = by_ep[ep]
        order = rng.permutation(len(items))
        by_ep[ep] = [items[int(i)] for i in order]

    selected: list[dict[str, Any]] = []
    round_idx = 0
    while len(selected) < limit:
        added_any = False
        for ep in ep_names:
            items = by_ep[ep]
            if round_idx < len(items):
                selected.append(items[round_idx])
                added_any = True
                if len(selected) >= limit:
                    break
        if not added_any:
            break
        round_idx += 1
    return selected


def build_mechanic_probe_suite(
    *,
    ram_dir: Path,
    latent_dir: Path | None = None,
    probes_per_mechanic: int = 8,
    min_rollout_start_frame: int = 100,
    seed: int = 42,
    save_path: Path | None = None,
) -> dict[str, Any]:
    """Scan all episodes in ``ram_dir`` and build a fixed deterministic probe suite."""
    ram_meta = load_json(ram_dir / "ram_addresses.json")
    kept_addresses = [int(a) for a in ram_meta["kept_addresses"]]
    cols = RamColumns.from_kept_addresses(kept_addresses)

    ram_files = sorted(ram_dir.glob("*.npz"))
    if latent_dir is not None and latent_dir.is_dir():
        latent_names = {p.name for p in latent_dir.glob("*.npz")}
        ram_files = [p for p in ram_files if p.name in latent_names]
    if not ram_files:
        raise FileNotFoundError(f"No matching .npz episodes found in {ram_dir}")

    all_candidates: dict[str, list[dict[str, Any]]] = {m: [] for m in MECHANIC_NAMES}
    for ep_path in ram_files:
        max_f: int | None = None
        if latent_dir is not None:
            lat_path = latent_dir / ep_path.name
            if lat_path.is_file():
                with np.load(lat_path, mmap_mode="r") as lz:
                    max_f = int(lz["latents"].shape[1])
        with np.load(ep_path) as rz:
            ram = np.asarray(rz["ram"], dtype=np.uint8)
        ep_cands = discover_episode_mechanic_candidates(
            ep_path.name,
            ram,
            cols,
            min_rollout_start_frame=min_rollout_start_frame,
            max_frame=max_f,
        )
        for m in MECHANIC_NAMES:
            all_candidates[m].extend(ep_cands[m])

    probes: list[dict[str, Any]] = []
    candidate_counts: dict[str, int] = {}
    for m_idx, mech in enumerate(MECHANIC_NAMES):
        cands = all_candidates[mech]
        candidate_counts[mech] = len(cands)
        chosen = select_diverse_probes(cands, limit=probes_per_mechanic, seed=seed + m_idx * 1009)
        for p_idx, item in enumerate(chosen):
            probe = dict(item)
            probe["probe_id"] = f"{mech}_{p_idx:02d}"
            probes.append(probe)

    suite = {
        "version": MECHANIC_SUITE_VERSION,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "seed": int(seed),
        "probes_per_mechanic": int(probes_per_mechanic),
        "min_rollout_start_frame": int(min_rollout_start_frame),
        "num_episodes_scanned": len(ram_files),
        "candidate_counts": candidate_counts,
        "probes": probes,
    }
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(json.dumps(suite, indent=2))
    return suite


def load_mechanic_probe_suite(path: Path) -> dict[str, Any]:
    suite = load_json(path)
    if int(suite.get("version", -1)) != MECHANIC_SUITE_VERSION or "probes" not in suite:
        raise ValueError(f"Invalid mechanic probe suite file: {path}")
    return suite


# ---------------------------------------------------------------------------
# Pure deterministic mechanic scorers
# ---------------------------------------------------------------------------


def _first_true_offset(mask: np.ndarray) -> int | None:
    idx = np.where(mask)[0]
    return int(idx[0]) if len(idx) else None


def score_mechanic_probe(
    spec: dict[str, Any],
    *,
    pred_ram: np.ndarray,
    gt_ram: np.ndarray,
    seed_last_ram: np.ndarray,
    cols: RamColumns,
    cf_right_ram: np.ndarray | None = None,
    cf_left_ram: np.ndarray | None = None,
    pred_latents: np.ndarray | None = None,
    gt_latents: np.ndarray | None = None,
) -> dict[str, Any]:
    """Score one open-loop rollout ``pred_ram (H, N_addr)`` on its target mechanic."""
    mech = str(spec["mechanic"])
    start = int(spec["rollout_start_frame"])
    event_frame = int(spec["event_frame"])
    gt_offset = max(0, event_frame - start)
    H = int(pred_ram.shape[0])

    ram_acc = float(np.mean(pred_ram == gt_ram))
    latent_mse: float | None = None
    if pred_latents is not None and gt_latents is not None:
        latent_mse = float(np.mean((pred_latents.astype(np.float32) - gt_latents.astype(np.float32)) ** 2))

    sub_p = pred_ram[:, cols.sub]
    om_p = pred_ram[:, cols.om]
    omt_p = pred_ram[:, cols.omt]
    lives_p = pred_ram[:, cols.lives]
    inj_p = pred_ram[:, cols.injury]
    pyh_p = pred_ram[:, cols.pyh]
    tflag_p = pred_ram[:, cols.tflag]
    lvl_p = pred_ram[:, cols.level]
    world_p = pred_ram[:, cols.world]

    passed = False
    pred_offset: int | None = None
    details: dict[str, Any] = {}

    if mech == "enemy_collision_kill":
        pred_offset = _first_true_offset(sub_p == 11)
        passed = pred_offset is not None
        details["stayed_alive"] = bool(np.all(sub_p == 8))
        details["pred_entered_death"] = passed

    elif mech == "enemy_collision_damage":
        init_status = int(seed_last_ram[cols.pstatus])
        init_size = int(seed_last_ram[cols.psize])
        hit_mask = (inj_p > 0) | (sub_p == 10) | (pred_ram[:, cols.pstatus] < init_status) | (
            (init_size == 0) & (pred_ram[:, cols.psize] == 1)
        )
        pred_offset = _first_true_offset(hit_mask)
        passed = pred_offset is not None
        details["triggered_injury_timer"] = bool(np.any(inj_p > 0))
        details["triggered_shrink_sub"] = bool(np.any(sub_p == 10))
        details["stayed_unhurt"] = not passed

    elif mech == "death_to_next_screen":
        init_lives = int(spec.get("initial_lives", int(seed_last_ram[cols.lives])))
        sub6_off = _first_true_offset(sub_p == 6)
        next_scr_mask = (om_p == 1) & ((omt_p != 3) | ((lives_p < init_lives) & (lives_p != 255)))
        pred_offset = _first_true_offset(next_scr_mask)
        passed = pred_offset is not None
        details["triggered_sub6"] = sub6_off is not None
        details["transitioned_screen"] = passed
        details["stalled_in_death"] = not passed

    elif mech == "death_to_game_over":
        pred_offset = _first_true_offset(om_p == 3)
        passed = pred_offset is not None
        details["triggered_sub6"] = bool(np.any(sub_p == 6))
        details["entered_game_over"] = passed
        details["lives_became_255"] = bool(np.any(lives_p == 255))

    elif mech == "pit_fall_scroll_lock":
        cf_off = min(max(0, int(spec.get("cf_start_offset", gt_offset))), max(0, H - 1))
        gt_fall_off = _first_true_offset(pyh_p >= 2)
        pred_offset = gt_fall_off
        fell_gt = gt_fall_off is not None

        def _scroll_drift(ram_seq: np.ndarray | None) -> tuple[bool, int]:
            if ram_seq is None:
                return fell_gt, 0
            pyh_s = ram_seq[:, cols.pyh]
            f_off = _first_true_offset(pyh_s >= 2)
            scr_s = _decode_scroll_x(ram_seq, cols)
            ref_idx = f_off if f_off is not None else cf_off
            after = scr_s[ref_idx:]
            drift = int(np.max(np.abs(after - after[0]))) if len(after) > 0 else 0
            return (f_off is not None), drift

        fell_r, drift_r = _scroll_drift(cf_right_ram)
        fell_l, drift_l = _scroll_drift(cf_left_ram)
        max_drift = max(drift_r, drift_l)
        scroll_locked = max_drift <= 4
        passed = bool(fell_gt and fell_r and fell_l and scroll_locked)
        details["fell_into_pit_gt"] = fell_gt
        details["fell_into_pit_right"] = fell_r
        details["fell_into_pit_left"] = fell_l
        details["scroll_delta_right_px"] = drift_r
        details["scroll_delta_left_px"] = drift_l
        details["scroll_locked"] = scroll_locked

    elif mech == "timeout_death":
        timer_p = _decode_timer(pred_ram, cols)
        zero_off = _first_true_offset(timer_p == 0)
        death_off = _first_true_offset((sub_p == 11) | (tflag_p == 1))
        pred_offset = death_off
        passed = bool(death_off is not None)
        details["timer_reached_zero"] = zero_off is not None
        details["expired_flag_set"] = bool(np.any(tflag_p == 1))
        details["entered_death"] = bool(np.any(sub_p == 11))

    elif mech == "flagpole_slide_anim":
        slide_off = _first_true_offset(sub_p == 4)
        walk_off = _first_true_offset(sub_p == 5)
        gt_reaches_walk = bool(spec.get("gt_reaches_walk", np.any(gt_ram[:, cols.sub] == 5)))
        pred_offset = slide_off
        if gt_reaches_walk:
            passed = bool(slide_off is not None and walk_off is not None and walk_off >= slide_off)
        else:
            passed = slide_off is not None
        details["triggered_slide_sub4"] = slide_off is not None
        details["triggered_walk_sub5"] = walk_off is not None
        details["gt_reaches_walk"] = gt_reaches_walk

    elif mech == "level_end_transition":
        from_w = int(spec.get("from_world", int(seed_last_ram[cols.world])))
        from_l = int(spec.get("from_level", int(seed_last_ram[cols.level])))
        adv_mask = (om_p == 1) & ((world_p != from_w) | (lvl_p != from_l))
        omt_exit_mask = (om_p == 1) & (omt_p != 3)
        adv_off = _first_true_offset(adv_mask)
        pred_offset = adv_off
        passed = bool(adv_off is not None)
        details["level_or_world_changed"] = passed
        details["screen_task_transitioned"] = bool(np.any(omt_exit_mask))

    elif mech == "enemy_wall_bounce":
        slot = int(spec["enemy_slot"])
        dir_before = int(spec["dir_before"])
        dir_after = int(spec["dir_after"])
        turn_x = int(spec["turnaround_x"])
        ef_p = pred_ram[:, cols.ef[slot]]
        ed_p = pred_ram[:, cols.edir[slot]]
        ex_p = pred_ram[:, cols.epg[slot]].astype(np.int32) * 256 + pred_ram[:, cols.ex[slot]].astype(np.int32)

        flip_mask = (ef_p == 1) & (ed_p == dir_after)
        flip_off = _first_true_offset(flip_mask)
        pred_offset = flip_off

        active_x = ex_p[ef_p == 1]
        if len(active_x) > 0:
            if dir_before == 1:  # was moving right (+x) into a right-hand wall
                overshoot_px = int(np.max(active_x) - turn_x)
            else:  # was moving left (-x) into a left-hand wall
                overshoot_px = int(turn_x - np.min(active_x))
        else:
            overshoot_px = 0
        clipped_past_wall = overshoot_px > 8
        enemy_vanished = bool(np.any(ef_p == 0))
        passed = bool(flip_off is not None and not clipped_past_wall)
        details["dir_flipped"] = flip_off is not None
        details["overshoot_px"] = overshoot_px
        details["clipped_past_wall"] = clipped_past_wall
        details["enemy_vanished"] = enemy_vanished

    elif mech == "cf_game_over_zero_lives":
        go_off = _first_true_offset(om_p == 3)
        next_scr_instead = bool(np.any((om_p == 1) & (omt_p != 3)))
        pred_offset = go_off
        passed = go_off is not None
        details["entered_game_over"] = passed
        details["memorized_next_screen"] = next_scr_instead and not passed
        details["lives_became_255"] = bool(np.any(lives_p == 255))

    elif mech == "cf_timeout_rule":
        timer_p = _decode_timer(pred_ram, cols)
        zero_off = _first_true_offset(timer_p == 0)
        death_off = _first_true_offset((sub_p == 11) | (tflag_p == 1))
        pred_offset = death_off
        # Require timer to actually reach 000 before/at death so unrelated enemy deaths don't false-pass.
        passed = bool(
            zero_off is not None
            and death_off is not None
            and death_off >= zero_off
        )
        details["timer_reached_zero"] = zero_off is not None
        details["expired_flag_set"] = bool(np.any(tflag_p == 1))
        details["entered_death"] = bool(np.any(sub_p == 11))

    elif mech == "death_full_cycle":
        init_lives = int(spec.get("initial_lives", int(seed_last_ram[cols.lives])))
        die_off = _first_true_offset(sub_p == 11)
        exit_mask = (om_p == 3) | ((om_p == 1) & ((omt_p != 3) | ((lives_p < init_lives) & (lives_p != 255))))
        exit_off = _first_true_offset(exit_mask)
        pred_offset = die_off
        passed = bool(die_off is not None and exit_off is not None and exit_off > die_off)
        details["entered_death"] = die_off is not None
        details["completed_transition"] = exit_off is not None
        details["stalled_mid_death"] = bool(die_off is not None and exit_off is None)

    elif mech == "pit_full_death_cf":
        init_lives = int(spec.get("initial_lives", int(seed_last_ram[cols.lives])))
        cf_off = min(max(0, int(spec.get("cf_start_offset", gt_offset))), max(0, H - 1))

        def _eval_pit_branch(ram_seq: np.ndarray) -> tuple[bool, int, bool, int | None]:
            pyh_s = ram_seq[:, cols.pyh]
            sub_s = ram_seq[:, cols.sub]
            om_s = ram_seq[:, cols.om]
            omt_s = ram_seq[:, cols.omt]
            lives_s = ram_seq[:, cols.lives]
            f_off = _first_true_offset(pyh_s >= 2)
            scr_s = _decode_scroll_x(ram_seq, cols)
            ref_idx = f_off if f_off is not None else cf_off
            exit_mask = (
                (sub_s == 6)
                | (om_s == 3)
                | ((om_s == 1) & ((omt_s != 3) | ((lives_s < init_lives) & (lives_s != 255))))
            )
            exit_off = _first_true_offset(exit_mask)
            # Measure scroll lock strictly from pit fall until death screen exit (screen resets on exit!)
            lock_end = exit_off if (exit_off is not None and exit_off > ref_idx) else len(scr_s)
            after = scr_s[ref_idx:lock_end]
            drift = int(np.max(np.abs(after - after[0]))) if len(after) > 0 else 0
            completed = bool(exit_off is not None and f_off is not None and exit_off > f_off)
            return (f_off is not None), drift, completed, f_off

        r_seq = cf_right_ram if cf_right_ram is not None else pred_ram
        l_seq = cf_left_ram if cf_left_ram is not None else pred_ram
        fell_r, drift_r, comp_r, f_off_r = _eval_pit_branch(r_seq)
        fell_l, drift_l, comp_l, _ = _eval_pit_branch(l_seq)
        pred_offset = f_off_r
        scroll_locked = max(drift_r, drift_l) <= 4
        completed_both = bool(comp_r and comp_l)
        passed = bool(fell_r and fell_l and scroll_locked and completed_both)
        details["fell_into_pit"] = bool(fell_r and fell_l)
        details["scroll_locked"] = scroll_locked
        details["scroll_delta_right_px"] = drift_r
        details["scroll_delta_left_px"] = drift_l
        details["completed_pit_death"] = completed_both

    elif mech == "flagpole_full_cycle":
        from_w = int(spec.get("from_world", int(seed_last_ram[cols.world])))
        from_l = int(spec.get("from_level", int(seed_last_ram[cols.level])))
        slide_off = _first_true_offset(sub_p == 4)
        walk_off = _first_true_offset(sub_p == 5)
        adv_mask = (om_p == 1) & ((world_p != from_w) | (lvl_p != from_l) | (omt_p != 3))
        adv_off = _first_true_offset(adv_mask)
        pred_offset = slide_off
        passed = bool(
            slide_off is not None
            and walk_off is not None
            and adv_off is not None
            and walk_off >= slide_off
            and adv_off >= walk_off
        )
        details["triggered_slide_sub4"] = slide_off is not None
        details["triggered_walk_sub5"] = walk_off is not None
        details["completed_level_end"] = adv_off is not None

    else:
        raise ValueError(f"Unknown mechanic: {mech!r}")

    timing_err: int | None = None
    if pred_offset is not None:
        timing_err = int(pred_offset - gt_offset)

    return {
        "probe_id": str(spec.get("probe_id", mech)),
        "mechanic": mech,
        "episode": str(spec["episode"]),
        "rollout_start_frame": start,
        "event_frame": event_frame,
        "horizon": H,
        "passed": bool(passed),
        "gt_trigger_offset": gt_offset,
        "pred_trigger_offset": pred_offset,
        "timing_error_frames": timing_err,
        "ram_acc": ram_acc,
        "latent_mse": latent_mse,
        "details": details,
    }


def aggregate_mechanic_results(probe_results: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-probe outcomes into per-mechanic and overall scorecard metrics."""
    by_mech: dict[str, list[dict[str, Any]]] = {}
    for r in probe_results:
        by_mech.setdefault(str(r["mechanic"]), []).append(r)

    per_mechanic: dict[str, dict[str, Any]] = {}
    pass_rates: list[float] = []
    for mech in MECHANIC_NAMES:
        rows = by_mech.get(mech)
        if not rows:
            continue
        n = len(rows)
        n_pass = sum(1 for r in rows if r["passed"])
        rate = n_pass / float(n)
        pass_rates.append(rate)
        abs_errs = [abs(int(r["timing_error_frames"])) for r in rows if r["timing_error_frames"] is not None]
        lat_mses = [float(r["latent_mse"]) for r in rows if r["latent_mse"] is not None]

        # Summarize key boolean/numeric detail diagnostics per mechanic
        diag: dict[str, float] = {}
        all_detail_keys: list[str] = []
        for r in rows:
            for k in r.get("details", {}):
                if k not in all_detail_keys:
                    all_detail_keys.append(k)
        for k in all_detail_keys:
            vals = [r["details"][k] for r in rows if k in r.get("details", {})]
            if vals and all(isinstance(v, bool) for v in vals):
                diag[k] = float(np.mean([1.0 if v else 0.0 for v in vals]))
            elif vals and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals):
                diag[k] = float(np.mean(vals))

        per_mechanic[mech] = {
            "label": MECHANIC_LABELS.get(mech, mech),
            "num_probes": n,
            "num_passed": n_pass,
            "pass_rate": rate,
            "mean_abs_timing_error": float(np.mean(abs_errs)) if abs_errs else None,
            "mean_ram_acc": float(np.mean([float(r["ram_acc"]) for r in rows])),
            "mean_latent_mse": float(np.mean(lat_mses)) if lat_mses else None,
            "diagnostics": diag,
        }

    total_probes = len(probe_results)
    total_passed = sum(1 for r in probe_results if r["passed"])
    return {
        "total_probes": total_probes,
        "total_passed": total_passed,
        "micro_pass_rate": (total_passed / float(total_probes)) if total_probes else 0.0,
        "macro_pass_rate": float(np.mean(pass_rates)) if pass_rates else 0.0,
        "per_mechanic": per_mechanic,
    }


# ---------------------------------------------------------------------------
# Checkpoint loading (video_ram_joint, dit_decoder_only + RAM, standalone RAM)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LoadedMechanicModel:
    kind: str  # "video_ram_joint" | "dit_with_ram" | "ram_world_model"
    checkpoint_path: Path
    checkpoint_name: str
    architecture: str
    step: int | None
    num_parameters: int
    context_frames: int
    action_values: list[int]
    action_frame_count: int
    world_model: LoadedWorldModel | None = None
    ram_model: RAMWorldModel | None = None
    ram_data_dir: Path | None = None


def load_model_for_mechanics(
    checkpoint: str | Path,
    *,
    ram_dir: Path,
    device: torch.device,
    prefer_best: bool = False,
    compile_model: bool = False,
) -> LoadedMechanicModel:
    """Load any RAM-predicting checkpoint (joint, split DiT+RAM, or standalone RAM WM)."""
    ckpt_path = resolve_world_model_checkpoint(checkpoint, prefer_best=prefer_best)
    peek = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    mc = dict(peek["model_config"])
    arch = str(mc.get("architecture", "")).lower()

    if arch == "ram_world_model":
        ram_meta = load_json(ram_dir / "ram_addresses.json")
        vpa = peek.get("values_per_address") or ram_meta["values_per_address"]
        ram_wm = RAMWorldModel(
            values_per_address=vpa,
            num_actions=int(mc["num_actions"]),
            action_values=mc.get("action_values"),
            embed_dim=int(mc.get("embed_dim", 8)),
            use_binary_bits=bool(mc.get("use_binary_bits", True)),
            d_model=int(mc["d_model"]),
            num_layers=int(mc["num_layers"]),
            num_heads=int(mc["num_heads"]),
            mlp_ratio=float(mc.get("mlp_ratio", 4.0)),
            dropout=float(mc.get("dropout", 0.0)),
            action_dim=int(mc.get("action_dim", 40)),
            num_state_tokens=int(mc.get("num_state_tokens", 4)),
            state_dim=int(mc.get("state_dim", 128)),
            head_dim=int(mc.get("head_dim", 192)),
            stay_gate_init_bias=float(mc.get("stay_gate_init_bias", 3.0)),
        )
        state = peek["model"]
        if any(str(k).startswith("_orig_mod.") for k in state):
            state = {str(k).removeprefix("_orig_mod."): v for k, v in state.items()}
        ram_wm.load_state_dict(state)
        ram_wm.to(device).eval()
        for p in ram_wm.parameters():
            p.requires_grad_(False)
        if compile_model:
            object.__setattr__(ram_wm, "step_cached", torch.compile(ram_wm.step_cached))
        action_values = [int(v) for v in mc.get("action_values", list(range(int(mc["num_actions"]))))]
        ckpt_name = ckpt_path.parent.name if ckpt_path.stem in {"latest", "best"} else ckpt_path.stem
        step = int(peek["step"]) if peek.get("step") is not None else None
        return LoadedMechanicModel(
            kind="ram_world_model",
            checkpoint_path=ckpt_path,
            checkpoint_name=ckpt_name,
            architecture="ram_world_model",
            step=step,
            num_parameters=sum(p.numel() for p in ram_wm.parameters()),
            context_frames=int(mc.get("context_frames", 64)),
            action_values=action_values,
            action_frame_count=1,
            ram_model=ram_wm,
            ram_data_dir=ram_dir,
        )

    del peek
    loaded = load_world_model_checkpoint(
        ckpt_path,
        device=device,
        prefer_best=prefer_best,
        compile_model=compile_model,
    )
    if loaded.architecture == "video_ram_joint":
        return LoadedMechanicModel(
            kind="video_ram_joint",
            checkpoint_path=loaded.checkpoint_path,
            checkpoint_name=loaded.checkpoint_name,
            architecture=loaded.architecture,
            step=loaded.step,
            num_parameters=loaded.num_parameters,
            context_frames=loaded.default_context_latents,
            action_values=loaded.action_values,
            action_frame_count=loaded.action_frame_count,
            world_model=loaded,
            ram_data_dir=loaded.ram_data_dir or ram_dir,
        )
    if loaded.architecture == "dit_decoder_only" and loaded.ram_world_model is not None:
        return LoadedMechanicModel(
            kind="dit_with_ram",
            checkpoint_path=loaded.checkpoint_path,
            checkpoint_name=loaded.checkpoint_name,
            architecture=loaded.architecture,
            step=loaded.step,
            num_parameters=loaded.num_parameters + sum(p.numel() for p in loaded.ram_world_model.parameters()),
            context_frames=loaded.default_context_latents,
            action_values=loaded.action_values,
            action_frame_count=loaded.action_frame_count,
            world_model=loaded,
            ram_model=loaded.ram_world_model,
            ram_data_dir=loaded.ram_data_dir or ram_dir,
        )
    raise ValueError(
        f"Checkpoint {ckpt_path} (arch={loaded.architecture!r}) does not predict RAM bytes; "
        "mechanic probes require video_ram_joint, dit_decoder_only with paired RAMWorldModel, "
        "or standalone ram_world_model."
    )


# ---------------------------------------------------------------------------
# Batched open-loop probe execution
# ---------------------------------------------------------------------------


@torch.inference_mode()
def _run_batched_rollout(
    loaded: LoadedMechanicModel,
    *,
    seed_latents: torch.Tensor | None,
    seed_ram_plus1: torch.Tensor,
    actions: torch.Tensor,
    horizon: int,
    ode_steps: int,
    ode_sampler: str,
    autocast_ctx,
    device: torch.device,
    base_seed: int,
    history_timestep: float = 0.0,
    cfg_scale: float = 1.0,
    ram_cache_latents: int | None = None,
    pad_to_batch: int | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Run open-loop batched rollout returning ``(pred_ram (B, H, N), pred_latents or None)``."""
    orig_b = int(seed_ram_plus1.shape[0])
    pad_b = max(orig_b, int(pad_to_batch)) if pad_to_batch is not None else orig_b
    if pad_b > orig_b:
        extra = pad_b - orig_b
        seed_ram_plus1 = torch.cat((seed_ram_plus1, seed_ram_plus1[-1:].expand(extra, -1, -1)), dim=0).contiguous()
        actions = torch.cat((actions, actions[-1:].expand(extra, *([-1] * (actions.ndim - 1)))), dim=0).contiguous()
        if seed_latents is not None:
            seed_latents = torch.cat(
                (seed_latents, seed_latents[-1:].expand(extra, -1, -1, -1, -1)), dim=0
            ).contiguous()

    ctx = int(seed_ram_plus1.shape[1]) - 1

    if loaded.kind == "ram_world_model":
        assert loaded.ram_model is not None
        act_1d = actions.squeeze(-1) if actions.ndim == 3 else actions
        # seed_ram_plus1 covers [start-ctx-1 .. start-1]; init_rolling_cache expects matching seed actions
        # Note: actions passed here cover [start-ctx .. start+horizon-1]; prepend dummy action for frame start-ctx-1
        seed_acts_plus1 = torch.cat((act_1d[:, :1], act_1d[:, :ctx]), dim=1)
        with autocast_ctx():
            ram_cache = loaded.ram_model.init_rolling_cache(
                seed_ram_plus1,
                seed_acts_plus1,
                max_cache_frames=ctx,
            )
            preds: list[torch.Tensor] = []
            for off in range(horizon):
                next_a = act_1d[:, ctx + off : ctx + off + 1]
                pred_r, _, ram_cache = loaded.ram_model.step_rolling_cache(next_a, ram_cache)
                preds.append(pred_r)
        pred_ram_t = torch.cat(preds, dim=1)[:orig_b]
        return pred_ram_t.cpu().numpy().astype(np.uint8), None

    if loaded.kind == "video_ram_joint":
        assert loaded.world_model is not None and seed_latents is not None
        model = loaded.world_model.model
        act_in = actions.unsqueeze(-1) if actions.ndim == 2 else actions
        B, C, seed_len, H_lat, W_lat = seed_latents.shape
        vid_cap = min(seed_len, int(loaded.context_frames)) if ram_cache_latents is not None and ram_cache_latents > loaded.context_frames else seed_len
        with autocast_ctx():
            cache = model.init_rolling_cache(  # type: ignore[union-attr]
                seed_latents,
                seed_ram_plus1[:, :seed_len],
                act_in[:, :seed_len],
                seed_ram_plus1[:, seed_len : seed_len + 1],
                max_cache_latents=vid_cap,
                max_ram_latents=ram_cache_latents,
                history_timestep=history_timestep,
            )
        vid_preds: list[torch.Tensor] = []
        ram_preds: list[torch.Tensor] = []
        devices = [device] if device.type == "cuda" else []
        for off in range(horizon):
            with torch.random.fork_rng(devices=devices):
                torch.manual_seed(int(base_seed + off))
                if device.type == "cuda":
                    torch.cuda.manual_seed(int(base_seed + off))
                noise = torch.randn(B, C, 1, H_lat, W_lat, device=device, dtype=seed_latents.dtype)
            pred_v, pred_r, cache = model.step_rolling_cache(  # type: ignore[union-attr]
                act_in[:, ctx + off : ctx + off + 1],
                cache,
                ode_steps=ode_steps,
                ode_sampler=ode_sampler,
                autocast_ctx=autocast_ctx,
                initial_noise=noise,
                cfg_scale=cfg_scale,
                history_timestep=history_timestep,
                return_ram=True,
            )
            vid_preds.append(pred_v)
            ram_preds.append(pred_r)
        pred_ram_np = torch.cat(ram_preds, dim=1)[:orig_b].cpu().numpy().astype(np.uint8)
        pred_vid_np = torch.cat(vid_preds, dim=2)[:orig_b].float().cpu().numpy()
        return pred_ram_np, pred_vid_np

    if loaded.kind == "dit_with_ram":
        assert loaded.world_model is not None and loaded.ram_model is not None and seed_latents is not None
        dit = loaded.world_model.model
        ram_wm = loaded.ram_model
        act_in = actions.unsqueeze(-1) if actions.ndim == 2 else actions
        act_1d = act_in.squeeze(-1)
        seed_acts_plus1 = torch.cat((act_1d[:, :1], act_1d[:, :ctx]), dim=1)
        B, C, _, H_lat, W_lat = seed_latents.shape
        seed_ram_tokens, ram_cache = _compute_seed_ram_tokens_and_cache(
            ram_wm,
            seed_ram_plus1=seed_ram_plus1,
            seed_actions_plus1=seed_acts_plus1,
            max_cache_frames=loaded.world_model.ram_context_frames,
            autocast_ctx=autocast_ctx,
            keep_last=ctx,
        )
        with autocast_ctx():
            dit_cache = dit.init_rolling_cache(  # type: ignore[union-attr]
                seed_latents,
                act_in[:, :ctx],
                max_cache_latents=ctx,
                history_ram_tokens=seed_ram_tokens,
            )
        vid_preds = []
        ram_preds = []
        devices = [device] if device.type == "cuda" else []
        for off in range(horizon):
            next_act = act_in[:, ctx + off : ctx + off + 1]
            with torch.random.fork_rng(devices=devices):
                torch.manual_seed(int(base_seed + off))
                if device.type == "cuda":
                    torch.cuda.manual_seed(int(base_seed + off))
                noise = torch.randn(B, C, 1, H_lat, W_lat, device=device, dtype=seed_latents.dtype)
            with autocast_ctx():
                pred_r, next_ram_tok, ram_cache = ram_wm.step_rolling_cache(
                    next_act.squeeze(-1), ram_cache
                )
            pred_v, dit_cache = dit.step_rolling_cache(  # type: ignore[union-attr]
                next_act,
                dit_cache,
                ode_steps=ode_steps,
                ode_sampler=ode_sampler,
                autocast_ctx=autocast_ctx,
                initial_noise=noise,
                next_ram_tokens=next_ram_tok,
            )
            vid_preds.append(pred_v)
            ram_preds.append(pred_r)
        pred_ram_np = torch.cat(ram_preds, dim=1)[:orig_b].cpu().numpy().astype(np.uint8)
        pred_vid_np = torch.cat(vid_preds, dim=2)[:orig_b].float().cpu().numpy()
        return pred_ram_np, pred_vid_np

    raise ValueError(f"Unsupported LoadedMechanicModel kind: {loaded.kind!r}")


def _apply_seed_ram_intervention(
    spec: dict[str, Any],
    seed_ram_plus1: np.ndarray,
    cols: RamColumns,
) -> np.ndarray:
    """Apply optional physically-consistent counterfactual RAM edits to a seed window."""
    mech = str(spec["mechanic"])
    if mech == "cf_game_over_zero_lives":
        out = seed_ram_plus1.copy()
        out[:, cols.lives] = 0
        return out
    if mech == "cf_timeout_rule":
        out = seed_ram_plus1.copy()
        timers = _decode_timer(out, cols)
        shift = int(timers[-1]) - 1
        new_timers = np.clip(timers - shift, 0, 999)
        out[:, cols.t100] = (new_timers // 100).astype(np.uint8)
        out[:, cols.t10] = ((new_timers // 10) % 10).astype(np.uint8)
        out[:, cols.t1] = (new_timers % 10).astype(np.uint8)
        out[:, cols.tflag] = 0
        return out
    return seed_ram_plus1


def evaluate_mechanic_suite(
    loaded: LoadedMechanicModel,
    *,
    probes: list[dict[str, Any]],
    ram_dir: Path,
    latent_dir: Path | None,
    latent_norm: LatentNormalization | None,
    cols: RamColumns,
    context_frames: int,
    batch_size: int = 4,
    ode_steps: int = 8,
    ode_sampler: str = "heun",
    device: torch.device,
    autocast_ctx,
    seed: int = 42,
    history_timestep: float = 0.0,
    cfg_scale: float = 1.0,
    ram_cache_latents: int | None = None,
    progress_cb=None,
) -> tuple[list[dict[str, Any]], dict[str, Any], float]:
    """Evaluate all probes in ``probes`` (batched per mechanic) and return ``(results, summary, elapsed_s)``."""
    t0_all = time.perf_counter()
    needs_latents = loaded.kind in {"video_ram_joint", "dit_with_ram"}
    if needs_latents and (latent_dir is None or not latent_dir.is_dir()):
        raise FileNotFoundError("Video+RAM mechanic evaluation requires a valid --data-dir (data/latents).")

    byte_to_idx = {int(v): i for i, v in enumerate(loaded.action_values)}
    noop_idx = int(byte_to_idx.get(0, 0))
    right_idx = int(byte_to_idx.get(MESEN_ACTION_BYTES["right"], noop_idx))
    left_idx = int(byte_to_idx.get(MESEN_ACTION_BYTES["left"], noop_idx))
    right_jump_idx = int(byte_to_idx.get(MESEN_ACTION_BYTES["right_jump"], right_idx))

    # Cache open episode arrays per call so repeated probes in the same episode are fast.
    ram_cache_ep: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def _get_ram_and_actions(ep: str) -> tuple[np.ndarray, np.ndarray]:
        pair = ram_cache_ep.get(ep)
        if pair is None:
            with np.load(ram_dir / ep, mmap_mode="r") as rz:
                pair = (
                    np.asarray(rz["ram"], dtype=np.uint8),
                    np.asarray(rz["actions"], dtype=np.int64),
                )
            ram_cache_ep[ep] = pair
        return pair

    # Group by (mechanic, horizon) so batches share exact rollout length.
    groups: list[tuple[str, int, list[dict[str, Any]]]] = []
    by_key: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for p in probes:
        key = (str(p["mechanic"]), int(p["horizon"]))
        by_key.setdefault(key, []).append(p)
    for mech in MECHANIC_NAMES:
        for (m, h), items in by_key.items():
            if m == mech:
                groups.append((m, h, items))

    eff_bs = max(1, int(batch_size))
    all_results: list[dict[str, Any]] = []

    for g_idx, (mech, horizon, items) in enumerate(groups):
        if progress_cb is not None:
            progress_cb(mech, len(items))
        for b_start in range(0, len(items), eff_bs):
            chunk = items[b_start : b_start + eff_bs]
            seed_rams: list[np.ndarray] = []
            gt_rams: list[np.ndarray] = []
            act_seqs: list[np.ndarray] = []
            seed_lats: list[np.ndarray] = []
            gt_lats: list[np.ndarray] = []

            for spec in chunk:
                ep = str(spec["episode"])
                start = int(spec["rollout_start_frame"])
                seed_start = start - context_frames
                if seed_start < 1:
                    raise ValueError(
                        f"Probe {spec.get('probe_id')} ({ep} @ {start}) too early for context_frames={context_frames}"
                    )
                ram_ep, act_ep = _get_ram_and_actions(ep)
                s_ram = _apply_seed_ram_intervention(spec, ram_ep[seed_start - 1 : start], cols)
                seed_rams.append(s_ram)
                gt_rams.append(ram_ep[start : start + horizon])
                act_row = np.asarray(act_ep[seed_start : start + horizon], dtype=np.int64).copy()
                if mech == "death_full_cycle":
                    cf_off = max(0, int(spec.get("cf_start_offset", 16)))
                    act_row[context_frames + cf_off :] = right_jump_idx
                elif mech == "flagpole_full_cycle":
                    cf_off = max(0, int(spec.get("cf_start_offset", 16)))
                    act_row[context_frames + cf_off :] = right_idx
                act_seqs.append(act_row)

                if needs_latents:
                    assert latent_dir is not None
                    with np.load(latent_dir / ep, mmap_mode="r") as lz:
                        lat_ep = lz["latents"]
                        seed_lats.append(np.asarray(lat_ep[:, seed_start:start], dtype=np.float32))
                        gt_lats.append(np.asarray(lat_ep[:, start : start + horizon], dtype=np.float32))

            seed_ram_t = torch.from_numpy(np.stack(seed_rams, axis=0)).to(device)
            act_t = torch.from_numpy(np.stack(act_seqs, axis=0)).to(device)
            seed_lat_t: torch.Tensor | None = None
            gt_lat_np: np.ndarray | None = None
            if needs_latents:
                seed_lat_raw = torch.from_numpy(np.stack(seed_lats, axis=0)).to(device)
                gt_lat_raw = torch.from_numpy(np.stack(gt_lats, axis=0)).to(device)
                if latent_norm is not None:
                    seed_lat_t = latent_norm.normalize(seed_lat_raw)
                    gt_lat_np = latent_norm.normalize(gt_lat_raw).float().cpu().numpy()
                else:
                    seed_lat_t = seed_lat_raw
                    gt_lat_np = gt_lat_raw.float().cpu().numpy()

            pad_b = eff_bs if len(chunk) < eff_bs else None
            cf_right_b: np.ndarray | None = None
            cf_left_b: np.ndarray | None = None

            if mech == "pit_full_death_cf":
                # Run ONLY the two counterfactual branches (RIGHT & LEFT) to avoid 3x 280-frame rollouts.
                act_right = act_t.clone()
                act_left = act_t.clone()
                for i_c, spec in enumerate(chunk):
                    cf_off = max(0, int(spec.get("cf_start_offset", int(spec["event_frame"]) - int(spec["rollout_start_frame"]))))
                    act_right[i_c, context_frames + cf_off :] = right_idx
                    act_left[i_c, context_frames + cf_off :] = left_idx
                cf_right_b, pred_lat_b = _run_batched_rollout(
                    loaded,
                    seed_latents=seed_lat_t,
                    seed_ram_plus1=seed_ram_t,
                    actions=act_right,
                    horizon=horizon,
                    ode_steps=ode_steps,
                    ode_sampler=ode_sampler,
                    autocast_ctx=autocast_ctx,
                    device=device,
                    base_seed=seed + g_idx * 10000 + b_start * 97,
                    history_timestep=history_timestep,
                    cfg_scale=cfg_scale,
                    ram_cache_latents=ram_cache_latents,
                    pad_to_batch=pad_b,
                )
                cf_left_b, _ = _run_batched_rollout(
                    loaded,
                    seed_latents=seed_lat_t,
                    seed_ram_plus1=seed_ram_t,
                    actions=act_left,
                    horizon=horizon,
                    ode_steps=ode_steps,
                    ode_sampler=ode_sampler,
                    autocast_ctx=autocast_ctx,
                    device=device,
                    base_seed=seed + g_idx * 10000 + b_start * 97,
                    history_timestep=history_timestep,
                    cfg_scale=cfg_scale,
                    ram_cache_latents=ram_cache_latents,
                    pad_to_batch=pad_b,
                )
                pred_ram_b = cf_right_b
            else:
                pred_ram_b, pred_lat_b = _run_batched_rollout(
                    loaded,
                    seed_latents=seed_lat_t,
                    seed_ram_plus1=seed_ram_t,
                    actions=act_t,
                    horizon=horizon,
                    ode_steps=ode_steps,
                    ode_sampler=ode_sampler,
                    autocast_ctx=autocast_ctx,
                    device=device,
                    base_seed=seed + g_idx * 10000 + b_start * 97,
                    history_timestep=history_timestep,
                    cfg_scale=cfg_scale,
                    ram_cache_latents=ram_cache_latents,
                    pad_to_batch=pad_b,
                )

                if mech == "pit_fall_scroll_lock":
                    act_right = act_t.clone()
                    act_left = act_t.clone()
                    for i_c, spec in enumerate(chunk):
                        cf_off = max(0, int(spec.get("cf_start_offset", int(spec["event_frame"]) - int(spec["rollout_start_frame"]))))
                        act_right[i_c, context_frames + cf_off :] = right_idx
                        act_left[i_c, context_frames + cf_off :] = left_idx
                    cf_right_b, _ = _run_batched_rollout(
                        loaded,
                        seed_latents=seed_lat_t,
                        seed_ram_plus1=seed_ram_t,
                        actions=act_right,
                        horizon=horizon,
                        ode_steps=ode_steps,
                        ode_sampler=ode_sampler,
                        autocast_ctx=autocast_ctx,
                        device=device,
                        base_seed=seed + g_idx * 10000 + b_start * 97,
                        history_timestep=history_timestep,
                        cfg_scale=cfg_scale,
                        ram_cache_latents=ram_cache_latents,
                        pad_to_batch=pad_b,
                    )
                    cf_left_b, _ = _run_batched_rollout(
                        loaded,
                        seed_latents=seed_lat_t,
                        seed_ram_plus1=seed_ram_t,
                        actions=act_left,
                        horizon=horizon,
                        ode_steps=ode_steps,
                        ode_sampler=ode_sampler,
                        autocast_ctx=autocast_ctx,
                        device=device,
                        base_seed=seed + g_idx * 10000 + b_start * 97,
                        history_timestep=history_timestep,
                        cfg_scale=cfg_scale,
                        ram_cache_latents=ram_cache_latents,
                        pad_to_batch=pad_b,
                    )

            for i_c, spec in enumerate(chunk):
                res = score_mechanic_probe(
                    spec,
                    pred_ram=pred_ram_b[i_c],
                    gt_ram=gt_rams[i_c],
                    seed_last_ram=seed_rams[i_c][-1],
                    cols=cols,
                    cf_right_ram=cf_right_b[i_c] if cf_right_b is not None else None,
                    cf_left_ram=cf_left_b[i_c] if cf_left_b is not None else None,
                    pred_latents=pred_lat_b[i_c] if pred_lat_b is not None else None,
                    gt_latents=gt_lat_np[i_c] if gt_lat_np is not None else None,
                )
                all_results.append(res)

    summary = aggregate_mechanic_results(all_results)
    return all_results, summary, time.perf_counter() - t0_all
