#!/usr/bin/env python3
"""Automated SMB1 Mechanic Probe Suite for RAM & Video+RAM world models.

Scores checkpoints directly on targeted real-dataset clips anchored right
before rare state-machine transitions:
  1. Enemy collision -> Death (``0x000E == 0x0B``)
  2. Enemy collision -> Damage (``InjuryTimer > 0`` / shrink)
  3. Death -> Next Screen (lives > 0 screen transition)
  4. Death -> Game Over (``OperMode == 3`` when lives == 0)
  5. Pit Fall + Counterfactual Left/Right Camera Scroll Lock
  6. Timeout (``Timer 001 -> 000``) -> Death
  7. Flagpole Touch -> Slide & End-Level Walk Animation
  8. Level End -> Next Level / World Transition
  9. Isolated Ground Enemy vs. Solid Wall Reversal (no clipping)

Usage:
    # Baseline Joint v2, Joint v1, and standalone RAMWorldModel side-by-side
    uv run python scripts/eval/eval_mechanics.py \
      --checkpoint checkpoints/video_ram_joint_v2_d768_12L_ctx64/best.pt \
      --checkpoint checkpoints/video_ram_joint_ctx32/latest.pt \
      --checkpoint checkpoints/ram_world_model_20261215_035914/best.pt \
      --compile

    # Compare previously saved JSON reports
    uv run python scripts/eval/eval_mechanics.py \
      --compare-reports results/mechanic_probes/*.json
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from datetime import datetime
import json
from pathlib import Path
import sys
from typing import Any

from rich.console import Console
from rich.table import Table
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.eval.mechanic_probes import (
    MECHANIC_LABELS,
    MECHANIC_NAMES,
    MECHANIC_SUITE_VERSION,
    MECHANIC_TIERS,
    RamColumns,
    build_mechanic_probe_suite,
    evaluate_mechanic_suite,
    load_mechanic_probe_suite,
    load_model_for_mechanics,
)
from src.models.latent_utils import (
    FLOW_SAMPLERS,
    LatentNormalization,
    load_json,
    load_latent_normalization,
    load_latent_stats_path,
)

console = Console(width=None if sys.stdout.isatty() else 180)


def _default_ram_dir() -> str:
    cand = PROJECT_ROOT / "data" / "ram"
    if cand.is_dir() and (cand / "ram_addresses.json").is_file():
        return "data/ram"
    return "data/normalized"


def _parse_mechanics(raw: str) -> tuple[str, ...]:
    vals = [p.strip() for p in raw.split(",") if p.strip()]
    unknown = [v for v in vals if v not in MECHANIC_NAMES]
    if unknown:
        raise argparse.ArgumentTypeError(
            f"Unknown mechanic(s): {unknown}. Valid choices: {', '.join(MECHANIC_NAMES)}"
        )
    return tuple(vals)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Automated SMB1 mechanic probe benchmark for RAM & Video+RAM world models."
    )
    parser.add_argument(
        "--checkpoint",
        dest="checkpoints",
        action="append",
        default=[],
        help="Checkpoint directory or .pt file (repeat to compare multiple models).",
    )
    parser.add_argument(
        "--compare-reports",
        nargs="+",
        default=[],
        help="Previously saved JSON mechanic reports to include in the comparison leaderboard.",
    )
    parser.add_argument("--best", action="store_true", help="Prefer best.pt over latest.pt for directory checkpoints.")
    parser.add_argument("--data-dir", type=str, default="data/latents", help="Latent dataset dir (default: data/latents).")
    parser.add_argument("--ram-dir", type=str, default=None, help="RAM dataset dir (default: data/ram if present).")
    parser.add_argument(
        "--suite",
        type=str,
        default="data/latents/eval_mechanic_probes.json",
        help="Path to fixed cached mechanic probe suite JSON.",
    )
    parser.add_argument("--rebuild-suite", action="store_true", help="Force rebuilding the fixed mechanic probe suite.")
    parser.add_argument(
        "--tier",
        type=str,
        choices=tuple(MECHANIC_TIERS.keys()),
        default="hard",
        help="Probe suite tier: 'hard' (OOD counterfactuals + full-cycle chains + hitboxes, default), 'short' (fast in-dist), or 'all'.",
    )
    parser.add_argument(
        "--probes-per-mechanic",
        type=int,
        default=4,
        help="Number of episode-diverse probes to build/run per mechanic (default: 4).",
    )
    parser.add_argument(
        "--mechanics",
        type=_parse_mechanics,
        default=None,
        help=f"Optional comma-separated subset of mechanics ({', '.join(MECHANIC_NAMES)}).",
    )
    parser.add_argument("--context-frames", type=int, default=None, help="Optional override for context window length.")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size for batched probe rollouts (default: 4).")
    parser.add_argument("--ode-steps", type=int, default=8, help="ODE steps for Video+RAM models (default: 8).")
    parser.add_argument("--ode-sampler", type=str, choices=FLOW_SAMPLERS, default="heun")
    parser.add_argument("--cfg-scale", type=float, default=1.0)
    parser.add_argument("--history-timestep", type=float, default=0.0)
    parser.add_argument("--ram-cache-latents", type=int, default=None)
    parser.add_argument("--compile", action="store_true", help="Compile cached inference with torch.compile().")
    parser.add_argument("--device", type=str, choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default="results/mechanic_probes")
    args = parser.parse_args()
    if not args.checkpoints and not args.compare_reports:
        parser.error("Provide at least one --checkpoint or --compare-reports")
    if args.probes_per_mechanic < 1:
        parser.error("--probes-per-mechanic must be >= 1")
    if args.batch_size < 1:
        parser.error("--batch-size must be >= 1")
    return args


def _resolve_device(choice: str) -> torch.device:
    if choice == "cpu":
        return torch.device("cpu")
    if choice == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("--device cuda requested but CUDA is not available")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _fmt_pct(v: float | None) -> str:
    return "—" if v is None else f"{100.0 * v:.1f}%"


def _fmt_num(v: float | None, digits: int = 3) -> str:
    return "—" if v is None else f"{v:.{digits}f}"


def _format_key_diagnostic(mech: str, diag: dict[str, float]) -> str:
    if mech == "enemy_collision_kill":
        return f"stayed_alive={_fmt_pct(diag.get('stayed_alive'))}"
    if mech == "enemy_collision_damage":
        return f"inj_timer={_fmt_pct(diag.get('triggered_injury_timer'))}, shrink={_fmt_pct(diag.get('triggered_shrink_sub'))}"
    if mech == "death_to_next_screen":
        return f"sub6={_fmt_pct(diag.get('triggered_sub6'))}, stalled={_fmt_pct(diag.get('stalled_in_death'))}"
    if mech == "death_to_game_over":
        return f"sub6={_fmt_pct(diag.get('triggered_sub6'))}, lives255={_fmt_pct(diag.get('lives_became_255'))}"
    if mech == "pit_fall_scroll_lock":
        dr = diag.get("scroll_delta_right_px", 0.0)
        dl = diag.get("scroll_delta_left_px", 0.0)
        return f"locked={_fmt_pct(diag.get('scroll_locked'))}, ΔR={dr:.1f}px, ΔL={dl:.1f}px"
    if mech == "timeout_death":
        return f"t==0={_fmt_pct(diag.get('timer_reached_zero'))}, flag={_fmt_pct(diag.get('expired_flag_set'))}"
    if mech == "flagpole_slide_anim":
        return f"slide4={_fmt_pct(diag.get('triggered_slide_sub4'))}, walk5={_fmt_pct(diag.get('triggered_walk_sub5'))}"
    if mech == "level_end_transition":
        return f"task_exit={_fmt_pct(diag.get('screen_task_transitioned'))}"
    if mech == "enemy_wall_bounce":
        return (
            f"flip={_fmt_pct(diag.get('dir_flipped'))}, "
            f"clip={_fmt_pct(diag.get('clipped_past_wall'))}, "
            f"vanish={_fmt_pct(diag.get('enemy_vanished'))}"
        )
    if mech == "cf_game_over_zero_lives":
        return (
            f"GO={_fmt_pct(diag.get('entered_game_over'))}, "
            f"mem_nextscr={_fmt_pct(diag.get('memorized_next_screen'))}"
        )
    if mech == "cf_timeout_rule":
        return (
            f"t==0={_fmt_pct(diag.get('timer_reached_zero'))}, "
            f"flag={_fmt_pct(diag.get('expired_flag_set'))}, "
            f"die={_fmt_pct(diag.get('entered_death'))}"
        )
    if mech == "death_full_cycle":
        return (
            f"die={_fmt_pct(diag.get('entered_death'))}, "
            f"exit={_fmt_pct(diag.get('completed_transition'))}, "
            f"stall={_fmt_pct(diag.get('stalled_mid_death'))}"
        )
    if mech == "pit_full_death_cf":
        dr = diag.get("scroll_delta_right_px", 0.0)
        dl = diag.get("scroll_delta_left_px", 0.0)
        return (
            f"lock={_fmt_pct(diag.get('scroll_locked'))}, "
            f"exit={_fmt_pct(diag.get('completed_pit_death'))}, "
            f"ΔR={dr:.1f}px, ΔL={dl:.1f}px"
        )
    if mech == "flagpole_full_cycle":
        return (
            f"s4={_fmt_pct(diag.get('triggered_slide_sub4'))}, "
            f"w5={_fmt_pct(diag.get('triggered_walk_sub5'))}, "
            f"lvlEnd={_fmt_pct(diag.get('completed_level_end'))}"
        )
    return ""


def print_single_report(report: dict[str, Any]) -> None:
    meta = report["meta"]
    summary = report["summary"]
    ode_desc = (
        "RAM-only"
        if meta["kind"] == "ram_world_model"
        else f"{meta['ode_sampler']} {meta['ode_steps']} steps"
    )
    console.rule(
        f"[bold cyan]{meta['checkpoint_name']}[/bold cyan]  "
        f"({meta['architecture']}, step={meta['step']}, ctx={meta['context_frames']}, {ode_desc}, "
        f"{meta['elapsed_s']:.1f}s)"
    )

    table = Table(title="SMB1 Mechanic Probe Scorecard", show_lines=False)
    table.add_column("Mechanic", style="bold")
    table.add_column("Pass", justify="right")
    table.add_column("Pass Rate", justify="right", style="bold")
    table.add_column("|Δt| (f)", justify="right")
    table.add_column("RAM Acc", justify="right")
    table.add_column("Lat MSE", justify="right")
    table.add_column("Key Diagnostics")

    for mech, m in summary["per_mechanic"].items():
        rate = m["pass_rate"]
        color = "green" if rate >= 0.8 else ("yellow" if rate >= 0.4 else "red")
        table.add_row(
            m["label"],
            f"{m['num_passed']}/{m['num_probes']}",
            f"[{color}]{100.0 * rate:.1f}%[/{color}]",
            _fmt_num(m.get("mean_abs_timing_error"), 1),
            _fmt_pct(m.get("mean_ram_acc")),
            _fmt_num(m.get("mean_latent_mse"), 3),
            _format_key_diagnostic(mech, m.get("diagnostics", {})),
        )

    table.add_section()
    macro = summary["macro_pass_rate"]
    micro = summary["micro_pass_rate"]
    c_tot = "green" if macro >= 0.8 else ("yellow" if macro >= 0.4 else "red")
    table.add_row(
        "OVERALL (Macro / Micro)",
        f"{summary['total_passed']}/{summary['total_probes']}",
        f"[{c_tot}]{100.0 * macro:.1f}% / {100.0 * micro:.1f}%[/{c_tot}]",
        "—",
        "—",
        "—",
        "",
        style="bold",
    )
    console.print(table)


def print_comparison_table(reports: list[dict[str, Any]]) -> None:
    if len(reports) < 2:
        return
    mechs = [m for m in MECHANIC_NAMES if any(m in r["summary"]["per_mechanic"] for r in reports)]
    short_names = {
        "enemy_collision_kill": "Kill",
        "enemy_collision_damage": "Dmg",
        "death_to_next_screen": "NextScr",
        "death_to_game_over": "GameOver",
        "pit_fall_scroll_lock": "PitLock",
        "timeout_death": "Timeout",
        "flagpole_slide_anim": "Flagpole",
        "level_end_transition": "LvlEnd",
        "enemy_wall_bounce": "WallRev",
        "cf_game_over_zero_lives": "CF-GO",
        "cf_timeout_rule": "CF-Time",
        "death_full_cycle": "FullDie",
        "pit_full_death_cf": "FullPit",
        "flagpole_full_cycle": "FullFlag",
    }

    table = Table(title="Mechanic Probe Comparison Leaderboard", show_lines=True)
    table.add_column("Checkpoint", style="bold cyan")
    table.add_column("Arch / Step")
    for m in mechs:
        table.add_column(short_names.get(m, m), justify="right")
    table.add_column("Macro", justify="right", style="bold green")
    table.add_column("Passed", justify="right")

    for r in reports:
        meta = r["meta"]
        s = r["summary"]
        pm = s["per_mechanic"]
        tag = "" if meta["kind"] == "ram_world_model" else f" ({meta['ode_sampler'][0]}{meta['ode_steps']})"
        row = [
            f"{meta['checkpoint_name']}{tag}",
            f"{meta['architecture']} @ {meta['step']}",
        ]
        for m in mechs:
            row.append(_fmt_pct(pm[m]["pass_rate"]) if m in pm else "—")
        row.append(_fmt_pct(s["macro_pass_rate"]))
        row.append(f"{s['total_passed']}/{s['total_probes']}")
        table.add_row(*row)
    console.print()
    console.print(table)


def main() -> None:
    args = parse_args()

    if args.compare_reports and not args.checkpoints:
        reports = [load_json(Path(p).resolve()) for p in args.compare_reports]
        for r in reports:
            print_single_report(r)
        print_comparison_table(reports)
        return

    device = _resolve_device(args.device)
    if device.type == "cuda":
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        autocast_ctx = lambda: torch.autocast(device_type="cuda", dtype=amp_dtype)
    else:
        autocast_ctx = nullcontext

    data_dir = Path(args.data_dir).resolve()
    ram_dir = Path(args.ram_dir or _default_ram_dir()).resolve()
    suite_path = Path(args.suite).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    ram_meta = load_json(ram_dir / "ram_addresses.json")
    cols = RamColumns.from_kept_addresses([int(a) for a in ram_meta["kept_addresses"]])

    suite: dict[str, Any] | None = None
    if suite_path.is_file() and not args.rebuild_suite:
        try:
            loaded_suite = load_mechanic_probe_suite(suite_path)
            existing_per_mech = int(loaded_suite.get("probes_per_mechanic", 0))
            if existing_per_mech < args.probes_per_mechanic:
                console.print(
                    f"[yellow]Existing mechanic suite has {existing_per_mech} probes/mechanic "
                    f"< requested {args.probes_per_mechanic}; rebuilding.[/yellow]"
                )
            else:
                suite = loaded_suite
                console.print(
                    f"Loaded fixed mechanic probe suite v{MECHANIC_SUITE_VERSION}: {suite_path} "
                    f"({len(suite['probes'])} probes across {len(MECHANIC_NAMES)} mechanics)"
                )
        except ValueError:
            console.print(f"[yellow]Existing mechanic suite is outdated (want v{MECHANIC_SUITE_VERSION}); rebuilding.[/yellow]")

    if suite is None:
        build_per_mech = max(8, int(args.probes_per_mechanic))
        console.print(
            f"[bold]Building fixed SMB1 mechanic probe suite v{MECHANIC_SUITE_VERSION} ({build_per_mech} probes/mechanic) -> {suite_path}[/bold]"
        )
        suite = build_mechanic_probe_suite(
            ram_dir=ram_dir,
            latent_dir=data_dir if data_dir.is_dir() else None,
            probes_per_mechanic=build_per_mech,
            seed=args.seed,
            save_path=suite_path,
        )
        console.print(f"  Saved {len(suite['probes'])} fixed probes. Dataset totals: {suite['candidate_counts']}")

    selected_mechs = set(args.mechanics) if args.mechanics is not None else set(MECHANIC_TIERS[args.tier])
    probes: list[dict[str, Any]] = []
    per_mech_taken: dict[str, int] = {}
    for p in suite["probes"]:
        m = str(p["mechanic"])
        if m not in selected_mechs:
            continue
        if per_mech_taken.get(m, 0) >= args.probes_per_mechanic:
            continue
        per_mech_taken[m] = per_mech_taken.get(m, 0) + 1
        probes.append(p)

    # Load latent normalization once if any video+RAM checkpoint is evaluated.
    latent_norm: LatentNormalization | None = None
    latent_meta_path = data_dir / "latent_config.json"
    latent_meta = load_json(latent_meta_path) if latent_meta_path.is_file() else None
    if data_dir.is_dir():
        stats_path = load_latent_stats_path(
            data_dir=data_dir,
            latent_meta=latent_meta,
            project_root=PROJECT_ROOT,
            disable=False,
        )
        if stats_path is not None:
            latent_norm = load_latent_normalization(
                stats_path=stats_path,
                latent_channels=int((latent_meta or {}).get("latent_channels", 32)),
                latent_height=int((latent_meta or {}).get("latent_height", 7)),
                latent_width=int((latent_meta or {}).get("latent_width", 7)),
                device=device,
            )

    reports: list[dict[str, Any]] = [load_json(Path(p).resolve()) for p in args.compare_reports]

    for ckpt_arg in args.checkpoints:
        loaded = load_model_for_mechanics(
            ckpt_arg,
            ram_dir=ram_dir,
            device=device,
            prefer_best=args.best,
            compile_model=args.compile,
        )
        ctx = int(args.context_frames) if args.context_frames is not None else loaded.context_frames
        console.print(
            f"\n[bold]Probing {loaded.checkpoint_name}[/bold] "
            f"(kind={loaded.kind}, arch={loaded.architecture}, params={loaded.num_parameters:,}, "
            f"ctx={ctx}, probes={len(probes)}, batch={args.batch_size})"
        )

        def _cb(mech: str, count: int) -> None:
            console.print(f"  -> {MECHANIC_LABELS.get(mech, mech)} ({count} probes)...", highlight=False)

        probe_results, summary, elapsed_s = evaluate_mechanic_suite(
            loaded,
            probes=probes,
            ram_dir=loaded.ram_data_dir or ram_dir,
            latent_dir=data_dir if data_dir.is_dir() else None,
            latent_norm=latent_norm,
            cols=cols,
            context_frames=ctx,
            batch_size=args.batch_size,
            ode_steps=args.ode_steps,
            ode_sampler=args.ode_sampler,
            device=device,
            autocast_ctx=autocast_ctx,
            seed=args.seed,
            history_timestep=args.history_timestep,
            cfg_scale=args.cfg_scale,
            ram_cache_latents=args.ram_cache_latents,
            progress_cb=_cb,
        )

        tag = "ram" if loaded.kind == "ram_world_model" else f"{args.ode_sampler}{args.ode_steps}"
        report = {
            "meta": {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "checkpoint_name": loaded.checkpoint_name,
                "checkpoint_path": str(loaded.checkpoint_path),
                "kind": loaded.kind,
                "architecture": loaded.architecture,
                "step": loaded.step,
                "num_parameters": loaded.num_parameters,
                "context_frames": ctx,
                "ode_steps": None if loaded.kind == "ram_world_model" else int(args.ode_steps),
                "ode_sampler": None if loaded.kind == "ram_world_model" else args.ode_sampler,
                "history_timestep": float(args.history_timestep),
                "cfg_scale": float(args.cfg_scale),
                "ram_cache_latents": args.ram_cache_latents,
                "suite_path": str(suite_path),
                "probes_per_mechanic": int(args.probes_per_mechanic),
                "elapsed_s": round(elapsed_s, 2),
            },
            "summary": summary,
            "probes": probe_results,
        }
        out_path = output_dir / f"{loaded.checkpoint_name}_{tag}_ctx{ctx}_{args.tier}_mechanics.json"
        out_path.write_text(json.dumps(report, indent=2))
        console.print(f"  Saved report -> {out_path}")
        print_single_report(report)
        reports.append(report)

    print_comparison_table(reports)


if __name__ == "__main__":
    main()
