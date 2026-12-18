#!/usr/bin/env python3
"""Fixed rollout evaluation harness & error-attribution CLI for Mario world models.

Evaluates one or more world-model checkpoints (deterministic or flow-matching DiT)
on the exact same frame-anchored benchmark suite, saves structured JSON reports,
and prints an error-attribution & latency comparison table.

Usage examples:
    # Evaluate a single checkpoint (auto-creates fixed suite on first run)
    uv run python scripts/eval/eval_world_model.py \
        --checkpoint checkpoints/video_world_model_20260526_035304

    # Compare deterministic world model vs flow-matching DiT head-to-head
    uv run python scripts/eval/eval_world_model.py \
        --checkpoint checkpoints/video_world_model_20260526_035304 \
        --checkpoint checkpoints/video_latent_dit_20260601_043949 \
        --ode-steps 4 --ode-sampler euler --save-strips

    # Compare previously saved JSON reports without re-running GPU inference
    uv run python scripts/eval/eval_world_model.py \
        --compare-reports results/world_model_eval/*.json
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

from src.eval.world_model_rollout import (
    DEFAULT_HORIZONS,
    NES_FPS,
    LoadedWorldModel,
    aggregate_suite_results,
    build_fixed_eval_suite,
    evaluate_clip,
    is_deterministic_architecture,
    load_eval_environment,
    load_eval_suite,
    load_world_model_checkpoint,
    predict_next_latent,
    save_eval_suite,
)
from src.models.latent_utils import FLOW_SAMPLERS, load_json


console = Console(width=None if sys.stdout.isatty() else 180)


def _parse_horizons(raw: str) -> tuple[int, ...]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    values = sorted({int(p) for p in parts})
    if not values or any(v < 1 for v in values):
        raise argparse.ArgumentTypeError("--horizons must be positive comma-separated integers")
    return tuple(values)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fixed rollout evaluation & error-attribution harness for Mario world models."
    )
    parser.add_argument(
        "--checkpoint",
        "--world-model-checkpoint",
        "--dit-checkpoint",
        dest="checkpoints",
        action="append",
        default=[],
        help="Checkpoint directory or .pt file to evaluate (may be repeated to compare models).",
    )
    parser.add_argument(
        "--compare-reports",
        nargs="+",
        default=[],
        help="Compare previously saved JSON evaluation reports without running inference.",
    )
    parser.add_argument("--best", action="store_true", help="Prefer best.pt over latest.pt.")
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Latent data directory (default: data/latents).",
    )
    parser.add_argument(
        "--norm-dir",
        type=str,
        default=None,
        help="Normalized frames/sprite-mask directory override (default: from latent_config.json).",
    )
    parser.add_argument(
        "--suite",
        type=str,
        default=None,
        help="Path to fixed benchmark suite JSON (default: <data-dir>/eval_rollout_suite.json).",
    )
    parser.add_argument(
        "--rebuild-suite",
        action="store_true",
        help="Force regenerating the fixed benchmark suite JSON.",
    )
    parser.add_argument(
        "--num-clips",
        type=int,
        default=16,
        help="Number of fixed benchmark clips when generating a new suite (default: 16).",
    )
    parser.add_argument(
        "--max-clips",
        type=int,
        default=0,
        help="Optional cap on how many clips from the suite to run (0 = all clips in suite).",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=1800,
        help="Open-loop rollout horizon in latent steps (default: 1800 = 30s at 60 FPS).",
    )
    parser.add_argument(
        "--horizons",
        type=_parse_horizons,
        default=DEFAULT_HORIZONS,
        help="Comma-separated rollout horizons to report (default: 60,300,600,1800 = 1s,5s,10s,30s).",
    )
    parser.add_argument(
        "--cf-horizon",
        type=int,
        default=8,
        help="Rollout horizon for counterfactual action sensitivity probe (default: 8).",
    )
    parser.add_argument(
        "--skip-counterfactual",
        action="store_true",
        help="Skip counterfactual action sensitivity probes.",
    )
    parser.add_argument(
        "--alignment-horizon",
        type=int,
        default=8,
        help="Rollout horizon for action shift (-1, 0, +1) alignment check (default: 8).",
    )
    parser.add_argument(
        "--skip-action-alignment",
        action="store_true",
        help="Skip the -1 / 0 / +1 action temporal alignment check.",
    )
    parser.add_argument(
        "--tf-anchor-stride",
        type=int,
        default=180,
        help="Stride between teacher-forced 1-step anchors across each clip (default: 180).",
    )
    parser.add_argument(
        "--context-latents",
        type=int,
        default=None,
        help="Optional override for model context window length.",
    )
    parser.add_argument(
        "--ode-steps",
        type=int,
        default=8,
        help="ODE steps for flow-matching DiT checkpoints (default: 8).",
    )
    parser.add_argument(
        "--ode-sampler",
        type=str,
        choices=FLOW_SAMPLERS,
        default="heun",
        help="ODE sampler for flow-matching DiT checkpoints (default: heun).",
    )
    parser.add_argument(
        "--cfg-scale",
        type=float,
        default=1.0,
        help="Action CFG scale for models trained with action dropout (default: 1.0 = disabled).",
    )
    parser.add_argument(
        "--history-timestep",
        type=float,
        default=0.0,
        help="History timestep committed during KV rollout for video_ram_joint (default: 0.0).",
    )
    parser.add_argument(
        "--ram-cache-latents",
        type=int,
        default=None,
        help="Optional asymmetric RAM KV cache window >= context_latents for video_ram_joint.",
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Compile world model with torch.compile() before evaluation.",
    )
    parser.add_argument(
        "--device",
        type=str,
        choices=["auto", "cpu", "cuda"],
        default="auto",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base RNG seed for suite creation and reproducible DiT sampling (default: 42).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results/world_model_eval",
        help="Directory to write JSON reports and optional visual strips.",
    )
    parser.add_argument(
        "--save-strips",
        action="store_true",
        help="Save GT | VAE Oracle | WM Rollout | Error Overlay and counterfactual PNG strips.",
    )
    args = parser.parse_args()
    if not args.checkpoints and not args.compare_reports:
        parser.error("Provide at least one --checkpoint or --compare-reports path.")
    if args.horizon < 1:
        parser.error("--horizon must be >= 1")
    return args


def _resolve_device(choice: str) -> torch.device:
    if choice == "cpu":
        return torch.device("cpu")
    if choice == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("--device cuda requested but CUDA is not available")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _fmt_pct(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{100.0 * value:.2f}%"


def _fmt_num(value: float | None, digits: int = 4) -> str:
    if value is None:
        return "—"
    return f"{value:.{digits}f}"


def _fmt_horizon_label(latent_step: int | str, temporal_stride: int = 1, *, compact: bool = False) -> str:
    step = int(latent_step)
    frames = step * max(1, int(temporal_stride))
    secs = frames / NES_FPS
    if abs(secs - round(secs)) < 1e-6:
        sec_str = f"{int(round(secs))}s"
    elif abs(secs * 2 - round(secs * 2)) < 1e-6:
        sec_str = f"{secs:.1f}s"
    else:
        sec_str = f"{secs:.2f}s"
    if compact:
        return sec_str if frames >= 15 else f"t={step}"
    return f"{sec_str} (t={step})"


def _run_warmup(
    loaded: LoadedWorldModel,
    *,
    context_latents: int,
    latent_channels: int,
    latent_height: int,
    latent_width: int,
    ode_steps: int,
    ode_sampler: str,
    device: torch.device,
    autocast_ctx,
    cfg_scale: float = 1.0,
    history_timestep: float = 0.0,
    ram_cache_latents: int | None = None,
) -> None:
    dummy_hist = torch.zeros(
        (1, latent_channels, context_latents, latent_height, latent_width),
        device=device,
        dtype=torch.float32,
    )
    dummy_act = torch.zeros(
        (1, context_latents + 1, loaded.action_frame_count),
        device=device,
        dtype=torch.long,
    )
    if loaded.architecture == "video_ram_joint":
        dummy_ram = torch.zeros(
            (1, context_latents + 1, int(loaded.model.n_addresses)),  # type: ignore[union-attr]
            device=device,
            dtype=torch.uint8,
        )
        with torch.inference_mode(), autocast_ctx():
            w_cache = loaded.model.init_rolling_cache(  # type: ignore[union-attr]
                dummy_hist,
                dummy_ram[:, :context_latents],
                dummy_act[:, :context_latents],
                dummy_ram[:, context_latents : context_latents + 1],
                max_cache_latents=context_latents,
                max_ram_latents=ram_cache_latents,
                history_timestep=history_timestep,
            )
            for _ in range(2):
                _, w_cache = loaded.model.step_rolling_cache(  # type: ignore[union-attr]
                    dummy_act[:, -1:],
                    w_cache,
                    ode_steps=ode_steps,
                    ode_sampler=ode_sampler,
                    autocast_ctx=autocast_ctx,
                    cfg_scale=cfg_scale,
                    history_timestep=history_timestep,
                )
    else:
        for _ in range(2):
            predict_next_latent(
                loaded,
                history_latents=dummy_hist,
                step_actions=dummy_act,
                ode_steps=ode_steps,
                ode_sampler=ode_sampler,
                autocast_ctx=autocast_ctx,
                rng_seed=0,
            )
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def print_single_report(report: dict[str, Any]) -> None:
    meta = report["meta"]
    summary = report["summary"]
    vae_ora = summary["vae_oracle"]
    tf = summary["teacher_forced_1step"]
    rm = summary["rollout_mean"]
    timing = summary["timing"]

    ode_desc = (
        "deterministic (1 NFE)"
        if is_deterministic_architecture(meta["architecture"])
        else f"{meta['ode_sampler']} {meta['ode_steps']} steps"
    )
    console.rule(
        f"[bold cyan]{meta['checkpoint_name']}[/bold cyan]  "
        f"({meta['architecture']}, step={meta['step']}, ctx={meta['context_latents']}, {ode_desc})"
    )

    # 1) Horizon attribution table
    htable = Table(title="Open-Loop Rollout & Error Attribution (VAE vs. Dynamics)", show_lines=False)
    htable.add_column("Horizon", justify="right", style="bold")
    htable.add_column("Lat MSE", justify="right")
    htable.add_column("Skill/Copy", justify="right")
    htable.add_column("NormRatio", justify="right")
    htable.add_column("VAE All", justify="right")
    htable.add_column("WM All", justify="right")
    htable.add_column("DynShare All", justify="right")
    htable.add_column("VAE Sprite", justify="right")
    htable.add_column("WM Sprite", justify="right")
    htable.add_column("DynShare Spr", justify="right")
    htable.add_column("Changed Acc", justify="right")

    temporal_stride = int(meta.get("temporal_stride", 1))
    for hk, hv in summary["horizons"].items():
        htable.add_row(
            _fmt_horizon_label(hk, temporal_stride),
            _fmt_num(hv.get("latent_mse")),
            _fmt_pct(hv.get("skill_vs_copy")),
            _fmt_num(hv.get("norm_ratio"), 3),
            _fmt_pct(hv.get("vae_oracle_acc_all")),
            _fmt_pct(hv.get("rollout_acc_all")),
            _fmt_pct(hv.get("dynamics_share_all")),
            _fmt_pct(hv.get("vae_oracle_acc_sprite")),
            _fmt_pct(hv.get("rollout_acc_sprite")),
            _fmt_pct(hv.get("dynamics_share_sprite")),
            _fmt_pct(hv.get("rollout_acc_changed")),
        )

    htable.add_row(
        "Mean",
        _fmt_num(rm.get("latent_mse")),
        "—",
        _fmt_num(rm.get("norm_ratio"), 3),
        _fmt_pct(vae_ora.get("mean_acc_all")),
        _fmt_pct(rm.get("acc_all")),
        _fmt_pct(rm.get("dynamics_share_all")),
        _fmt_pct(vae_ora.get("mean_acc_sprite")),
        _fmt_pct(rm.get("acc_sprite")),
        _fmt_pct(rm.get("dynamics_share_sprite")),
        _fmt_pct(rm.get("acc_changed")),
        style="bold",
    )
    console.print(htable)

    # 2) Diagnostics summary line items
    console.print(
        f"[bold]1-Step Teacher-Forced:[/bold] "
        f"MSE={_fmt_num(tf.get('latent_mse'))}  "
        f"(copy baseline={_fmt_num(tf.get('copy_baseline_mse'))}, "
        f"skill={_fmt_pct(tf.get('skill_vs_copy'))}, "
        f"delta_cos={_fmt_num(tf.get('delta_cosine'), 3)})  |  "
        f"Oracle Agree: all={_fmt_pct(tf.get('step1_oracle_agree_all'))}, "
        f"sprite={_fmt_pct(tf.get('step1_oracle_agree_sprite'))}"
    )

    cf = summary.get("counterfactual")
    if cf is not None:
        r_n = cf["right_vs_noop"]
        r_l = cf["right_vs_left"]
        j_r = cf["right_jump_vs_right"]
        console.print(
            f"[bold]Action Control (h={cf['horizon']}):[/bold] "
            f"GT beats NOOP={_fmt_pct(cf.get('gt_beats_noop_rate'))} "
            f"(GT MSE={_fmt_num(cf.get('gt_rollout_mse'))} vs NOOP={_fmt_num(cf.get('noop_rollout_mse'))}, "
            f"gain={_fmt_num(cf.get('gt_vs_noop_mse_gain'))})  |  "
            f"R vs NOOP: spr_diff={_fmt_pct(r_n.get('pixel_diff_sprite'))}, lat_rms={_fmt_num(r_n.get('latent_rms'), 3)}  |  "
            f"R vs L: spr_diff={_fmt_pct(r_l.get('pixel_diff_sprite'))}  |  "
            f"Jump+R vs R: spr_diff={_fmt_pct(j_r.get('pixel_diff_sprite'))}"
        )

    al = summary.get("action_alignment")
    if al is not None:
        m = al["mse_by_shift"]
        console.print(
            f"[bold]Action Alignment (h={al['horizon']}, n={al['num_clips_with_transitions']}):[/bold] "
            f"shift -1={_fmt_num(m.get('-1'))}  |  "
            f"shift 0={_fmt_num(m.get('0'))}  |  "
            f"shift +1={_fmt_num(m.get('1'))}  ->  "
            f"[bold]best_shift={al['best_shift']}[/bold] "
            f"(shift-0 win rate={_fmt_pct(al.get('shift0_win_rate'))})"
        )

    console.print(
        f"[bold]Inference Latency:[/bold] "
        f"WM={timing['wm_step_ms']:.1f}ms ({timing['wm_share_pct']:.1f}%)  +  "
        f"VAE={timing['vae_decode_step_ms']:.1f}ms ({timing['vae_share_pct']:.1f}%)  =  "
        f"{timing['total_step_ms']:.1f}ms/step  ->  [bold green]{timing['fps']:.2f} FPS[/bold green]"
    )


def print_comparison_table(reports: list[dict[str, Any]]) -> None:
    if len(reports) < 2:
        return
    # Choose up to 4 representative horizons from the reports (preferring the
    # newest report's horizons, e.g. 0.5s, 1s, 5s, 10s).
    latest_horizons = [int(k) for k in reports[-1]["summary"]["horizons"].keys()]
    if len(latest_horizons) > 4:
        picks = [0, len(latest_horizons) // 3, (2 * len(latest_horizons)) // 3, len(latest_horizons) - 1]
        col_horizons = [latest_horizons[i] for i in dict.fromkeys(picks)]
    else:
        col_horizons = latest_horizons
    ref_stride = int(reports[-1]["meta"].get("temporal_stride", 1))

    table = Table(title="Checkpoint Comparison Leaderboard", show_lines=True)
    table.add_column("Checkpoint", style="bold cyan")
    table.add_column("Arch / Step")
    table.add_column("TF1 MSE", justify="right")
    table.add_column("TF1 Skill", justify="right")
    for ch in col_horizons:
        table.add_column(f"{_fmt_horizon_label(ch, ref_stride, compact=True)} MSE", justify="right")
    table.add_column("Mean All", justify="right")
    table.add_column("Mean Sprite", justify="right")
    table.add_column("Norm", justify="right")
    table.add_column("GT>NOOP", justify="right")
    table.add_column("BestShift", justify="right")
    table.add_column("WM ms", justify="right")
    table.add_column("FPS", justify="right", style="bold green")

    for r in reports:
        meta = r["meta"]
        s = r["summary"]
        h = s["horizons"]
        cf = s.get("counterfactual") or {}
        al = s.get("action_alignment") or {}
        t = s["timing"]
        ode = "" if is_deterministic_architecture(meta["architecture"]) else f" ({meta['ode_sampler'][0]}{meta['ode_steps']})"
        row = [
            f"{meta['checkpoint_name']}{ode}",
            f"{meta['architecture']} @ {meta['step']}",
            _fmt_num(s["teacher_forced_1step"].get("latent_mse")),
            _fmt_pct(s["teacher_forced_1step"].get("skill_vs_copy")),
        ]
        for ch in col_horizons:
            row.append(_fmt_num(h.get(str(ch), {}).get("latent_mse")))
        row.extend(
            [
                _fmt_pct(s["rollout_mean"].get("acc_all")),
                _fmt_pct(s["rollout_mean"].get("acc_sprite")),
                _fmt_num(s["rollout_mean"].get("norm_ratio"), 3),
                _fmt_pct(cf.get("gt_beats_noop_rate")),
                str(al.get("best_shift", "—")),
                f"{t['wm_step_ms']:.1f}",
                f"{t['fps']:.2f}",
            ]
        )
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

    data_dir = Path(args.data_dir).resolve() if args.data_dir else (PROJECT_ROOT / "data" / "latents").resolve()
    if not data_dir.is_dir():
        raise SystemExit(f"Latent data directory not found: {data_dir}")

    norm_dir_override = Path(args.norm_dir).resolve() if args.norm_dir else None
    suite_path = Path(args.suite).resolve() if args.suite else (data_dir / "eval_rollout_suite.json")
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load first checkpoint to get latent_channels and bootstrap eval environment once.
    first_loaded = load_world_model_checkpoint(
        args.checkpoints[0],
        device=device,
        prefer_best=args.best,
        compile_model=args.compile,
    )
    env = load_eval_environment(
        data_dir=data_dir,
        project_root=PROJECT_ROOT,
        device=device,
        latent_channels=int(first_loaded.model_config["latent_channels"]),
        norm_dir_override=norm_dir_override,
    )

    required_horizon_frames = max(64, args.horizon * int(env["temporal_stride"]))
    need_rebuild = args.rebuild_suite or not suite_path.is_file()
    if not need_rebuild:
        suite = load_eval_suite(suite_path)
        existing_horizon = int(suite.get("horizon_frames", 0))
        if existing_horizon < required_horizon_frames:
            console.print(
                f"[yellow]Existing suite horizon ({existing_horizon} frames) is shorter than "
                f"requested {required_horizon_frames} frames; rebuilding suite.[/yellow]"
            )
            need_rebuild = True
        else:
            console.print(
                f"[bold]Loaded fixed evaluation suite:[/bold] {suite_path} "
                f"({len(suite['clips'])} clips, horizon={existing_horizon} frames)"
            )

    if need_rebuild:
        console.print(
            f"[bold]Building fixed evaluation suite ({args.num_clips} clips, "
            f"horizon={required_horizon_frames} frames) -> {suite_path}[/bold]"
        )
        suite = build_fixed_eval_suite(
            latent_dir=data_dir,
            norm_dir=Path(env["norm_dir"]),
            num_clips=args.num_clips,
            min_rollout_start_frame=max(260, (args.context_latents or 258) * int(env["temporal_stride"]) + 4),
            horizon_frames=required_horizon_frames,
            seed=args.seed,
        )
        save_eval_suite(suite, suite_path)
        console.print(f"  Saved {suite['num_clips']} fixed benchmark clips.")

    clips = suite["clips"][: args.max_clips] if args.max_clips > 0 else suite["clips"]
    reports: list[dict[str, Any]] = [load_json(Path(p).resolve()) for p in args.compare_reports]

    for idx, ckpt_arg in enumerate(args.checkpoints):
        loaded = (
            first_loaded
            if idx == 0
            else load_world_model_checkpoint(
                ckpt_arg,
                device=device,
                prefer_best=args.best,
                compile_model=args.compile,
            )
        )
        context_latents = int(args.context_latents) if args.context_latents is not None else loaded.default_context_latents
        max_latents = int(loaded.model_config.get("max_latents", 256))
        if context_latents + 1 > max_latents:
            raise SystemExit(
                f"context_latents={context_latents} exceeds max_latents - 1 ({max_latents - 1}) "
                f"for {loaded.checkpoint_name}"
            )

        eff_hist_t = float(args.history_timestep)
        console.print(
            f"\n[bold]Evaluating {loaded.checkpoint_name}[/bold] "
            f"(arch={loaded.architecture}, params={loaded.num_parameters:,}, "
            f"ctx={context_latents}, horizon={args.horizon}, clips={len(clips)}"
            + (f", hist_t={eff_hist_t}" if eff_hist_t > 0 else "")
            + (f", cfg={args.cfg_scale}" if abs(args.cfg_scale - 1.0) > 1e-6 else "")
            + (f", ram_ctx={args.ram_cache_latents}" if args.ram_cache_latents else "")
            + ")"
        )

        # Warmup before timed rollout clips
        _run_warmup(
            loaded,
            context_latents=context_latents,
            latent_channels=int(loaded.model_config["latent_channels"]),
            latent_height=int(env["latent_meta"].get("latent_height", 7)),
            latent_width=int(env["latent_meta"].get("latent_width", 7)),
            ode_steps=args.ode_steps,
            ode_sampler=args.ode_sampler,
            device=device,
            autocast_ctx=autocast_ctx,
            cfg_scale=args.cfg_scale,
            history_timestep=eff_hist_t,
            ram_cache_latents=args.ram_cache_latents,
        )

        tag_suffix = (
            "det"
            if is_deterministic_architecture(loaded.architecture)
            else f"{args.ode_sampler}{args.ode_steps}"
        )
        run_tag = f"{loaded.checkpoint_name}_{tag_suffix}_ctx{context_latents}_h{args.horizon}"
        strip_dir = (output_dir / f"{run_tag}_strips") if args.save_strips else None

        clip_results: list[dict[str, Any]] = []
        for c_idx, clip_spec in enumerate(clips, start=1):
            console.print(
                f"  [{c_idx}/{len(clips)}] {clip_spec['clip_id']} "
                f"({clip_spec['episode']} @ frame {clip_spec['rollout_start_frame']})",
                highlight=False,
            )
            res = evaluate_clip(
                clip_spec=clip_spec,
                loaded=loaded,
                env=env,
                latent_dir=data_dir,
                context_latents=context_latents,
                horizon_latents=args.horizon,
                horizons=args.horizons,
                ode_steps=args.ode_steps,
                ode_sampler=args.ode_sampler,
                device=device,
                autocast_ctx=autocast_ctx,
                cf_horizon=args.cf_horizon,
                run_counterfactual=not args.skip_counterfactual,
                check_action_alignment=not args.skip_action_alignment,
                alignment_horizon=args.alignment_horizon,
                tf_anchor_stride=args.tf_anchor_stride,
                seed=args.seed + c_idx * 97,
                strip_dir=strip_dir,
                cfg_scale=args.cfg_scale,
                history_timestep=eff_hist_t,
                ram_cache_latents=args.ram_cache_latents,
            )
            clip_results.append(res)

        summary = aggregate_suite_results(
            clip_results=clip_results,
            horizons=args.horizons,
            temporal_stride=int(env["temporal_stride"]),
        )
        report = {
            "meta": {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "checkpoint_name": loaded.checkpoint_name,
                "checkpoint_path": str(loaded.checkpoint_path),
                "step": loaded.step,
                "architecture": loaded.architecture,
                "num_parameters": loaded.num_parameters,
                "context_latents": context_latents,
                "horizon_latents": args.horizon,
                "horizons": list(args.horizons),
                "ode_steps": args.ode_steps,
                "ode_sampler": args.ode_sampler,
                "compiled": bool(args.compile),
                "device": str(device),
                "vae_checkpoint": env["vae_checkpoint"],
                "vae_model_name": env["vae_info"].get("model_name"),
                "temporal_stride": int(env["temporal_stride"]),
                "suite_path": str(suite_path),
                "num_clips": len(clip_results),
            },
            "summary": summary,
            "clips": clip_results,
        }

        report_path = output_dir / f"{run_tag}.json"
        with report_path.open("w") as fh:
            json.dump(report, fh, indent=2)
        console.print(f"  [dim]Saved report -> {report_path}[/dim]")

        print_single_report(report)
        reports.append(report)

        # Release VRAM cleanly between checkpoints
        if idx > 0 or len(args.checkpoints) > 1:
            del loaded
            if device.type == "cuda":
                torch.cuda.empty_cache()

    print_comparison_table(reports)


if __name__ == "__main__":
    main()
