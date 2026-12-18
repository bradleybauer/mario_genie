#!/usr/bin/env python3
"""Fixed 10-second (0.5s, 1s, 5s, 10s) semantic rollout benchmark for RAMWorldModel.

Evaluates a standalone RAMWorldModel on the exact same frame-anchored clips in
``data/latents/eval_rollout_suite.json`` (using ``data/normalized/*.npz`` RAM &
actions) so RAM rollout fidelity can be compared directly alongside your video
world models.

Reports:
  - 1-step teacher-forced accuracy (all bytes & changed bytes vs copy baseline)
  - Open-loop rollout accuracy at 0.5s, 1s, 5s, 10s across semantic SMB1 groups:
    Player physics, Timers/HUD, Enemies, Score/World, Audio triggers, All, Changed
  - Counterfactual action sensitivity (GT vs NOOP, RIGHT vs LEFT, RIGHT+A vs RIGHT)
    on Mario's actual player_x_screen / player_y_screen & full RAM
  - CUDA-synchronized per-step inference latency (ms/step & FPS)
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from datetime import datetime
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from rich.console import Console
from rich.table import Table
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.eval.world_model_rollout import (
    DEFAULT_HORIZONS,
    MESEN_ACTION_BYTES,
    NES_FPS,
    load_eval_suite,
    resolve_world_model_checkpoint,
)
from src.models.ram_world_model import RAMWorldModel, build_semantic_column_indices

console = Console(width=None if sys.stdout.isatty() else 180)


def _parse_horizons(raw: str) -> tuple[int, ...]:
    vals = sorted({int(p.strip()) for p in raw.split(",") if p.strip()})
    if not vals or any(v < 1 for v in vals):
        raise argparse.ArgumentTypeError("--horizons must be positive integers")
    return tuple(vals)


def _default_ram_data_dir() -> str:
    ram_dir = PROJECT_ROOT / "data" / "ram"
    if ram_dir.is_dir() and (ram_dir / "ram_addresses.json").is_file():
        return "data/ram"
    return "data/normalized"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark a standalone RAMWorldModel over 0.5s, 1s, 5s, 10s.")
    parser.add_argument("--checkpoint", type=str, required=True, help="RAMWorldModel checkpoint dir or .pt file.")
    parser.add_argument("--best", action="store_true", help="Prefer best.pt over latest.pt.")
    parser.add_argument(
        "--norm-dir",
        "--data-dir",
        dest="norm_dir",
        type=str,
        default=None,
        help="RAM dataset directory (defaults to data/ram if present, else data/normalized).",
    )
    parser.add_argument("--suite", type=str, default="data/latents/eval_rollout_suite.json")
    parser.add_argument("--max-clips", type=int, default=8)
    parser.add_argument("--context-frames", type=int, default=None)
    parser.add_argument("--horizon", type=int, default=600)
    parser.add_argument("--horizons", type=_parse_horizons, default=DEFAULT_HORIZONS)
    parser.add_argument("--cf-horizon", type=int, default=15)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--device", type=str, choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--output-dir", type=str, default="results/ram_world_model_eval")
    return parser.parse_args()


def _resolve_device(choice: str) -> torch.device:
    if choice == "cpu":
        return torch.device("cpu")
    if choice == "cuda":
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _fmt_h(step: int) -> str:
    secs = step / NES_FPS
    s_str = f"{int(round(secs))}s" if abs(secs - round(secs)) < 1e-6 else f"{secs:.1f}s"
    return f"{s_str} (t={step})"


def _fmt_pct(v: float | None) -> str:
    return "—" if v is None else f"{100.0 * v:.2f}%"


def load_ram_world_model(
    checkpoint: str | Path,
    *,
    norm_dir: Path,
    device: torch.device,
    prefer_best: bool = False,
    compile_model: bool = False,
) -> tuple[RAMWorldModel, dict[str, Any], int | None, list[int]]:
    ckpt_path = resolve_world_model_checkpoint(checkpoint, prefer_best=prefer_best)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    mc = dict(ckpt["model_config"])

    ram_meta = json.loads((norm_dir / "ram_addresses.json").read_text())
    values_per_address = ram_meta["values_per_address"]
    kept_addresses = [int(a) for a in ram_meta["kept_addresses"]]

    model = RAMWorldModel(
        values_per_address=values_per_address,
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
    state = ckpt["model"]
    if any(str(k).startswith("_orig_mod.") for k in state):
        state = {str(k).removeprefix("_orig_mod."): v for k, v in state.items()}
    model.load_state_dict(state)
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    if compile_model:
        object.__setattr__(model, "step_cached", torch.compile(model.step_cached))
    step = int(ckpt["step"]) if ckpt.get("step") is not None else None
    return model, mc, step, kept_addresses


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    device = _resolve_device(args.device)
    if device.type == "cuda":
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        autocast_ctx = lambda: torch.autocast(device_type="cuda", dtype=amp_dtype)
    else:
        autocast_ctx = nullcontext

    norm_dir = Path(args.norm_dir if args.norm_dir is not None else _default_ram_data_dir()).resolve()
    suite_path = Path(args.suite).resolve()
    suite = load_eval_suite(suite_path)
    clips = suite["clips"][: args.max_clips] if args.max_clips > 0 else suite["clips"]

    model, mc, step, kept_addresses = load_ram_world_model(
        args.checkpoint,
        norm_dir=norm_dir,
        device=device,
        prefer_best=args.best,
        compile_model=args.compile,
    )
    ctx = int(args.context_frames) if args.context_frames is not None else int(mc.get("context_frames", 64))
    semantic_groups = build_semantic_column_indices(kept_addresses)
    addr_to_col = {a: i for i, a in enumerate(kept_addresses)}
    px_col = addr_to_col.get(0x0086)
    py_col = addr_to_col.get(0x00CE)

    action_values = [int(v) for v in mc.get("action_values", list(range(int(mc["num_actions"]))))]
    byte_to_idx = {v: i for i, v in enumerate(action_values)}
    noop_idx = int(byte_to_idx.get(0, 0))

    # Warmup
    dummy_ram = torch.zeros((1, ctx, model.n_addresses), device=device, dtype=torch.uint8)
    dummy_act = torch.zeros((1, ctx), device=device, dtype=torch.long)
    with autocast_ctx():
        wc = model.init_rolling_cache(dummy_ram, dummy_act, max_cache_frames=ctx)
        for _ in range(3):
            _, _, wc = model.step_rolling_cache(torch.zeros((1, 1), device=device, dtype=torch.long), wc)
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    tf_all: list[float] = []
    tf_chg: list[float] = []
    tf_copy: list[float] = []
    step_times: list[float] = []
    horizon_buckets: dict[int, dict[str, list[float]]] = {
        h: {"all": [], "changed": [], "copy": [], **{g: [] for g in semantic_groups}}
        for h in args.horizons
        if h <= args.horizon
    }
    cf_gt_beats: list[float] = []
    cf_px_rl: list[float] = []
    cf_py_jump: list[float] = []
    cf_ram_rl: list[float] = []

    for c_idx, spec in enumerate(clips, start=1):
        ep_path = norm_dir / spec["episode"]
        start_f = int(spec["rollout_start_frame"])
        seed_start = start_f - ctx
        end_f = start_f + args.horizon
        if seed_start < 0:
            continue
        with np.load(ep_path, mmap_mode="r") as npz:
            if end_f > int(npz["ram"].shape[0]):
                continue
            ram_win = np.asarray(npz["ram"][seed_start:end_f], dtype=np.uint8)
            act_win = np.asarray(npz["actions"][seed_start:end_f], dtype=np.int64)

        ram_t = torch.from_numpy(ram_win).unsqueeze(0).to(device)
        act_t = torch.from_numpy(act_win).unsqueeze(0).to(device)

        # 1) Teacher-forced 1-step on first 60 rollout transitions
        tf_len = min(60, args.horizon)
        with autocast_ctx():
            tf_out = model(ram_t[:, ctx - 1 : ctx - 1 + tf_len], act_t[:, ctx : ctx + tf_len])
        tf_pred = model.logits_to_values(tf_out.logits)
        tf_gt = ram_t[:, ctx : ctx + tf_len]
        tf_prev = ram_t[:, ctx - 1 : ctx - 1 + tf_len]
        c_mat = tf_pred == tf_gt
        chg_mat = tf_gt != tf_prev
        tf_all.append(float(c_mat.float().mean().item()))
        tf_copy.append(float((tf_prev == tf_gt).float().mean().item()))
        if chg_mat.any():
            tf_chg.append(float(c_mat[chg_mat].float().mean().item()))

        # 2) Open-loop 10-second KV-cached rollout (timed)
        with autocast_ctx():
            cache = model.init_rolling_cache(ram_t[:, :ctx], act_t[:, :ctx], max_cache_frames=ctx)
        preds: list[torch.Tensor] = []
        for off in range(args.horizon):
            na = act_t[:, ctx + off : ctx + off + 1]
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            with autocast_ctx():
                p, _, cache = model.step_rolling_cache(na, cache)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            step_times.append(time.perf_counter() - t0)
            preds.append(p)

        pred_roll = torch.cat(preds, dim=1)[0].cpu().numpy()  # (H, N)
        gt_roll = ram_win[ctx:]
        seed_last = ram_win[ctx - 1]

        for h, bucket in horizon_buckets.items():
            # Cumulative accuracy up to horizon h, plus exact frame h-1
            p_h = pred_roll[h - 1]
            g_h = gt_roll[h - 1]
            prev_g = gt_roll[h - 2] if h >= 2 else seed_last
            eq = p_h == g_h
            bucket["all"].append(float(eq.mean()))
            bucket["copy"].append(float((seed_last == g_h).mean()))
            chg = g_h != prev_g
            if chg.any():
                bucket["changed"].append(float(eq[chg].mean()))
            for gname, cols in semantic_groups.items():
                bucket[gname].append(float(eq[cols].mean()))

        # 3) Counterfactual action sensitivity over cf_horizon
        cf_h = min(args.cf_horizon, args.horizon)
        cf_runs: dict[str, np.ndarray] = {"gt": pred_roll[:cf_h]}
        for label in ("noop", "left", "right", "right_jump"):
            a_idx = int(byte_to_idx.get(MESEN_ACTION_BYTES[label], noop_idx))
            with autocast_ctx():
                c_cf = model.init_rolling_cache(ram_t[:, :ctx], act_t[:, :ctx], max_cache_frames=ctx)
                a_const = torch.full((1, 1), a_idx, device=device, dtype=torch.long)
                p_list = []
                for _ in range(cf_h):
                    p_step, _, c_cf = model.step_rolling_cache(a_const, c_cf)
                    p_list.append(p_step)
            cf_runs[label] = torch.cat(p_list, dim=1)[0].cpu().numpy()

        if np.any(act_win[ctx : ctx + cf_h] != noop_idx):
            gt_acc_cf = float((cf_runs["gt"] == gt_roll[:cf_h]).mean())
            noop_acc_cf = float((cf_runs["noop"] == gt_roll[:cf_h]).mean())
            cf_gt_beats.append(1.0 if gt_acc_cf > noop_acc_cf else 0.0)
        cf_ram_rl.append(float((cf_runs["right"] != cf_runs["left"]).mean()))
        if px_col is not None:
            cf_px_rl.append(float(np.abs(cf_runs["right"][-1, px_col].astype(float) - cf_runs["left"][-1, px_col].astype(float))))
        if py_col is not None:
            cf_py_jump.append(float(np.abs(cf_runs["right_jump"][-1, py_col].astype(float) - cf_runs["right"][-1, py_col].astype(float))))

    ckpt_name = Path(args.checkpoint).resolve().name
    console.rule(f"[bold cyan]{ckpt_name}[/bold cyan]  (RAMWorldModel, step={step}, ctx={ctx}, clips={len(tf_all)})")

    table = Table(title="Open-Loop RAM World Model Rollout Accuracy (Semantic Groups)")
    table.add_column("Horizon", justify="right", style="bold")
    table.add_column("All Bytes", justify="right")
    table.add_column("Copy Base", justify="right")
    table.add_column("Changed", justify="right")
    for gname in semantic_groups:
        table.add_column(gname, justify="right")

    summary_horizons: dict[str, dict[str, float | None]] = {}
    for h, bucket in horizon_buckets.items():
        row_vals = {k: (float(np.mean(v)) if v else None) for k, v in bucket.items()}
        summary_horizons[str(h)] = row_vals
        row = [
            _fmt_h(h),
            _fmt_pct(row_vals["all"]),
            _fmt_pct(row_vals["copy"]),
            _fmt_pct(row_vals["changed"]),
        ] + [_fmt_pct(row_vals[g]) for g in semantic_groups]
        table.add_row(*row)
    console.print(table)

    mean_ms = 1000.0 * float(np.mean(step_times)) if step_times else 0.0
    fps = (1000.0 / mean_ms) if mean_ms > 0 else 0.0
    console.print(
        f"[bold]1-Step Teacher-Forced:[/bold] all={_fmt_pct(float(np.mean(tf_all)))} "
        f"(copy={_fmt_pct(float(np.mean(tf_copy)))}) | "
        f"changed={_fmt_pct(float(np.mean(tf_chg)) if tf_chg else None)}"
    )
    console.print(
        f"[bold]Action Control (h={args.cf_horizon}):[/bold] "
        f"GT>NOOP={_fmt_pct(float(np.mean(cf_gt_beats)) if cf_gt_beats else None)} | "
        f"R vs L RAM diff={_fmt_pct(float(np.mean(cf_ram_rl)))} | "
        f"R vs L |Δplayer_x|={float(np.mean(cf_px_rl)) if cf_px_rl else 0.0:.1f} px | "
        f"Jump+R vs R |Δplayer_y|={float(np.mean(cf_py_jump)) if cf_py_jump else 0.0:.1f} px"
    )
    console.print(
        f"[bold]Inference Latency:[/bold] {mean_ms:.2f} ms/step -> [bold green]{fps:.1f} FPS[/bold green]"
    )

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "meta": {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "checkpoint": str(Path(args.checkpoint).resolve()),
            "step": step,
            "context_frames": ctx,
            "horizon": args.horizon,
            "num_clips": len(tf_all),
            "compiled": bool(args.compile),
        },
        "teacher_forced": {
            "acc_all": float(np.mean(tf_all)) if tf_all else None,
            "acc_changed": float(np.mean(tf_chg)) if tf_chg else None,
            "copy_baseline": float(np.mean(tf_copy)) if tf_copy else None,
        },
        "horizons": summary_horizons,
        "counterfactual": {
            "horizon": args.cf_horizon,
            "gt_beats_noop_rate": float(np.mean(cf_gt_beats)) if cf_gt_beats else None,
            "right_vs_left_ram_diff": float(np.mean(cf_ram_rl)) if cf_ram_rl else None,
            "right_vs_left_player_x_delta": float(np.mean(cf_px_rl)) if cf_px_rl else None,
            "right_jump_vs_right_player_y_delta": float(np.mean(cf_py_jump)) if cf_py_jump else None,
        },
        "timing": {"step_ms": mean_ms, "fps": fps},
    }
    out_path = out_dir / f"{ckpt_name}_h{args.horizon}.json"
    out_path.write_text(json.dumps(report, indent=2))
    console.print(f"[dim]Saved report -> {out_path}[/dim]")


if __name__ == "__main__":
    main()
