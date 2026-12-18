#!/usr/bin/env python3
"""Provision Vast.ai instances and auto-generate config.py.

Usage:
    python remote/provision.py up                  # search & provision
    python remote/provision.py up --disk-gb 200    # request a larger root disk
    python remote/provision.py up --sort dlperf    # sort by DL perf
    python remote/provision.py up --sort dlperf_per_dollar  # sort by DL perf per dollar
    python remote/provision.py up --gpu RTX_5090   # filter by GPU type
    python remote/provision.py up --min-vram-gb 48 # require at least 48 GB VRAM
    python remote/provision.py up --min-ram-gb 256 # require at least 256 GB host RAM
    python remote/provision.py up --min-dlp-per-dollar 100  # require at least 100 DLP/$
    python remote/provision.py up --num-gpus 2     # require 2 GPUs per instance
    python remote/provision.py up --num-gpus any   # allow any GPU count
    python remote/provision.py ls                  # show running instances
    python remote/provision.py down                # tear down everything
    python remote/provision.py update-config       # regenerate config.py
"""

import argparse
import os
import sys
import time
from pathlib import Path
import requests

API = "https://console.vast.ai/api/v0"
CONFIG_PATH = Path(__file__).resolve().parent / "config.py"

IMAGE = "vastai/base-image:cuda-13.0.3-auto"

SORT_OPTIONS = {
    "price": ["dph_total", "asc"],
    "dlperf": ["dlperf", "desc"],
    "value": ["dlperf_per_dphtotal", "desc"],
    "dlperf_per_dollar": ["dlperf_per_dphtotal", "desc"],
    "dolar": ["dlperf_per_dphtotal", "desc"],
    "vram": ["gpu_ram", "desc"],
    "ram": ["cpu_ram", "desc"],
    "bw": ["gpu_mem_bw", "desc"],
}

FILTERS = {
    "reliability": {"gte": 0.95},
    "inet_down": {"gte": 1000},
    "inet_up": {"gte": 1000},
    "cpu_cores": {"gte": 32},
    "cpu_ram": {"gte": 99000},
    "gpu_ram": {"gt": 39000},
    "cuda_max_good": {"gte": 13.0},
    "num_gpus": {"eq": 1},
    "direct_port_count": {"gte": 1},
    "rentable": {"eq": True},
    "rented": {"eq": False},
    "verified": {"eq": True},
}

DEFAULT_MIN_VRAM_GB = 39
DEFAULT_MIN_RAM_GB = 99
DEFAULT_MIN_DLP_PER_DOLLAR = 100.0
DEFAULT_NUM_GPUS = FILTERS["num_gpus"]["eq"]
DEFAULT_NUM_GPUS_ARG = "__default__"
UP_HEADERS = (
    "",
    "GPU",
    "VRAM",
    "BW",
    "Cores",
    "RAM",
    "Down",
    "Up",
    "Rel",
    "CUDA",
    "DLPerf",
    "DLP/$",
    "Total",
    "Location",
)

# ── API helpers ──────────────────────────────────────────────────


def _api_key() -> str:
    key = os.environ.get("VAST_API_KEY")
    if key:
        return key.strip()
    for p in [Path.home() / ".config/vastai/vast_api_key", Path.home() / ".vast_api_key"]:
        if p.is_file():
            key = p.read_text().strip()
            if key:
                return key
    sys.exit("No API key. Set VAST_API_KEY or run: vastai set api-key <KEY>")


def _req(method: str, path: str, api_key: str, **kwargs) -> dict | list:
    resp = requests.request(
        method, f"{API}{path}",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        timeout=30, **kwargs,
    )
    resp.raise_for_status()
    return resp.json()


def _parse_sort(sort_str: str) -> list[list[str]]:
    keys = [k.strip() for k in sort_str.split(",")]
    order = []
    for k in keys:
        if k not in SORT_OPTIONS:
            sys.exit(f"Unknown sort key: {k}  (valid: {', '.join(SORT_OPTIONS)})")
        order.append(SORT_OPTIONS[k])
    return order


def _parse_num_gpus(value: str) -> int | None:
    raw = value.strip().lower()
    if raw == DEFAULT_NUM_GPUS_ARG:
        return DEFAULT_NUM_GPUS_ARG
    if raw == "any":
        return None
    try:
        num_gpus = int(raw)
    except ValueError:
        raise argparse.ArgumentTypeError("--num-gpus must be a positive integer or 'any'") from None
    if num_gpus <= 0:
        raise argparse.ArgumentTypeError("--num-gpus must be a positive integer or 'any'")
    return num_gpus


def _resolve_up_filters(args: argparse.Namespace) -> tuple[int, int | None, float, int | None]:
    min_vram_gb = args.min_vram_gb
    if min_vram_gb is None:
        min_vram_gb = 1 if args.all else DEFAULT_MIN_VRAM_GB

    min_ram_gb = getattr(args, "min_ram_gb", None)
    if min_ram_gb is None:
        min_ram_gb = None if args.all else DEFAULT_MIN_RAM_GB

    min_dlp_per_dollar = args.min_dlp_per_dollar
    if min_dlp_per_dollar is None:
        min_dlp_per_dollar = 0.0 if args.all else DEFAULT_MIN_DLP_PER_DOLLAR

    num_gpus = args.num_gpus
    if num_gpus == DEFAULT_NUM_GPUS_ARG:
        num_gpus = None if args.all else DEFAULT_NUM_GPUS

    return min_vram_gb, min_ram_gb, min_dlp_per_dollar, num_gpus


def _search(
    api_key: str,
    disk: int,
    sort: str,
    gpu: str | None = None,
    num_gpus: int | None = 1,
    min_vram_gb: int = DEFAULT_MIN_VRAM_GB,
    min_ram_gb: int | None = DEFAULT_MIN_RAM_GB,
    all_offers: bool = False,
) -> list[dict]:
    body = {
        "limit": 10000,
        "order": _parse_sort(sort),
        "allocated_storage": disk,
    }
    if not all_offers:
        body["type"] = "on-demand"
        body.update(FILTERS)
    body["gpu_ram"] = {"gte": min_vram_gb * 1000}
    if min_ram_gb is None:
        body.pop("cpu_ram", None)
    else:
        body["cpu_ram"] = {"gte": min_ram_gb * 1000}
    if num_gpus is None:
        body.pop("num_gpus", None)
    else:
        body["num_gpus"] = {"eq": num_gpus}
    if gpu:
        body["gpu_name"] = {"eq": gpu.replace("_", " ")}
    data = _req("POST", "/bundles/", api_key, json=body)
    offers = data.get("offers", data) if isinstance(data, dict) else data
    return offers if isinstance(offers, list) else [offers]


def _create(api_key: str, offer_id: int, disk: int, image: str) -> dict:
    return _req("PUT", f"/asks/{offer_id}/", api_key,
                json={"image": image, "disk": disk, "runtype": "ssh_direct"})


def _instances(api_key: str) -> list[dict]:
    data = _req("GET", "/instances/", api_key)
    return data.get("instances", []) if isinstance(data, dict) else data


def _destroy(api_key: str, iid: int) -> dict:
    return _req("DELETE", f"/instances/{iid}/", api_key)


def _ssh_info(inst: dict) -> tuple[str, int] | None:
    ports = inst.get("ports") or {}
    ssh = ports.get("22/tcp")
    if ssh:
        ip, port = inst.get("public_ipaddr"), ssh[0].get("HostPort")
        if ip and port:
            return ip, int(port)
    host, port = inst.get("ssh_host"), inst.get("ssh_port")
    if host and port:
        return host, int(port)
    return None


def _offer_total_dph(offer: dict, disk: int) -> float:
    gpu_dph = offer.get("dph_base", offer.get("dph_total", 0))
    disk_dph = offer.get("storage_cost", 0.15) * disk / 730
    return gpu_dph + disk_dph


def _offer_dlp_per_dollar(offer: dict, disk: int) -> float:
    total = _offer_total_dph(offer, disk)
    dlp = offer.get("dlperf", 0) or 0
    return dlp / total if total > 0 else 0


def _format_mb_per_sec_from_mbps(value: object) -> str:
    if value is None:
        return "?"
    try:
        return f"{float(value) / 8:.0f}"
    except (TypeError, ValueError):
        return "?"


def _format_percent(value: object) -> str:
    if value is None:
        return "?"
    try:
        return f"{float(value) * 100:.0f}%"
    except (TypeError, ValueError):
        return "?"


def _format_offer_row(row_label: str, offer: dict, disk: int) -> tuple[str, ...]:
    total = _offer_total_dph(offer, disk)
    dlp = offer.get("dlperf", 0) or 0
    dlp_dollar = _offer_dlp_per_dollar(offer, disk)
    return (
        row_label,
        f"{offer.get('num_gpus', '?')}×{offer.get('gpu_name', '?')}",
        f"{offer.get('gpu_ram', 0) / 1000:.0f} GB",
        f"{offer.get('gpu_mem_bw', 0):.0f}",
        f"{offer.get('cpu_cores', '?')}",
        f"{offer.get('cpu_ram', 0) / 1000:.0f} GB",
        _format_mb_per_sec_from_mbps(offer.get("inet_down")),
        _format_mb_per_sec_from_mbps(offer.get("inet_up")),
        _format_percent(offer.get("reliability")),
        f"{offer.get('cuda_max_good', '?')}",
        f"{dlp:.1f}",
        f"{dlp_dollar:.1f}",
        f"${total:.3f}/hr",
        offer.get("geolocation", "?"),
    )


# ── Table printer ────────────────────────────────────────────────


def _print_table(headers: tuple, rows: list[tuple]) -> None:
    display_headers = tuple("?" if header is None else str(header) for header in headers)
    display_rows = [tuple("?" if val is None else str(val) for val in row) for row in rows]

    widths = [len(h) for h in display_headers]
    for row in display_rows:
        for i, val in enumerate(row):
            widths[i] = max(widths[i], len(val))
    fmt = "  ".join(f"{{:<{w}}}" for w in widths)
    print("  " + fmt.format(*display_headers))
    print("  " + "  ".join("─" * w for w in widths))
    for row in display_rows:
        print("  " + fmt.format(*row))


# ── Commands ─────────────────────────────────────────────────────


def cmd_up(api_key: str, args: argparse.Namespace) -> None:
    min_vram_gb, min_ram_gb, min_dlp_per_dollar, num_gpus = _resolve_up_filters(args)
    if args.disk <= 0:
        sys.exit("Disk size must be a positive integer number of GB.")
    if min_vram_gb <= 0:
        sys.exit("Minimum VRAM must be a positive integer number of GB.")
    if min_ram_gb is not None and min_ram_gb <= 0:
        sys.exit("Minimum RAM must be a positive integer number of GB.")
    if min_dlp_per_dollar < 0:
        sys.exit("Minimum DLP/$ must be non-negative.")
    if num_gpus is not None and num_gpus <= 0:
        sys.exit("GPU count must be a positive integer.")

    gpu_msg = f", gpu: {args.gpu}" if args.gpu else ""
    gpu_count_msg = "any GPU count" if num_gpus is None else f"{num_gpus} GPU(s)"
    print(f"Searching for offers (sort: {args.sort}{gpu_msg}) ...")
    if args.all:
        ram_msg = f", ≥{min_ram_gb} GB RAM" if min_ram_gb is not None else ""
        print(f"  Filters: {gpu_count_msg}{ram_msg}, ≥{min_vram_gb} GB VRAM, requested disk {args.disk} GB, no built-in constraints")
    else:
        cores = FILTERS.get("cpu_cores", {}).get("gte", "?")
        inet = FILTERS.get("inet_down", {}).get("gte", "?")
        ram_msg = f"≥{min_ram_gb} GB RAM" if min_ram_gb is not None else "any RAM"
        print(f"  Filters: {gpu_count_msg}, ≥{cores} cores, {ram_msg}, ≥{min_vram_gb} GB VRAM, ≥{inet} Mbps")
    offers = _search(
        api_key,
        args.disk,
        args.sort,
        gpu=args.gpu,
        num_gpus=num_gpus,
        min_vram_gb=min_vram_gb,
        min_ram_gb=min_ram_gb,
        all_offers=args.all,
    )
    if not offers:
        sys.exit("No matching offers found.")

    unfiltered_count = len(offers)
    offers = [o for o in offers if _offer_dlp_per_dollar(o, args.disk) >= min_dlp_per_dollar]
    if not offers:
        sys.exit(f"No matching offers found at or above {min_dlp_per_dollar:.1f} DLP/$.")

    filtered_msg = f", ignored {unfiltered_count - len(offers)} below {min_dlp_per_dollar:.1f} DLP/$"
    print(f"  {len(offers)} offer(s){filtered_msg}, disk: {args.disk} GB\n")

    offer_by_row = {}
    row_by_id = {}
    rows = []
    for i, o in enumerate(offers, 1):
        offer_by_row[i] = o
        rows.append(_format_offer_row(f"{i})", o, args.disk))
        row_by_id[o["id"]] = rows[-1]

    _print_table(UP_HEADERS, rows)

    print(f"\nPick row(s) to provision (e.g. '1' or '1,3,5'):")
    choice = input("> ").strip()
    if not choice:
        sys.exit("No selection.")
    try:
        selected = [offer_by_row[int(r.strip())] for r in choice.split(",") if int(r.strip()) in offer_by_row]
    except (ValueError, KeyError):
        sys.exit("Invalid input.")
    if not selected:
        sys.exit("No valid selections.")

    # Cost summary
    total_cost = 0.0
    for o in selected:
        total_cost += _offer_total_dph(o, args.disk)

    sel_rows = [row_by_id[o["id"]] for o in selected if o["id"] in row_by_id]
    print()
    _print_table(UP_HEADERS, sel_rows)
    print(f"\n  {len(selected)} instance(s): ${total_cost:.3f}/hr (${total_cost * 24:.2f}/day)")

    if input("  Proceed? [y/N] ").strip().lower() != "y":
        sys.exit("Aborted.")

    # Create & wait
    ids = []
    for o in selected:
        print(f"  Creating from offer #{o['id']} ...")
        r = _create(api_key, o["id"], args.disk, args.image)
        if r.get("success"):
            ids.append(r["new_contract"])
            print(f"    → instance {r['new_contract']}")
        else:
            print(f"    Failed: {r}")

    if not ids:
        sys.exit("No instances created.")

    print(f"\nWaiting for {len(ids)} instance(s) ...")
    ready = _wait(api_key, ids, args.timeout)
    if ready:
        # Write config for ALL running instances, not just new ones
        all_running = [i for i in _instances(api_key) if i.get("actual_status") == "running"]
        _write_config(all_running)

        # Show ls-style table for the new instances
        existing = _read_existing_config()
        id_to_name = {iid: w["name"] for iid, w in existing.items()}
        new_set = set(ids)
        new_running = [i for i in all_running if i["id"] in new_set]
        ls_rows = []
        for inst in new_running:
            gpu_dph = inst.get("dph_total", 0)
            dlp = inst.get("dlperf", 0) or 0
            dlp_dollar = dlp / gpu_dph if gpu_dph > 0 else 0
            mem_used = inst.get("mem_usage", 0) or 0
            mem_limit = inst.get("mem_limit", 0) or 0
            ls_rows.append((
                id_to_name.get(inst["id"], "?"),
                str(inst["id"]),
                inst.get("actual_status", "?"),
                inst.get("gpu_name", "?"),
                f"{inst.get('gpu_ram', 0) / 1000:.0f} GB",
                f"{inst.get('gpu_mem_bw', 0):.0f}",
                f"{inst.get('cpu_cores', '?')}",
                f"{dlp:.1f}",
                f"{dlp_dollar:.1f}",
                f"${gpu_dph:.3f}/hr",
                inst.get("geolocation", "?"),
                "   ",
                f"{inst.get('gpu_util', 0) or 0:.0f}%",
                f"{inst.get('gpu_temp', 0) or 0:.0f}°C",
                f"{inst.get('cpu_util', 0) or 0:.0f}%",
                f"{mem_used:.0f}/{mem_limit:.0f} GB",
            ))
        print()
        _print_table(("Name", "ID", "Status", "GPU", "VRAM", "BW", "Cores", "DLPerf", "DLP/$", "Total", "Location", "   ", "GPU%", "Temp", "CPU%", "RAM"), ls_rows)

        print(f"\nDone! Next: python remote/setup.py all")
    else:
        sys.exit("No instances became ready.")


def _format_wait_status(inst: dict | None) -> str:
    if not inst:
        return "not listed yet"
    status = inst.get("actual_status") or "pending"
    lines = [line.strip() for line in (inst.get("status_msg") or "").splitlines() if line.strip()]
    if not lines:
        return status
    last_line = lines[-1]
    if len(last_line) > 80:
        last_line = last_line[:77] + "..."
    return f"{status}: {last_line}"


def _wait(api_key: str, ids: list[int], timeout: int) -> list[dict]:
    start = time.time()
    ready = {}
    while len(ready) < len(ids):
        if time.time() - start > timeout:
            pending_ids = [str(iid) for iid in ids if iid not in ready]
            print(f"  Timeout ({timeout}s) — {len(ready)}/{len(ids)} ready")
            print(f"  Pending instance(s) may still be loading on Vast.ai: {' '.join(pending_ids)}")
            print("  Run `provision.py ls` to check status, `provision.py update-config` once running, or `provision.py down <id>` to destroy.")
            break
        by_id = {i["id"]: i for i in _instances(api_key)}
        for iid in ids:
            if iid in ready:
                continue
            inst = by_id.get(iid)
            if inst and inst.get("actual_status") == "running" and _ssh_info(inst):
                ready[iid] = inst
                conn = _ssh_info(inst)
                print(f"    {iid} ready @ {conn[0]}:{conn[1]}")
        if len(ready) < len(ids):
            elapsed = int(time.time() - start)
            details = ", ".join(
                f"{iid} [{_format_wait_status(by_id.get(iid))}]"
                for iid in ids
                if iid not in ready
            )
            print(f"    {len(ids) - len(ready)} pending ({elapsed}s) — {details}")
            time.sleep(15)
    return list(ready.values())


def cmd_ls(api_key: str, _args: argparse.Namespace) -> None:
    instances = _instances(api_key)
    if not instances:
        return print("No instances.")
    existing = _read_existing_config()
    id_to_name = {iid: w["name"] for iid, w in existing.items()}
    rows = []
    for inst in instances:
        conn = _ssh_info(inst)
        gpu_dph = inst.get("dph_total", 0)
        dlp = inst.get("dlperf", 0) or 0
        dlp_dollar = dlp / gpu_dph if gpu_dph > 0 else 0
        mem_used = inst.get("mem_usage", 0) or 0
        mem_limit = inst.get("mem_limit", 0) or 0
        rows.append((
            id_to_name.get(inst["id"], "?"),
            str(inst["id"]),
            inst.get("actual_status", "?"),
            inst.get("gpu_name", "?"),
            f"{inst.get('gpu_ram', 0) / 1000:.0f} GB",
            f"{inst.get('gpu_mem_bw', 0):.0f}",
            f"{inst.get('cpu_cores', '?')}",
            f"{dlp:.1f}",
            f"{dlp_dollar:.1f}",
            f"${gpu_dph:.3f}/hr",
            inst.get("geolocation", "?"),
            "   ",
            f"{inst.get('gpu_util', 0) or 0:.0f}%",
            f"{inst.get('gpu_temp', 0) or 0:.0f}°C",
            f"{inst.get('cpu_util', 0) or 0:.0f}%",
            f"{mem_used:.0f}/{mem_limit:.0f} GB",
        ))
    _print_table(("Name", "ID", "Status", "GPU", "VRAM", "BW", "Cores", "DLPerf", "DLP/$", "Total", "Location", "   ", "GPU%", "Temp", "CPU%", "RAM"), rows)


def cmd_down(api_key: str, args: argparse.Namespace) -> None:
    all_instances = _instances(api_key)
    if not all_instances:
        return print("No instances.")

    # Map config name → instance via instance_id
    existing = _read_existing_config()
    id_to_name = {iid: w["name"] for iid, w in existing.items()}

    def _inst_rows(insts: list[dict]) -> list[tuple]:
        rows = []
        for i in insts:
            gpu_dph = i.get("dph_total", 0)
            dlp = i.get("dlperf", 0) or 0
            dlp_dollar = dlp / gpu_dph if gpu_dph > 0 else 0
            mem_used = i.get("mem_usage", 0) or 0
            mem_limit = i.get("mem_limit", 0) or 0
            rows.append((
                id_to_name.get(i["id"], "?"),
                str(i["id"]),
                i.get("actual_status", "?"),
                i.get("gpu_name", "?"),
                f"{i.get('gpu_ram', 0) / 1000:.0f} GB",
                f"{i.get('gpu_mem_bw', 0):.0f}",
                f"{i.get('cpu_cores', '?')}",
                f"{dlp:.1f}",
                f"{dlp_dollar:.1f}",
                f"${gpu_dph:.3f}/hr",
                i.get("geolocation", "?"),
                "   ",
                f"{i.get('gpu_util', 0) or 0:.0f}%",
                f"{i.get('gpu_temp', 0) or 0:.0f}°C",
                f"{i.get('cpu_util', 0) or 0:.0f}%",
                f"{mem_used:.0f}/{mem_limit:.0f} GB",
            ))
        return rows

    headers = ("Name", "ID", "Status", "GPU", "VRAM", "BW", "Cores", "DLPerf", "DLP/$", "Total", "Location", "   ", "GPU%", "Temp", "CPU%", "RAM")

    if not args.name:
        _print_table(headers, _inst_rows(all_instances))
        sys.exit("\nUsage: provision.py down <id ...> | all")

    if "all" in args.name:
        targets = all_instances
    else:
        id_to_inst = {str(inst["id"]): inst for inst in all_instances}
        targets = []
        for n in args.name:
            if n in id_to_inst:
                targets.append(id_to_inst[n])
            else:
                print(f"  Unknown instance: {n}")
        if not targets:
            sys.exit("No matching instances.")

    _print_table(headers, _inst_rows(targets))
    if input(f"\nDestroy {len(targets)} instance(s)? [y/N] ").strip().lower() != "y":
        return print("Aborted.")
    for i in targets:
        try:
            _destroy(api_key, i["id"])
            name = id_to_name.get(i["id"])
            label = f"{name} ({i['id']})" if name else str(i["id"])
            print(f"  Destroyed {label}")
        except Exception as e:
            print(f"  Failed {i['id']}: {e}")

    # Update config to reflect remaining instances
    remaining = [i for i in _instances(api_key) if i.get("actual_status") == "running"]
    if remaining:
        _write_config(remaining)
    elif CONFIG_PATH.is_file():
        _write_config([])
        print("  Config cleared (no running instances)")


def cmd_update_config(api_key: str, _args: argparse.Namespace) -> None:
    running = [i for i in _instances(api_key) if i.get("actual_status") == "running"]
    if not running:
        sys.exit("No running instances.")
    _write_config(running)


def _read_existing_config() -> dict[int, dict]:
    """Parse existing config.py to get instance_id → worker dict mappings."""
    mapping: dict[int, dict] = {}
    if not CONFIG_PATH.is_file():
        return mapping
    try:
        ns: dict = {}
        exec(CONFIG_PATH.read_text(), ns)
        seen_names: set[str] = set()
        for w in ns.get("WORKERS", []):
            name = w["name"]
            if name in seen_names:
                sys.exit(f"Duplicate worker name '{name}' in {CONFIG_PATH}")
            seen_names.add(name)
            iid = w.get("instance_id")
            if iid is not None:
                mapping[int(iid)] = w
    except SystemExit:
        raise
    except Exception:
        pass
    return mapping


def _write_config(instances: list[dict]) -> None:
    existing = _read_existing_config()
    used_names = {w["name"] for w in existing.values()}

    # Assign names: preserve existing by instance_id, allocate next free letter for new
    entries = []
    for inst in instances:
        conn = _ssh_info(inst)
        if not conn:
            print(f"  Warning: {inst.get('id')} has no SSH info, skipping")
            continue
        host, port = conn
        iid = inst["id"]
        prev = existing.get(iid)
        name = prev["name"] if prev else None
        if not name:
            for c in (chr(ord("a") + j) for j in range(26)):
                if c not in used_names:
                    name = c
                    break
            else:
                name = f"w{len(entries)}"
        used_names.add(name)
        entries.append((name, host, port, iid, inst.get("gpu_name", "?")))

    # Sort by name for stable output
    entries.sort(key=lambda e: e[0])

    workers = []
    for name, host, port, iid, gpu in entries:
        workers.append(
            f'    {{"name": "{name}", "host": "{host}", "port": {port:<6}, "user": "root", "instance_id": {iid}}},  # {gpu}'
        )
    CONFIG_PATH.write_text(
        '"""\nMulti-machine worker inventory.\n\n'
        'Auto-generated by remote/provision.py — safe to edit manually.\n"""\n\n'
        '# fmt: off\nWORKERS = [\n' + "\n".join(workers) + '\n]\n# fmt: on\n\n'
        'PROJECT_NAME = "mario"\n'
    )
    print(f"\nWrote {CONFIG_PATH} with {len(workers)} worker(s)")


# ── CLI ──────────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Vast.ai instance manager",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
examples:
  provision.py up                       Search & provision instances
    provision.py up --disk-gb 200         Request a 200 GB root disk
    provision.py up --all                Show all offers that satisfy the requested disk size
  provision.py up --gpu RTX_5090        Only show RTX 5090 offers
    provision.py up --min-vram-gb 48      Only show offers with at least 48 GB VRAM
    provision.py up --min-ram-gb 256      Only show offers with at least 256 GB host RAM
        provision.py up --num-gpus 2          Only show 2-GPU offers
        provision.py up --num-gpus any        Allow any GPU count
  provision.py up --sort dlperf         Sort by DL performance
  provision.py ls                       List all running instances with stats
  provision.py down 32920182            Destroy instance by ID
  provision.py down 32920182 32927114   Destroy multiple instances
  provision.py down all                 Destroy all instances
  provision.py update-config            Regenerate config.py from running instances

sort keys (comma-separated):
    price    Total $/hr ascending
  dlperf   DL performance descending
    value    DL perf per dollar descending (default)
    dlperf_per_dollar  DL perf per dollar descending (default)
    dolar    Alias for DL perf per dollar descending
  vram     GPU memory descending
  ram      Host CPU RAM descending
  bw       GPU memory bandwidth descending
""",
    )
    sub = parser.add_subparsers(dest="cmd")

    up = sub.add_parser("up", help="Search & provision instances",
                        description="Search Vast.ai for GPU offers matching filters, display results, and provision selected instances.")
    up.add_argument(
        "--disk",
        "--disk-gb",
        dest="disk",
        type=int,
        default=50,
        metavar="GB",
        help="Requested root disk size in GB (default: 50)",
    )
    up.add_argument("--image", default=IMAGE, help=f"Docker image (default: {IMAGE})")
    up.add_argument("--timeout", type=int, default=600, help="Seconds to wait for instances to become ready (default: 600)")
    up.add_argument("--all", action="store_true", help="Show all offers for the requested disk size by disabling built-in defaults like on-demand-only, CPU/network floors, and verification filters")
    up.add_argument("--sort", default="dlperf_per_dollar",
                    help="Sort keys, comma-separated: price,dlperf,value,dlperf_per_dollar,dolar,vram,ram,bw (default: dlperf_per_dollar)")
    up.add_argument("--gpu", default=None, help="Filter by GPU type, e.g. RTX_5090, RTX_4090")
    up.add_argument("--min-vram-gb", type=int, default=None, metavar="GB", help="Minimum GPU VRAM in GB (default: 39, or 1 with --all)")
    up.add_argument(
        "--min-ram-gb",
        "--min-ram",
        dest="min_ram_gb",
        type=int,
        default=None,
        metavar="GB",
        help="Minimum host CPU RAM in GB (default: 99, or no minimum with --all)",
    )
    up.add_argument("--min-dlp-per-dollar", type=float, default=None, metavar="DLP/$", help="Minimum DL performance per dollar to show (default: 100, or 0 with --all)")
    up.add_argument("--num-gpus", type=_parse_num_gpus, default=DEFAULT_NUM_GPUS_ARG, help="Require this many GPUs per instance, or 'any' to disable the filter (default: 1, or any with --all)")

    sub.add_parser("ls", help="List instances",
                   description="Show all Vast.ai instances with hardware specs and live usage stats.")

    down = sub.add_parser("down", help="Destroy instances",
                          description="Destroy one or more instances by ID. Run with no args to see available instances.")
    down.add_argument("name", nargs="*", help="Instance ID(s) to destroy, or 'all'")

    sub.add_parser("update-config", help="Regenerate config.py",
                   description="Regenerate remote/config.py from all currently running instances.")

    args = parser.parse_args()
    if not args.cmd:
        parser.print_help()
        sys.exit(1)
    return args


def main() -> None:
    args = parse_args()

    key = _api_key()
    {"up": cmd_up, "ls": cmd_ls, "down": cmd_down, "update-config": cmd_update_config}[args.cmd](key, args)


if __name__ == "__main__":
    main()
