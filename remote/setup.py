#!/usr/bin/env python3
"""Setup remote machines: sync code and install dependencies."""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
project_root_str = str(PROJECT_ROOT)
if project_root_str not in sys.path:
    sys.path.insert(0, project_root_str)

from remote.helpers import (
    load_workers,
    report_results,
    rsync_to,
    run_on_all,
    show_workers,
    ssh,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Setup remote machines")
    parser.add_argument("workers", nargs="*", help="Worker names, or 'all' (omit to list available)")
    return parser.parse_args()


def setup_worker(worker):
    ssh(worker, f"mkdir -p {worker.project_dir}", capture=True)
    rsync_to(
        worker,
        [
            str(PROJECT_ROOT / "src"),
            str(PROJECT_ROOT / "scripts"),
            str(PROJECT_ROOT / "pyproject.toml"),
            str(PROJECT_ROOT / "uv.lock"),
            str(PROJECT_ROOT / ".python-version"),
        ],
        f"{worker.project_dir}/",
        extra_args=["--exclude=__pycache__", "--quiet"],
        capture=True,
    )
    ssh(worker, (
        "apt-get update && "
        "apt-get install -y build-essential ca-certificates curl ranger htop pkg-config libssl-dev vim && "
        "command -v cargo >/dev/null 2>&1 || curl https://sh.rustup.rs -sSf | sh -s -- -y && "
        ". $HOME/.cargo/env && "
        "command -v cargo-binstall >/dev/null 2>&1 || cargo install cargo-binstall && "
        "command -v zellij >/dev/null 2>&1 || BINSTALL_DISABLE_TELEMETRY=true cargo binstall --no-confirm zellij && "
        "touch ~/.no_auto_tmux && "
        "command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh && "
        'if [ -f "$HOME/.local/bin/env" ]; then . "$HOME/.local/bin/env"; else export PATH="$HOME/.local/bin:$PATH"; fi && '
        f"cd {worker.project_dir} && "
        "uv sync --frozen && "
        "grep -qxF '. $HOME/.cargo/env' ~/.bashrc || echo '. $HOME/.cargo/env' >> ~/.bashrc && "
        'grep -qxF \'export PATH="$HOME/.local/bin:$PATH"\' ~/.bashrc || echo \'export PATH="$HOME/.local/bin:$PATH"\' >> ~/.bashrc && '
        f"grep -qxF '. {worker.project_dir}/.venv/bin/activate' ~/.bashrc || echo '. {worker.project_dir}/.venv/bin/activate' >> ~/.bashrc && "
        "grep -qxF 'alias py=python' ~/.bashrc || echo 'alias py=python' >> ~/.bashrc && "
        f"grep -qxF 'cd {worker.project_dir}' ~/.bashrc || echo 'cd {worker.project_dir}' >> ~/.bashrc"
    ), capture=True)


def main():
    args = parse_args()

    if not args.workers:
        show_workers()
        sys.exit(0)

    workers = load_workers(None if "all" in args.workers else args.workers)
    print(f"Setting up {len(workers)} worker(s): {[w.name for w in workers]}")
    results = run_on_all(workers, setup_worker, desc="setup")
    sys.exit(0 if report_results(results) else 1)


if __name__ == "__main__":
    main()
