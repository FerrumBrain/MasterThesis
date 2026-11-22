#!/usr/bin/env python3
"""
Wait until no matching deployments are running, then exec the given command.

Usage:
    uv run python wait_and_run.py <command> [args...]

Examples:
    uv run python wait_and_run.py uv run python run_batch_eval.py
    uv run python wait_and_run.py uv run python run_batch_eval_free.py
    uv run python wait_and_run.py uv run python run_gepa_codeforces_eval.py ast cast

The script polls every 60 s and prints a status line each time a deployment
is still active.  Once the cluster is clear it exec()s the command so that
it replaces this process (signals, exit code, etc. pass through naturally).
"""

import os
import subprocess
import sys
import time
MODEL_PREFIX = os.getenv("THESIS_MODEL_PREFIX", "")


NAMESPACE        = "mtl"
POLL_INTERVAL    = 60   # seconds between checks
CLEAR_REQUIRED   = 30 * 60  # seconds of continuous silence required before launch


def active_deployments() -> list[str]:
    """Return lines from `inference-deployment list` that contain the configured model prefix."""
    result = subprocess.run(
        ["inference-deployment", "list", "-n", NAMESPACE],
        capture_output=True, text=True,
    )
    return [l for l in result.stdout.splitlines() if MODEL_PREFIX and MODEL_PREFIX in l]


if __name__ == "__main__":
    print(f"Waiting for all matching deployments in namespace '{NAMESPACE}' to be gone")
    print(f"for {CLEAR_REQUIRED // 60} consecutive minutes...")

    clear_since: float | None = None  # timestamp when cluster first went empty

    while True:
        active = active_deployments()
        now = time.time()

        if active:
            if clear_since is not None:
                print(f"[{time.strftime('%H:%M:%S')}] Deployment appeared again — resetting timer.")
            clear_since = None
            print(f"[{time.strftime('%H:%M:%S')}] {len(active)} deployment(s) still active:")
            for line in active:
                print(f"  {line}")
            print(f"  → retrying in {POLL_INTERVAL}s\n")
        else:
            if clear_since is None:
                clear_since = now
                print(f"[{time.strftime('%H:%M:%S')}] Cluster clear — starting {CLEAR_REQUIRED // 60}-minute timer.")
            else:
                elapsed = now - clear_since
                remaining = CLEAR_REQUIRED - elapsed
                if remaining <= 0:
                    print(f"[{time.strftime('%H:%M:%S')}] Cluster clear for {CLEAR_REQUIRED // 60} min. Starting command...\n")
                    break
                print(f"[{time.strftime('%H:%M:%S')}] Still clear — {int(remaining // 60)}m {int(remaining % 60)}s remaining.")

        time.sleep(POLL_INTERVAL)
