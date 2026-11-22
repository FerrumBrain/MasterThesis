#!/usr/bin/env python3
"""
Evaluate raw LLaMA 3.1-8B on the 200-problem train subset (NONE prompt).
Deploy → eval → delete.

Usage:
    uv run python run_raw_on_train.py
"""

import os
import subprocess
import time
from dotenv import load_dotenv

MODEL_PREFIX = os.getenv("THESIS_MODEL_PREFIX", "")

load_dotenv()
ENV = os.environ.copy()

NAMESPACE        = "mtl"
RAW_MODEL_PATH   = "meta-llama/Llama-3.1-8B-Instruct"
SERVED_NAME      = f"{MODEL_PREFIX}llama31-raw"
MODEL_NAME       = "llama31-raw"
MODEL_DIR        = "raw/llama31-raw/train_200_none"
TRAIN_200_PATH   = "data/codeforces/train_200"
POLL_INTERVAL    = 30
MAX_WAIT_MINUTES = 25


def _run(cmd, **kwargs):
    print(f"  $ {' '.join(cmd)}", flush=True)
    kwargs.setdefault("env", ENV)
    return subprocess.run(cmd, **kwargs)


def deploy():
    _run([
        "inference-deployment", "create", "--",
        "--config-path", "configs/code_modeling",
        "--config-name", "example-10min",
        f"namespace={NAMESPACE}",
        f"model.served_model_name={SERVED_NAME}",
        f"model.model_path={RAW_MODEL_PATH}",
        "autoscaler.idle_seconds=6000",
    ], check=True)


def wait_for_litellm():
    deadline = time.time() + MAX_WAIT_MINUTES * 60
    while time.time() < deadline:
        result = _run(
            ["inference-deployment", "list", "-n", NAMESPACE, "--check-litellm"],
            capture_output=True, text=True,
        )
        for line in result.stdout.splitlines():
            if SERVED_NAME in line and "litellm: ok" in line:
                return True
        print(f"  [{SERVED_NAME}] not ready, retrying in {POLL_INTERVAL}s...", flush=True)
        time.sleep(POLL_INTERVAL)
    return False


def delete():
    proc = subprocess.Popen(
        ["inference-deployment", "delete", "-n", NAMESPACE, f"{SERVED_NAME}/"],
        stdin=subprocess.PIPE, text=True, env=ENV,
    )
    proc.communicate(input="y\n")
    proc.wait()


if __name__ == "__main__":
    print("Deploying raw LLaMA 3.1-8B...", flush=True)
    deploy()

    print("Waiting for litellm: ok...", flush=True)
    if not wait_for_litellm():
        print("ERROR: timed out waiting for model — cleaning up")
        delete()
        raise SystemExit(1)

    try:
        _run([
            "uv", "run", "python", "src/eval/run_codeforces_eval.py",
            "--reasoning-type", "NONE",
            "--model-name",     MODEL_NAME,
            "--model-dir",      MODEL_DIR,
            "--namespace",      NAMESPACE,
            "--dataset-path",   TRAIN_200_PATH,
        ], check=True)
    finally:
        print("Deleting deployment...", flush=True)
        delete()

    print("Done.", flush=True)
