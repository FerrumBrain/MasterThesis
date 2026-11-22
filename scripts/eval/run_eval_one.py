#!/usr/bin/env python3
"""
Deploy a single LoRA checkpoint to the cluster, wait for it to become ready,
run Codeforces evaluation on the VALIDATION set (NONE prompt, no-think mode),
then tear down the deployment.

Edit MODEL below and run:
    uv run python run_eval_one.py
"""

import json
import os
import subprocess
import time

from dotenv import load_dotenv

MODEL_PREFIX = os.getenv("THESIS_MODEL_PREFIX", "")

load_dotenv()
ENV = os.environ.copy()

# ── Configuration ──────────────────────────────────────────────────────────────
# Model fine-tuned directly on the validation set (sanity-check overfit run).
# 100 epochs, lr=3e-5, r32/a32, bs=64 — same val set used as both train and eval.
MODEL = (
    "llama31-8b-lora_sonnet_synthetic_v1_test_ascii_none_nothink_lora_32_32_lr_3e-5_bs_64_ep_100_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98"
    "/checkpoint-500"
)

NAMESPACE = "mtl"
S3_PREFIX = os.getenv("THESIS_S3_PREFIX", "")
SERVED_MODEL_NAME = f"{MODEL_PREFIX}eval-one"
POLL_INTERVAL = 30   # seconds between litellm status checks
MAX_WAIT_MINUTES = 20
# ──────────────────────────────────────────────────────────────────────────────


def _run(cmd: list[str], **kwargs) -> subprocess.CompletedProcess:
    print(f"  $ {' '.join(cmd)}", flush=True)
    kwargs.setdefault("env", ENV)
    return subprocess.run(cmd, **kwargs)


def deploy(model_path_s3: str) -> None:
    _run([
        "inference-deployment", "create", "--",
        "--config-path", "configs/code_modeling",
        "--config-name", "example-10min",
        f"namespace={NAMESPACE}",
        f"model.served_model_name={SERVED_MODEL_NAME}",
        f"model.model_path={model_path_s3}",
        "autoscaler.idle_seconds=6000",
    ], check=True)


def wait_for_litellm() -> bool:
    deadline = time.time() + MAX_WAIT_MINUTES * 60
    while time.time() < deadline:
        result = _run(
            ["inference-deployment", "list", "-n", NAMESPACE, "--check-litellm"],
            capture_output=True, text=True,
        )
        for line in result.stdout.splitlines():
            if SERVED_MODEL_NAME in line and "litellm: ok" in line:
                return True
        print(f"  [{SERVED_MODEL_NAME}] not ready yet, retrying in {POLL_INTERVAL}s...", flush=True)
        time.sleep(POLL_INTERVAL)
    return False


def run_eval(model_dir: str) -> None:
    model_name = SERVED_MODEL_NAME.removeprefix(MODEL_PREFIX)
    _run([
        "uv", "run", "python", "src/eval/run_codeforces_eval.py",
        "--reasoning-type", "NONE",
        "--model-name",     model_name,
        "--model-dir",      model_dir,
        "--namespace",      NAMESPACE,
        "--no-think",
        "--dataset-path", "data/codeforces/raw/self_repair_successful_test",
    ], check=True)


def delete_deployment() -> None:
    proc = subprocess.Popen(
        ["inference-deployment", "delete", "-n", NAMESPACE, f"{SERVED_MODEL_NAME}/"],
        stdin=subprocess.PIPE, text=True, env=ENV,
    )
    proc.communicate(input="y\n")
    proc.wait()


if __name__ == "__main__":
    name_part, checkpoint = MODEL.rsplit("/", 1)
    model_path_s3 = f"{S3_PREFIX}/{name_part}/{checkpoint}"
    # base_model extracted from prefix before first "-lora_"
    base_model = name_part.split("-lora_")[0]          # e.g. "llama31-8b"
    model_dir = f"fixed/lora/1-gpu/{base_model}/none/{name_part}/{checkpoint}"

    print(f"Model   : {MODEL}")
    print(f"S3 path : {model_path_s3}")
    print(f"Eval dir: codeforces_results/self_repair_successful_test/none_no_think/{model_dir}/")
    print()

    print("Deploying...")
    deploy(model_path_s3)

    print("Waiting for litellm: ok...")
    if not wait_for_litellm():
        print("ERROR: timed out — cleaning up")
        delete_deployment()
        raise RuntimeError(f"Model {SERVED_MODEL_NAME} never became ready")

    print("Running evaluation (val set, NONE prompt, no-think)...")
    try:
        run_eval(model_dir)
    finally:
        print("Deleting deployment...")
        delete_deployment()

    # Print summary
    summary_path = os.path.join(
        os.getcwd(), "codeforces_results",
        "self_repair_successful_test", "none_no_think", model_dir, "summary.json",
    )
    try:
        with open(summary_path) as f:
            s = json.load(f)
        print(f"\nResult: {s['problems_fully_solved']}/{s['num_samples']} solved "
              f"({s['solve_rate']:.4f})")
    except Exception as exc:
        print(f"\nCould not read summary: {exc}")
