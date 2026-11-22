#!/usr/bin/env python3
"""
Deploy the best LLaMA-3.1-8B NONE LoRA checkpoint and run 4 CRUXEval evaluations:
  1. input  prediction  — none  reasoning  (--no-think)
  2. output prediction  — none  reasoning  (--no-think)
  3. input  prediction  — free  reasoning  (think allowed)
  4. output prediction  — free  reasoning  (think allowed)

Usage:
    uv run python run_crux_eval_none_lora.py
"""

import json
import os
import subprocess
import time
from dotenv import load_dotenv

MODEL_PREFIX = os.getenv("THESIS_MODEL_PREFIX", "")

load_dotenv()
ENV = os.environ.copy()

# ── Model ─────────────────────────────────────────────────────────────────────
# Best LLaMA-3.1-8B NONE LoRA: 22/422 on Codeforces test set
MODEL_DIR  = "llama31-8b-lora_expanded_merged_synthetic_successful_train_ascii_none_nothink_lora_32_32_lr_3e-5_bs_32_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98"
CHECKPOINT = "checkpoint-456"
S3_MODEL_PATH = (
    os.getenv("THESIS_S3_PREFIX", "")
    + f"/{MODEL_DIR}/{CHECKPOINT}"
)
SERVED_MODEL_NAME = f"{MODEL_PREFIX}l-n_rank_32_a_32_lr_3e-5_ep_2"
NAMESPACE = "mtl"

POLL_INTERVAL   = 30   # seconds between readiness checks
MAX_WAIT_MINUTES = 30

# ── 4 CRUXEval tasks ─────────────────────────────────────────────────────────
# (prompt_file, no_think, output_subdir_label)
TASKS = [
    ("input_few_shot_none.yaml",  True,  "input_few_shot_none/no_think"),
    ("output_few_shot_none.yaml", True,  "output_few_shot_none/no_think"),
    ("input_few_shot_free.yaml",  False, "input_few_shot_free/think"),
    ("output_few_shot_free.yaml", False, "output_few_shot_free/think"),
]
PROMPTS_DIR = os.path.join(os.getcwd(), "prompts", "cruxeval")
CRUXEVAL_RESULTS_DIR = os.path.join(os.getcwd(), "cruxeval_results")
MODEL_SUBDIR = f"lora/llama31-8b/none/{MODEL_DIR}/{CHECKPOINT}"


def _run(cmd: list[str], **kwargs) -> subprocess.CompletedProcess:
    print(f"  $ {' '.join(cmd)}", flush=True)
    kwargs.setdefault("env", ENV)
    return subprocess.run(cmd, **kwargs)


def deploy() -> None:
    _run([
        "inference-deployment", "create", "--",
        "--config-path", "configs/code_modeling",
        "--config-name", "example-10min",
        f"namespace={NAMESPACE}",
        f"model.served_model_name={SERVED_MODEL_NAME}",
        f"model.model_path={S3_MODEL_PATH}",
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
        print(f"    [{SERVED_MODEL_NAME}] not ready, retrying in {POLL_INTERVAL}s...", flush=True)
        time.sleep(POLL_INTERVAL)
    return False


def delete_deployment() -> None:
    proc = subprocess.Popen(
        ["inference-deployment", "delete", "-n", NAMESPACE, f"{SERVED_MODEL_NAME}/"],
        stdin=subprocess.PIPE, text=True, env=ENV,
    )
    proc.communicate(input="y\n")
    proc.wait()


def run_crux_task(prompt_file: str, no_think: bool, output_subdir: str) -> dict | None:
    prompt_path = os.path.join(PROMPTS_DIR, prompt_file)
    output_dir  = os.path.join(CRUXEVAL_RESULTS_DIR, output_subdir, MODEL_SUBDIR)
    os.makedirs(output_dir, exist_ok=True)

    # model name passed to run_crux_eval is the part after the model prefix
    model_name = SERVED_MODEL_NAME.removeprefix(MODEL_PREFIX)
    model_dir_arg = f"lora/llama31-8b/none/{MODEL_DIR}/{CHECKPOINT}"

    cmd = [
        "uv", "run", "python", "src/eval/run_crux_eval.py",
        "--model-name",  model_name,
        "--model-dir",   model_dir_arg,
        "--namespace",   NAMESPACE,
        "--prompt-path", prompt_path,
    ]
    if no_think:
        cmd.append("--no-think")

    _run(cmd, check=True)

    # parse scored_results.json written by the eval script
    scored_path = os.path.join(output_dir, "scored_results.json")
    if not os.path.exists(scored_path):
        print(f"  WARNING: scored_results.json not found at {scored_path}")
        return None
    with open(scored_path) as f:
        d = json.load(f)
    # CRUXEval scored_results has keys: raw_generations, raw_scored_generations, ...
    # accuracy is usually stored directly or we compute it
    if "accuracy" in d:
        return {"accuracy": d["accuracy"]}
    # Compute from raw_scored_generations
    scored = d.get("raw_scored_generations", {})
    if scored:
        flat = [v[0] for v in scored.values() if v]
        acc = sum(flat) / len(flat) if flat else 0.0
        return {"accuracy": acc, "correct": sum(flat), "total": len(flat)}
    return d


def main() -> None:
    print("=" * 70)
    print(f"Model:     {MODEL_DIR}/{CHECKPOINT}")
    print(f"Served as: {SERVED_MODEL_NAME}")
    print(f"S3 path:   {S3_MODEL_PATH}")
    print("=" * 70)

    print("\n[1/3] Deploying model...")
    deploy()

    print("\n[2/3] Waiting for litellm: ok...")
    if not wait_for_litellm():
        print("ERROR: model never became ready — aborting")
        delete_deployment()
        return

    print("\n[3/3] Running 4 CRUXEval tasks...\n")
    results = []
    try:
        for prompt_file, no_think, subdir in TASKS:
            label = f"{subdir}"
            print(f"\n--- {label} ---")
            stats = run_crux_task(prompt_file, no_think, subdir)
            results.append((label, stats))
    finally:
        print("\n[4/4] Deleting deployment...")
        delete_deployment()

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("CRUXEVAL RESULTS SUMMARY")
    print(f"Model: {MODEL_DIR}/{CHECKPOINT}")
    print("=" * 70)
    for label, stats in results:
        if stats is None:
            print(f"  {label:55s}  FAILED (no results)")
        elif "correct" in stats:
            acc_pct = stats["accuracy"] * 100
            print(f"  {label:55s}  {stats['correct']:3d}/{stats['total']}  ({acc_pct:.1f}%)")
        else:
            acc_pct = stats.get("accuracy", 0) * 100
            print(f"  {label:55s}  {acc_pct:.1f}%")
    print("=" * 70)


if __name__ == "__main__":
    main()
