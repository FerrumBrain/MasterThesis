#!/usr/bin/env python3
"""
Batch Codeforces evaluation with the FREE reasoning prompt.

Identical flow to run_batch_eval.py — deploy → eval → delete — but every model
is evaluated with --reasoning-type FREE (prompt_FREE_reasoning.yaml) regardless
of what it was trained on.  This lets us measure how well each fine-tuned model
generalises when allowed to reason in any format.

Results land in:
  codeforces_results/free_think/<model_dir>/

Up to MAX_CONCURRENT models run in parallel.

Usage:
    uv run python run_batch_eval_free.py          # runs all MODELS below
    uv run python run_batch_eval_free.py \\
        llama31-8b-lora_sonnet_synthetic_v1_train_ascii_ast_think_lora_32_32_lr_3e-5_bs_32_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-454
"""

import json
import os
import sys

# Re-use all shared helpers from run_batch_eval so there's no duplication.
from run_batch_eval import (  # noqa: E402
    ENV,
    NAMESPACE,
    S3_PREFIX,
    POLL_INTERVAL,
    MAX_WAIT_MINUTES,
    parse_model_name,
    build_served_model_name,
    deploy,
    wait_for_litellm,
    delete_deployment,
    _run,
)
from concurrent.futures import ThreadPoolExecutor, as_completed

NAMESPACE = os.getenv("THESIS_NAMESPACE", "")

MODEL_PREFIX = os.getenv("THESIS_MODEL_PREFIX", "")

MAX_CONCURRENT = 5

# HuggingFace path for the raw (unfinetuned) LLaMA 3.1-8B-Instruct model.
RAW_MODEL_PATH = "meta-llama/Llama-3.1-8B-Instruct"

# Raw models to evaluate: (served_model_name, model_dir, label)
# Deployed fresh (deploy → eval → delete), same as LoRA models.
RAW_MODELS: list[tuple[str, str, str]] = [
    (f"{MODEL_PREFIX}llama31-raw-free", "raw/llama31-raw/free_prompt", "raw LLaMA 3.1-8B"),
]


# ── Override: always use FREE prompt, ignore training modality ──────────────
def _summary_path(parsed: dict) -> str:
    model_dir = (
        f"fixed/lora/1-gpu/{parsed['base_model']}/{parsed['reasoning_key']}"
        f"/{parsed['name_part']}/{parsed['checkpoint']}"
    )
    return os.path.join(os.getcwd(), "codeforces_results", "free_think", model_dir, "summary.json")


def run_eval(parsed: dict, served_model_name: str) -> None:
    model_dir = (
        f"fixed/lora/1-gpu/{parsed['base_model']}/{parsed['reasoning_key']}"
        f"/{parsed['name_part']}/{parsed['checkpoint']}"
    )
    model_name = served_model_name.removeprefix(MODEL_PREFIX)

    _run([
        "uv", "run", "python", "src/eval/run_codeforces_eval.py",
        "--reasoning-type", "FREE",
        "--model-name",     model_name,
        "--model-dir",      model_dir,
        "--namespace",      NAMESPACE,
        "--eval-on-test",
    ], check=True)


# ── Raw model orchestration (deploy → eval → delete, same as LoRA) ──────────
def process_raw_model(served_model_name: str, model_dir: str, label: str) -> str:
    log = lambda msg: print(f"[{label}] {msg}", flush=True)

    summary_file = os.path.join(os.getcwd(), "codeforces_results", "free_think", model_dir, "summary.json")
    if os.path.exists(summary_file):
        log(f"Already evaluated: {summary_file}  (skipping)")
        with open(summary_file) as f:
            s = json.load(f)
        return f"skipped — solved={s['problems_fully_solved']}/{s['num_samples']} solve_rate={s['solve_rate']:.4f}"

    log("Deploying...")
    deploy(RAW_MODEL_PATH, served_model_name)

    log("Waiting for litellm: ok...")
    if not wait_for_litellm(served_model_name):
        log("ERROR: timed out — cleaning up")
        delete_deployment(served_model_name)
        raise RuntimeError(f"Model {served_model_name} never became ready")

    model_name = served_model_name.removeprefix(MODEL_PREFIX)
    log("Running FREE-prompt evaluation...")
    try:
        _run([
            "uv", "run", "python", "src/eval/run_codeforces_eval.py",
            "--reasoning-type", "FREE",
            "--model-name",     model_name,
            "--model-dir",      model_dir,
            "--namespace",      NAMESPACE,
            "--eval-on-test",
        ], check=True)
    finally:
        log("Deleting deployment...")
        delete_deployment(served_model_name)

    try:
        with open(summary_file) as f:
            s = json.load(f)
        stats = f"solved={s['problems_fully_solved']}/{s['num_samples']}  solve_rate={s['solve_rate']:.4f}"
    except Exception as exc:
        stats = f"summary unavailable ({exc})"

    log(f"Done! {stats}")
    return stats


# ── Per-model orchestration ──────────────────────────────────────────────────
def process_model(full_name: str) -> str:
    tag = full_name.split("/")[-1]
    log = lambda msg: print(f"[{tag}] {msg}", flush=True)

    parsed            = parse_model_name(full_name)
    served_model_name = build_served_model_name(parsed)
    model_path_s3     = f"{S3_PREFIX}/{parsed['name_part']}/{parsed['checkpoint']}"

    log(f"served_model_name = {served_model_name}")
    log(f"s3_path           = {model_path_s3}")
    log(f"training modality = {parsed['reasoning_type']} (eval will use FREE)")

    # Resume guard
    summary_file = _summary_path(parsed)
    if os.path.exists(summary_file):
        log(f"Already evaluated: {summary_file}  (skipping)")
        with open(summary_file) as f:
            s = json.load(f)
        return (
            f"skipped — solved={s['problems_fully_solved']}/{s['num_samples']}"
            f" solve_rate={s['solve_rate']:.4f}"
        )

    log("Deploying...")
    deploy(model_path_s3, served_model_name)

    log("Waiting for litellm: ok...")
    if not wait_for_litellm(served_model_name):
        log("ERROR: timed out — cleaning up")
        delete_deployment(served_model_name)
        raise RuntimeError(f"Model {served_model_name} never became ready")

    log("Running FREE-prompt evaluation...")
    try:
        run_eval(parsed, served_model_name)
    finally:
        log("Deleting deployment...")
        delete_deployment(served_model_name)

    try:
        with open(summary_file) as f:
            s = json.load(f)
        stats = (
            f"solved={s['problems_fully_solved']}/{s['num_samples']}"
            f"  solve_rate={s['solve_rate']:.4f}"
        )
    except Exception as exc:
        stats = f"summary unavailable ({exc})"

    log(f"Done! {stats}")
    return stats


# ── Models: best checkpoint per modality (matches CRUXEval tab:crux_results) ─
# Modality                  | Best CF config             | CF solved
MODELS: list[str] = [
    # NONE fine-tuned (primary baseline for free-prompt transfer)
    "llama31-8b-lora_expanded_merged_synthetic_successful_train_ascii_none_nothink_lora_32_32_lr_3e-5_bs_32_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-456",             # NONE  ep=2  22/422
    # AST / CAST
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_ast_think_lora_32_32_lr_3e-5_bs_32_ep_7_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1589",                               # AST  single-step ep=7  13/422
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_cast_two_step_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1135",                          # CAST two-step ep=5 mh=F 15/422
    # Runtime traces
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_runtime_think_lora_32_32_lr_3e-5_bs_32_ep_7_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1519",                          # RUNTIME single-step ep=7  18/422
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_runtime_two_step_lora_32_32_lr_3e-5_bs_64_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-545",                        # RUNTIME two-step ep=5 mh=F 18/422
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_runtime_truncated_think_lora_32_32_lr_3e-5_bs_32_ep_7_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1519",                # RUNTIME_TRUNC single-step ep=7  19/422
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_runtime_saturated_two_step_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1085",             # RUNTIME_SAT two-step ep=5 mh=F 21/422
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_runtime_loops_two_step_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1085",                 # RUNTIME_LOOPS two-step ep=5 mh=F 18/422
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_runtime_loops_two_step_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98_mh/checkpoint-1085",              # RUNTIME_LOOPS two-step ep=5 mh=T 18/422
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_runtime_vars_two_step_lora_16_32_lr_3e-5_bs_32_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98_mh/checkpoint-434",                # RUNTIME_VARS two-step ep=2 mh=T 16/422
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_runtime_combined_two_step_lora_32_32_lr_3e-5_bs_64_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-218",               # RUNTIME_COMB two-step ep=2 mh=F 18/422
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_runtime_combined_two_step_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98_mh/checkpoint-1085",           # RUNTIME_COMB two-step ep=5 mh=T 18/422
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_runtime_combined_two_step_lora_32_32_lr_3e-5_bs_32_ep_7_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1519",              # RUNTIME_COMB two-step ep=7 mh=F 18/422
    # Control flow graphs
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_cfg_think_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1130",                              # CFG single-step ep=5  14/422
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_cfg_struct_think_lora_32_32_lr_3e-5_bs_32_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-452",                        # CFG_STRUCT single-step ep=2  16/422
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_cfg_levels_two_step_lora_32_32_lr_3e-5_bs_64_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-226",                     # CFG_LEVELS two-step ep=2 mh=F 14/422
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_cfg_struct_full_two_step_lora_32_32_lr_3e-5_bs_64_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-226",                # CFG_SF two-step ep=2 mh=F  16/422
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_cfg_levels_struct_full_think_lora_32_32_lr_3e-5_bs_32_ep_10_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-2260",          # CFG_LSF single-step ep=10  12/422
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_cfg_levels_struct_full_two_step_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98_mh/checkpoint-1130",    # CFG_LSF two-step ep=5 mh=T 12/422
]


if __name__ == "__main__":
    raw_only = "--raw-only" in sys.argv
    cli_args = [a for a in sys.argv[1:] if a != "--raw-only"]

    if raw_only:
        model_names = []
        raw_models  = RAW_MODELS
    else:
        model_names = cli_args or MODELS
        raw_models  = RAW_MODELS

    if not model_names and not raw_models:
        print(__doc__)
        sys.exit(1)

    total = len(model_names) + len(raw_models)
    print(f"Queued {total} model(s) for FREE-prompt eval "
          f"({len(raw_models)} raw/persistent + {len(model_names)} LoRA), "
          f"max {MAX_CONCURRENT} concurrent.\n")

    results: list[tuple[str, str]] = []

    with ThreadPoolExecutor(max_workers=MAX_CONCURRENT) as executor:
        futures: dict = {}
        for name in model_names:
            futures[executor.submit(process_model, name)] = name
        for (sname, mdir, label) in raw_models:
            key = f"[raw] {label}"
            futures[executor.submit(process_raw_model, sname, mdir, label)] = key

        for future in as_completed(futures):
            name = futures[future]
            try:
                stats = future.result()
                line  = f"[DONE] {name}  |  {stats}"
            except Exception as exc:
                line  = f"[FAIL] {name}  |  {exc}"
            print(f"\n{line}", flush=True)
            results.append((name, line))

    print("\n" + "=" * 80)
    print("FINAL SUMMARY  (FREE prompt)")
    print("=" * 80)
    for _, line in results:
        print(line)
    print("=" * 80)
