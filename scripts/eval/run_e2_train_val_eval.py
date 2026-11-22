#!/usr/bin/env python3
"""
E2 — Pass@1 on Training Subset and Validation Set.

Deploys each model, runs evaluation on BOTH:
  1. A 200-problem random subset of the training set (diagnose overfitting)
  2. The full validation set (281 problems)
Then tears down the deployment.

Concurrent: up to MAX_CONCURRENT models evaluated simultaneously.
Each model runs its two eval jobs sequentially.

Usage:
    uv run python run_e2_train_val_eval.py
"""

import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from dotenv import load_dotenv

MODEL_PREFIX = os.getenv("THESIS_MODEL_PREFIX", "")

load_dotenv()
ENV = os.environ.copy()

S3_PREFIX = os.getenv("THESIS_S3_PREFIX", "")
NAMESPACE = "mtl"
MAX_CONCURRENT = 5
POLL_INTERVAL = 30
MAX_WAIT_MINUTES = 600

TRAIN_DATASET = "data/codeforces/codeforces_successful_train"
VAL_DATASET = "data/codeforces/codeforces_successful_val"
SUBSET_SIZE = 200
SUBSET_SEED = 42

# Maps fragment found in model name → (REASONING_TYPE arg, short abbreviation for served_model_name)
# Checked in order — longer patterns must come first
_REASONING_MAP = [
    ("runtime_combined",       "RUNTIME_COMBINED",       "rc"),
    ("runtime_saturated",      "RUNTIME_SATURATED",      "rs"),
    ("runtime_truncated",      "RUNTIME_TRUNCATED",      "rtr"),
    ("runtime_loops",          "RUNTIME_LOOPS",          "rl"),
    ("runtime_vars",           "RUNTIME_VARS",           "rv"),
    ("runtime",                "RUNTIME",                "rt"),
    ("cfg_levels_struct_full", "CFG_LEVELS_STRUCT_FULL", "clsf"),
    ("cfg_struct_full",        "CFG_STRUCT_FULL",        "csf"),
    ("cfg_levels",             "CFG_LEVELS",             "cl"),
    ("cfg_struct",             "CFG_STRUCT",             "cs"),
    ("cfg",                    "CFG",                    "cfg"),
    ("cast",                   "CAST",                   "cast"),
    ("ast",                    "AST",                    "ast"),
    ("none",                   "NONE",                   "n"),
    ("nl",                     "NL",                     "nl"),
]


def parse_model_name(full_name: str) -> dict:
    parts = full_name.rsplit("/", 1)
    name_part = parts[0]
    checkpoint = parts[1] if len(parts) == 2 else ""

    reasoning_key = reasoning_type = abbrev = None
    add_no_think = False

    for key, rt, ab in _REASONING_MAP:
        if f"_{key}_no_think_" in name_part:
            reasoning_key, reasoning_type, abbrev = key, rt, ab
            add_no_think = True
            break
        if f"_{key}_nothink_" in name_part:
            reasoning_key, reasoning_type, abbrev = key, rt, ab
            add_no_think = True
            break
        if f"_{key}_think_" in name_part:
            reasoning_key, reasoning_type, abbrev = key, rt, ab
            add_no_think = False
            break
        if f"_{key}_two_step_" in name_part:
            reasoning_key, reasoning_type, abbrev = key, rt, ab
            add_no_think = False
        if f"_{key}_three_step_" in name_part:
            reasoning_key, reasoning_type, abbrev = key, rt, ab
            add_no_think = False

    if reasoning_type is None:
        raise ValueError(f"Cannot determine reasoning type from model name: {name_part!r}")

    base_model_m = re.match(r'^([\w\-\.]+)-lora_', name_part)
    base_model = base_model_m.group(1) if base_model_m else name_part.split("_")[0]

    lora_m = re.search(r'_lora_(\d+)_(\d+)_', name_part)
    rank  = lora_m.group(1) if lora_m else "?"
    alpha = lora_m.group(2) if lora_m else "?"

    lr_m = re.search(r'_lr_([^_]+)_', name_part)
    lr = lr_m.group(1) if lr_m else "?"

    ep_m = re.search(r'_ep_(\d+)', name_part)
    ep = ep_m.group(1) if ep_m else "?"

    two_step     = "_two_step_" in name_part
    three_step   = "_three_step_" in name_part
    mask_history = "_mh" in name_part or re.search(r'_mh_', name_part) is not None

    return {
        "type":          "lora",
        "name_part":     name_part,
        "checkpoint":    checkpoint,
        "reasoning_key": reasoning_key,
        "reasoning_type": reasoning_type,
        "abbrev":        abbrev,
        "add_no_think":  add_no_think,
        "rank":          rank,
        "alpha":         alpha,
        "lr":            lr,
        "ep":            ep,
        "two_step":      two_step,
        "three_step":    three_step,
        "mask_history":  mask_history,
        "base_model":    base_model,
    }


def build_served_model_name(parsed: dict) -> str:
    name = (
        f"{MODEL_PREFIX}l-{parsed['abbrev']}"
        f"_rank_{parsed['rank']}_a_{parsed['alpha']}"
        f"_lr_{parsed['lr']}_ep_{parsed['ep']}"
    )
    if parsed["three_step"]:
        name += "_3s"
    elif parsed["two_step"]:
        name += "_2s"
    if parsed["mask_history"]:
        name += "_mh"
    return name


def _run(cmd: list[str], **kwargs) -> subprocess.CompletedProcess:
    print(f"  $ {' '.join(cmd)}")
    kwargs.setdefault("env", ENV)
    return subprocess.run(cmd, **kwargs)


def deploy(model_path: str, served_model_name: str) -> None:
    _run([
        "inference-deployment", "create", "--",
        "--config-path", "configs/code_modeling",
        "--config-name", "example-10min",
        f"namespace={NAMESPACE}",
        f"model.served_model_name={served_model_name}",
        f"model.model_path={model_path}",
        "autoscaler.idle_seconds=6000",
    ], check=True)


def wait_for_litellm(served_model_name: str) -> bool:
    deadline = time.time() + MAX_WAIT_MINUTES * 60
    while time.time() < deadline:
        result = _run(
            ["inference-deployment", "list", "-n", NAMESPACE, "--check-litellm"],
            capture_output=True, text=True,
        )
        for line in result.stdout.splitlines():
            if served_model_name in line and "litellm: ok" in line:
                return True
        print(f"    [{served_model_name}] not ready yet, retrying in {POLL_INTERVAL}s...")
        time.sleep(POLL_INTERVAL)
    return False


def delete_deployment(served_model_name: str) -> None:
    proc = subprocess.Popen(
        ["inference-deployment", "delete", "-n", NAMESPACE, f"{served_model_name}/"],
        stdin=subprocess.PIPE, text=True, env=ENV,
    )
    proc.communicate(input="y\n")
    proc.wait()


def _base_eval_cmd(model_name: str, model_dir: str, reasoning_type: str,
                   add_no_think: bool, two_step: bool, three_step: bool) -> list[str]:
    cmd = [
        "uv", "run", "python", "src/eval/run_codeforces_eval.py",
        "--reasoning-type", reasoning_type,
        "--model-name",     model_name,
        "--model-dir",      model_dir,
        "--namespace",      NAMESPACE,
    ]
    if add_no_think:
        cmd.append("--no-think")
    if three_step:
        cmd.append("--three-step")
    elif two_step:
        cmd.append("--two-step")
    return cmd


def run_eval_train_subset(model_name: str, model_dir: str, reasoning_type: str,
                          add_no_think: bool, two_step: bool, three_step: bool) -> None:
    cmd = _base_eval_cmd(model_name, model_dir, reasoning_type, add_no_think, two_step, three_step)
    cmd += [
        "--dataset-path", TRAIN_DATASET,
        "--subset-size",  str(SUBSET_SIZE),
        # "--seed",         str(SUBSET_SEED),
    ]
    _run(cmd, check=True)


def run_eval_val(model_name: str, model_dir: str, reasoning_type: str,
                 add_no_think: bool, two_step: bool, three_step: bool) -> None:
    cmd = _base_eval_cmd(model_name, model_dir, reasoning_type, add_no_think, two_step, three_step)
    cmd += ["--dataset-path", VAL_DATASET]
    _run(cmd, check=True)


def _read_summary(output_dir: str) -> str:
    summary_path = os.path.join(output_dir, "summary.json")
    try:
        with open(summary_path) as f:
            s = json.load(f)
        return (f"solved={s['problems_fully_solved']}/{s['num_samples']}"
                f" solve_rate={s['solve_rate']:.4f}")
    except Exception as exc:
        return f"summary unavailable ({exc})"


def _output_dir(model_dir: str, reasoning_type: str, add_no_think: bool,
                two_step: bool, three_step: bool, dataset_path: str) -> str:
    think_suffix = "no_think" if add_no_think else "think"
    step_suffix = "_three_step" if three_step else ("_two_step" if two_step else "")
    tag = f"{reasoning_type.lower()}_{think_suffix}{step_suffix}"
    val_name = [s for s in dataset_path.split("/") if s.strip()][-1]
    return os.path.join(os.getcwd(), "codeforces_results", val_name, tag, model_dir)


# ── LoRA model processing ──────────────────────────────────────────────────────

def process_lora_model(full_name: str) -> str:
    tag = full_name.split("/")[-1]
    log = lambda msg: print(f"[{tag}] {msg}", flush=True)

    log("Parsing model name...")
    parsed = parse_model_name(full_name)
    served_model_name = build_served_model_name(parsed)
    model_path_s3 = f"{S3_PREFIX}/{parsed['name_part']}/{parsed['checkpoint']}"
    model_name = served_model_name.removeprefix(MODEL_PREFIX)
    model_dir = (f"fixed/lora/1-gpu/{parsed['base_model']}/{parsed['reasoning_key']}/"
                 f"{parsed['name_part']}/{parsed['checkpoint']}")

    log(f"served_model_name = {served_model_name}")
    log(f"s3_path           = {model_path_s3}")
    log(f"reasoning_type    = {parsed['reasoning_type']}, no_think={parsed['add_no_think']}")

    log("Deploying...")
    deploy(model_path_s3, served_model_name)

    log("Waiting for litellm: ok...")
    if not wait_for_litellm(served_model_name):
        log("ERROR: timed out — cleaning up")
        delete_deployment(served_model_name)
        raise RuntimeError(f"{served_model_name} never became ready")

    try:
        log(f"Running eval: train subset ({SUBSET_SIZE} problems)...")
        run_eval_train_subset(model_name, model_dir,
                              parsed["reasoning_type"], parsed["add_no_think"],
                              parsed["two_step"], parsed["three_step"])

        log("Running eval: full val set...")
        run_eval_val(model_name, model_dir,
                     parsed["reasoning_type"], parsed["add_no_think"],
                     parsed["two_step"], parsed["three_step"])
    finally:
        log("Deleting deployment...")
        delete_deployment(served_model_name)

    train_dir = _output_dir(model_dir, parsed["reasoning_type"], parsed["add_no_think"],
                            parsed["two_step"], parsed["three_step"], TRAIN_DATASET)
    val_dir   = _output_dir(model_dir, parsed["reasoning_type"], parsed["add_no_think"],
                            parsed["two_step"], parsed["three_step"], VAL_DATASET)
    train_stats = _read_summary(train_dir)
    val_stats   = _read_summary(val_dir)

    result = f"train_subset: {train_stats}  |  val: {val_stats}"
    log(f"Done! {result}")
    return result


# ── Raw baseline processing ────────────────────────────────────────────────────

def process_raw_model(entry: dict) -> str:
    served_model_name = entry["served_name"]   # e.g. f"{MODEL_PREFIX}llama31-raw"
    model_name        = served_model_name.removeprefix(MODEL_PREFIX)
    hf_path           = entry["hf_path"]
    reasoning_type    = entry["reasoning_type"]
    add_no_think      = entry.get("no_think", False)
    model_dir         = entry["model_dir"]

    log = lambda msg: print(f"[{model_name}] {msg}", flush=True)

    log(f"Deploying raw model from {hf_path}...")
    deploy(hf_path, served_model_name)

    log("Waiting for litellm: ok...")
    if not wait_for_litellm(served_model_name):
        log("ERROR: timed out — cleaning up")
        delete_deployment(served_model_name)
        raise RuntimeError(f"{served_model_name} never became ready")

    try:
        log(f"Running eval: train subset ({SUBSET_SIZE} problems)...")
        run_eval_train_subset(model_name, model_dir, reasoning_type,
                              add_no_think, False, False)

        log("Running eval: full val set...")
        run_eval_val(model_name, model_dir, reasoning_type,
                     add_no_think, False, False)
    finally:
        log("Deleting deployment...")
        delete_deployment(served_model_name)

    train_dir = _output_dir(model_dir, reasoning_type, add_no_think, False, False, TRAIN_DATASET)
    val_dir   = _output_dir(model_dir, reasoning_type, add_no_think, False, False, VAL_DATASET)
    train_stats = _read_summary(train_dir)
    val_stats   = _read_summary(val_dir)

    result = f"train_subset: {train_stats}  |  val: {val_stats}"
    log(f"Done! {result}")
    return result


def process_entry(entry) -> str:
    if isinstance(entry, str):
        return process_lora_model(entry)
    if isinstance(entry, dict) and entry.get("type") == "raw":
        return process_raw_model(entry)
    raise ValueError(f"Unknown entry type: {entry!r}")


# ── Models ─────────────────────────────────────────────────────────────────────
# One entry per modality — the best checkpoint from Codeforces test-set evaluation.
# solve_rates (422-problem test set) are shown as comments.

MODELS = [
    # ── Raw LLaMA3.1-8B baseline (no fine-tuning) — 3.4% ────────────────────
    {
        "type":          "raw",
        "hf_path":       "meta-llama/Llama-3.1-8B-Instruct",
        "served_name":   f"{MODEL_PREFIX}llama31-raw",
        "model_dir":     "raw/llama31-raw/e2_baseline",
        "reasoning_type": "NONE",
        "no_think":      True,
    },

    # ── NONE (no_think) — best: 5.21% (lr=3e-5, r32, ep=2) ──────────────────
    "llama31-8b-lora_expanded_merged_synthetic_successful_train_ascii_none_nothink_lora_32_32_lr_3e-5_bs_32_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-456",

    # ── AST (think, single-step) — best: 4.03% ────────────────────────────────
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_ast_think_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1135",

    # ── CAST (think, single-step) — best: 3.08% ──────────────────────────────
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_cast_think_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1135",

    # ── CAST (think, two-step) — best: 3.55% ─────────────────────────────────
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_cast_two_step_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1135",

    # ── CFG (think, single-step) — best: 3.32% ───────────────────────────────
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_cfg_think_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1130",

    # ── CFG_STRUCT (think, single-step) — best: 3.79% ────────────────────────
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_cfg_struct_think_lora_32_32_lr_3e-5_bs_32_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-452",

    # ── CFG_STRUCT_FULL (think, two-step, mh) — best: 3.32% ──────────────────
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_cfg_struct_full_two_step_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98_mh/checkpoint-1130",

    # ── CFG_LEVELS (think, two-step) — best: 3.08% ───────────────────────────
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_cfg_levels_two_step_lora_32_32_lr_3e-5_bs_32_ep_7_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1582",

    # ── CFG_LEVELS_STRUCT_FULL (think, two-step, mh) — best: 2.84% ───────────
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_cfg_levels_struct_full_two_step_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98_mh/checkpoint-1130",

    # ── RUNTIME (think, single-step) — best: 4.27% ───────────────────────────
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_runtime_think_lora_32_32_lr_3e-5_bs_32_ep_7_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1519",

    # ── RUNTIME_TRUNCATED (think, single-step) — best: 4.50% ─────────────────
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_runtime_truncated_think_lora_32_32_lr_3e-5_bs_32_ep_7_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1519",

    # ── RUNTIME_SATURATED (think, two-step) — best: 4.98% ────────────────────
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_runtime_saturated_two_step_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1085",

    # ── RUNTIME_COMBINED (think, two-step, lora_16_32, mh) — best: 4.74% ─────
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_runtime_combined_two_step_lora_16_32_lr_3e-5_bs_32_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98_mh/checkpoint-434",

    # ── RUNTIME_LOOPS (think, two-step, mh) — best: 4.27% ────────────────────
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_runtime_loops_two_step_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98_mh/checkpoint-1085",

    # ── RUNTIME_VARS (think, two-step, lora_16_32, mh) — best: 3.79% ─────────
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_runtime_vars_two_step_lora_16_32_lr_3e-5_bs_32_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98_mh/checkpoint-434",
]
# ──────────────────────────────────────────────────────────────────────────────


if __name__ == "__main__":
    entries = sys.argv[1:] or MODELS
    if not entries:
        print(__doc__)
        sys.exit(1)

    print(f"E2: evaluating {len(entries)} model(s) on train subset + val, "
          f"max {MAX_CONCURRENT} concurrent.\n")

    results: list[tuple[str, str]] = []
    with ThreadPoolExecutor(max_workers=MAX_CONCURRENT) as executor:
        futures = {executor.submit(process_entry, e): e for e in entries}
        for future in as_completed(futures):
            entry = futures[future]
            label = entry if isinstance(entry, str) else entry.get("served_name", str(entry))
            try:
                stats = future.result()
                line = f"[DONE] {label}  |  {stats}"
            except Exception as exc:
                line = f"[FAIL] {label}  |  {exc}"
            print(f"\n{line}", flush=True)
            results.append((label, line))

    print("\n" + "=" * 80)
    print("E2 FINAL SUMMARY")
    print(f"train_dataset : {TRAIN_DATASET}  (subset_size={SUBSET_SIZE}, seed={SUBSET_SEED})")
    print(f"val_dataset   : {VAL_DATASET}")
    print("=" * 80)
    for _, line in results:
        print(line)
    print("=" * 80)
