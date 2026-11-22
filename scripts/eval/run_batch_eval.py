#!/usr/bin/env python3
"""
Batch Codeforces evaluation script.

Deploys each model via inference-deployment, waits for litellm: ok,
runs run_codeforces_eval.py, then tears down the deployment.
Up to 5 models run simultaneously.

Usage:
    uv run python run_batch_eval.py \\
        llama31-8b-lora_sonnet_synthetic_v1_train_ascii_cast_think_lora_16_32_lr_3e-5_bs_32_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-228 \\
        llama31-8b-lora_sonnet_synthetic_v1_train_ascii_runtime_combined_two_step_lora_16_32_lr_1e-5_bs_32_ep_3_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-464
"""

import json
import os
import re
import sys
import time
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from dotenv import load_dotenv

MODEL_PREFIX = os.getenv("THESIS_MODEL_PREFIX", "")

load_dotenv()
ENV = os.environ.copy()

S3_PREFIX = os.getenv("THESIS_S3_PREFIX", "")
NAMESPACE = "mtl"
MAX_CONCURRENT = 7
POLL_INTERVAL = 30   # seconds between litellm status checks
MAX_WAIT_MINUTES = 20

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
    """Extract reasoning type, think mode, rank, alpha, lr, ep, flags from a model path."""
    # full_name: "<model_dir_name>/checkpoint-NNN"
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
        if f"_{key}_nothink_" in name_part:  # dataset-name-embedded variant (e.g. _none_nothink_)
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

    # Extract base model name: everything before the first "-lora_" connector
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
        "name_part":    name_part,
        "checkpoint":   checkpoint,
        "reasoning_key": reasoning_key,
        "reasoning_type": reasoning_type,
        "abbrev":       abbrev,
        "add_no_think": add_no_think,
        "rank":         rank,
        "alpha":        alpha,
        "lr":           lr,
        "ep":           ep,
        "two_step":     two_step,
        "three_step":   three_step,
        "mask_history": mask_history,
        "base_model":   base_model,
    }


def build_served_model_name(parsed: dict) -> str:
    base = parsed["base_model"].replace("-", "_")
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


def deploy(model_path_s3: str, served_model_name: str) -> None:
    _run([
        "inference-deployment", "create", "--",
        "--config-path", "configs/code_modeling",
        "--config-name", "example-10min",
        f"namespace={NAMESPACE}",
        f"model.served_model_name={served_model_name}",
        f"model.model_path={model_path_s3}",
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


def _summary_path(parsed: dict) -> str:
    model_dir = f"fixed/lora/1-gpu/{parsed['base_model']}/{parsed['reasoning_key']}/{parsed['name_part']}/{parsed['checkpoint']}"
    think_suffix = "no_think" if parsed["add_no_think"] else "think"
    step_suffix = "_three_step" if parsed["three_step"] else ("_two_step" if parsed["two_step"] else "")
    tag = f"{parsed['reasoning_type'].lower()}_{think_suffix}{step_suffix}"
    return os.path.join(os.getcwd(), "codeforces_results", tag, model_dir, "summary.json")


def run_eval(parsed: dict, served_model_name: str) -> None:
    model_dir = f"fixed/lora/1-gpu/{parsed['base_model']}/{parsed['reasoning_key']}/{parsed['name_part']}/{parsed['checkpoint']}"
    # eval script formats the full name as <NAMESPACE>/<MODEL_PREFIX><MODEL_NAME>,
    # so pass only the part after the model prefix.
    model_name = served_model_name.removeprefix(MODEL_PREFIX)

    cmd = [
        "uv", "run", "python", "src/eval/run_codeforces_eval.py",
        "--reasoning-type", parsed["reasoning_type"],
        "--model-name",     model_name,
        "--model-dir",      model_dir,
        "--namespace",      NAMESPACE,
        "--eval-on-test",
    ]
    if parsed["add_no_think"]:
        cmd.append("--no-think")
    if parsed["three_step"]:
        cmd.append("--three-step")
    elif parsed["two_step"]:
        cmd.append("--two-step")

    _run(cmd, check=True)


def delete_deployment(served_model_name: str) -> None:
    proc = subprocess.Popen(
        ["inference-deployment", "delete", "-n", NAMESPACE, f"{served_model_name}/"],
        stdin=subprocess.PIPE, text=True, env=ENV,
    )
    proc.communicate(input="y\n")
    proc.wait()


def process_model(full_name: str) -> str:
    tag = full_name.split("/")[-1]  # checkpoint-NNN for log prefixing
    log = lambda msg: print(f"[{tag}] {msg}", flush=True)

    log("Parsing model name...")
    parsed = parse_model_name(full_name)
    served_model_name = build_served_model_name(parsed)
    model_path_s3 = f"{S3_PREFIX}/{parsed['name_part']}/{parsed['checkpoint']}"

    log(f"served_model_name = {served_model_name}")
    log(f"s3_path           = {model_path_s3}")
    log(f"reasoning_type    = {parsed['reasoning_type']}")
    log(f"add_no_think      = {parsed['add_no_think']}")

    log("Deploying...")
    deploy(model_path_s3, served_model_name)

    log("Waiting for litellm: ok...")
    if not wait_for_litellm(served_model_name):
        log("ERROR: timed out waiting for model — cleaning up")
        delete_deployment(served_model_name)
        raise RuntimeError(f"Model {served_model_name} never became ready")

    log("Running evaluation...")
    try:
        run_eval(parsed, served_model_name)
    finally:
        log("Deleting deployment...")
        delete_deployment(served_model_name)

    summary_file = _summary_path(parsed)
    try:
        with open(summary_file) as f:
            s = json.load(f)
        stats = (
            f"solved={s['problems_fully_solved']}/{s['num_samples']}"
            f" solve_rate={s['solve_rate']:.4f}"
        )
    except Exception as exc:
        stats = f"summary unavailable ({exc})"

    log(f"Done! {stats}")
    return stats


# ── Models to evaluate ────────────────────────────────────────────────────────
# All runs below come from the active CONFIGS in run_lora2.py (2-GPU cluster,
# effective bs=64).  All use r32/a32, lr=3e-5, bs=64, mgn=1, wr=0.05, wd=0.01,
# b1=0.9, b2=0.98.
#
# Checkpoint numbers verified against S3:
#   AST/CAST  single/two-step: 227 steps/epoch → ep=2: cp-228
#   RUNTIME family:            217 steps/epoch → ep=2: cp-218
#   CFG family two/three-step: 226 steps/epoch → ep=2: cp-226
#   RUNTIME two-step multi-epoch (217 steps/epoch):
#     ep=2 cp-218, ep=5 cp-545, ep=7 cp-763, ep=10 cp-1090
#   Note: ep=7/10 _mh variants do not exist in S3.
#
# Batch breakdown (44 runs total):
#   Group B — single-step ep=2 r32 (8 modalities)              8 runs
#   Group C — two-step / three-step ep=2 r32 mh=F + mh=T      28 runs
#   Group D — RUNTIME two-step ep=2/5/7/10 (+ ep=5 _mh)        8 runs
#   Total: 44 runs

MODELS = [
    # ── Group B: single-step ep=2 r32 (from run_lora2) ───────────────────────
    # AST/CAST: 227 steps/epoch → cp-228; RUNTIME family: 217 → cp-218
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_ast_think_lora_32_32_lr_3e-5_bs_64_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-228",
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_cast_think_lora_32_32_lr_3e-5_bs_64_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-228",
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_runtime_think_lora_32_32_lr_3e-5_bs_64_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-218",
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_runtime_truncated_think_lora_32_32_lr_3e-5_bs_64_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-218",
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_runtime_saturated_think_lora_32_32_lr_3e-5_bs_64_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-218",
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_runtime_loops_think_lora_32_32_lr_3e-5_bs_64_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-218",
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_runtime_vars_think_lora_32_32_lr_3e-5_bs_64_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-218",
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_runtime_combined_think_lora_32_32_lr_3e-5_bs_64_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-218",
    #
    # ── Group C: Two-step / three-step ep=2 r32 mh=F and mh=T ────────────────
    # AST / CAST two-step (227 steps/epoch → cp-228)
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_ast_two_step_lora_32_32_lr_3e-5_bs_64_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-228",
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_ast_two_step_lora_32_32_lr_3e-5_bs_64_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98_mh/checkpoint-228",
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_cast_two_step_lora_32_32_lr_3e-5_bs_64_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-228",
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_cast_two_step_lora_32_32_lr_3e-5_bs_64_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98_mh/checkpoint-228",
    # RUNTIME variants two-step (217 steps/epoch → cp-218)
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_runtime_truncated_two_step_lora_32_32_lr_3e-5_bs_64_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-218",
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_runtime_truncated_two_step_lora_32_32_lr_3e-5_bs_64_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98_mh/checkpoint-218",
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_runtime_saturated_two_step_lora_32_32_lr_3e-5_bs_64_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-218",
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_runtime_saturated_two_step_lora_32_32_lr_3e-5_bs_64_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98_mh/checkpoint-218",
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_runtime_loops_two_step_lora_32_32_lr_3e-5_bs_64_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-218",
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_runtime_loops_two_step_lora_32_32_lr_3e-5_bs_64_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98_mh/checkpoint-218",
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_runtime_vars_two_step_lora_32_32_lr_3e-5_bs_64_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-218",
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_runtime_vars_two_step_lora_32_32_lr_3e-5_bs_64_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98_mh/checkpoint-218",
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_runtime_combined_two_step_lora_32_32_lr_3e-5_bs_64_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-218",
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_runtime_combined_two_step_lora_32_32_lr_3e-5_bs_64_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98_mh/checkpoint-218",
    # CFG family two-step (226 steps/epoch → cp-226)
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_cfg_two_step_lora_32_32_lr_3e-5_bs_64_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-226",
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_cfg_two_step_lora_32_32_lr_3e-5_bs_64_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98_mh/checkpoint-226",
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_cfg_struct_two_step_lora_32_32_lr_3e-5_bs_64_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-226",
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_cfg_struct_two_step_lora_32_32_lr_3e-5_bs_64_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98_mh/checkpoint-226",
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_cfg_levels_two_step_lora_32_32_lr_3e-5_bs_64_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-226",
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_cfg_levels_two_step_lora_32_32_lr_3e-5_bs_64_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98_mh/checkpoint-226",
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_cfg_struct_full_two_step_lora_32_32_lr_3e-5_bs_64_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-226",
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_cfg_struct_full_two_step_lora_32_32_lr_3e-5_bs_64_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98_mh/checkpoint-226",
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_cfg_struct_full_three_step_lora_32_32_lr_3e-5_bs_64_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-226",
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_cfg_struct_full_three_step_lora_32_32_lr_3e-5_bs_64_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98_mh/checkpoint-226",
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_cfg_levels_struct_full_two_step_lora_32_32_lr_3e-5_bs_64_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-226",
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_cfg_levels_struct_full_two_step_lora_32_32_lr_3e-5_bs_64_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98_mh/checkpoint-226",
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_cfg_levels_struct_full_three_step_lora_32_32_lr_3e-5_bs_64_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-226",
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_cfg_levels_struct_full_three_step_lora_32_32_lr_3e-5_bs_64_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98_mh/checkpoint-226",
    #
    # ── Group D: RUNTIME two-step all epochs (verified against S3) ────────────
    # 217 steps/epoch: ep=2→cp-218, ep=5→cp-545, ep=7→cp-763, ep=10→cp-1090
    # Note: ep=7 and ep=10 _mh variants do not exist in S3.
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_runtime_two_step_lora_32_32_lr_3e-5_bs_64_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-218",
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_runtime_two_step_lora_32_32_lr_3e-5_bs_64_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98_mh/checkpoint-218",
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_runtime_two_step_lora_32_32_lr_3e-5_bs_64_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-545",
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_runtime_two_step_lora_32_32_lr_3e-5_bs_64_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98_mh/checkpoint-545",
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_runtime_two_step_lora_32_32_lr_3e-5_bs_64_ep_7_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-763",
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_runtime_two_step_lora_32_32_lr_3e-5_bs_64_ep_10_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1090",
    #
    # ── Already evaluated (commented out for reference) ───────────────────────
    # NON-SYNTHETIC: evaluated in prior batch
    # "llama31-8b-lora_codeforces_nonsynthetic_train_none_nothink_lora_32_32_lr_3e-5_bs_32_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-254",
    # "llama31-8b-lora_codeforces_nonsynthetic_train_none_nothink_lora_32_32_lr_3e-5_bs_32_ep_3_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-381",
    # "llama31-8b-lora_codeforces_nonsynthetic_train_none_nothink_lora_32_32_lr_1e-5_bs_32_ep_3_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-381",
    # "llama31-8b-lora_codeforces_nonsynthetic_train_none_nothink_lora_16_32_lr_1e-5_bs_32_ep_3_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-381",
]
# ──────────────────────────────────────────────────────────────────────────────


if __name__ == "__main__":
    model_names = sys.argv[1:] or MODELS
    if not model_names:
        print(__doc__)
        sys.exit(1)

    print(f"Queued {len(model_names)} model(s), max {MAX_CONCURRENT} concurrent.\n")

    results: list[tuple[str, str]] = []

    with ThreadPoolExecutor(max_workers=MAX_CONCURRENT) as executor:
        futures = {executor.submit(process_model, name): name for name in model_names}
        for future in as_completed(futures):
            name = futures[future]
            try:
                stats = future.result()
                line = f"[DONE] {name}  |  {stats}"
            except Exception as exc:
                line = f"[FAIL] {name}  |  {exc}"
            print(f"\n{line}", flush=True)
            results.append((name, line))

    print("\n" + "=" * 80)
    print("FINAL SUMMARY")
    print("=" * 80)
    for _, line in results:
        print(line)
    print("=" * 80)
