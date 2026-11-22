#!/usr/bin/env python3
"""
Evaluate all best-per-modality checkpoints on the pre-sampled 200-problem train subset.

Purpose: diagnose overfitting — models that score much higher on train problems
than on the 422-problem test set have memorised training data.

Best checkpoints are read from analysis_outputs/val_subsets/summary.json.
The 200-problem dataset must already exist at data/codeforces/train_200
(created by sampling seed=42 from self_repair_merged_successful_train+ast+cast+clean).

Results land in:
  codeforces_results/train_200/<reasoning_think_step>/<model_dir>/

Usage:
    uv run python run_eval_on_train.py
    uv run python run_eval_on_train.py --max-concurrent 7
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

# ── Configuration ────────────────────────────────────────────────────────────

S3_MODEL_PREFIX = os.getenv("THESIS_S3_PREFIX", "")
TRAIN_200_PATH  = "data/codeforces/train_200"
SUMMARY_PATH    = "analysis_outputs/val_subsets/summary.json"

NAMESPACE        = "mtl"
MAX_CONCURRENT   = 7
POLL_INTERVAL    = 30
MAX_WAIT_MINUTES = 25

# ── Model name parsing (mirrored from run_batch_eval.py) ─────────────────────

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
    parts      = full_name.rsplit("/", 1)
    name_part  = parts[0]
    checkpoint = parts[1] if len(parts) == 2 else ""

    reasoning_key = reasoning_type = abbrev = None
    add_no_think  = False

    for key, rt, ab in _REASONING_MAP:
        if f"_{key}_no_think_" in name_part or f"_{key}_nothink_" in name_part:
            reasoning_key, reasoning_type, abbrev = key, rt, ab
            add_no_think = True
            break
        if f"_{key}_think_" in name_part:
            reasoning_key, reasoning_type, abbrev = key, rt, ab
            break
        if f"_{key}_two_step_" in name_part:
            reasoning_key, reasoning_type, abbrev = key, rt, ab
        if f"_{key}_three_step_" in name_part:
            reasoning_key, reasoning_type, abbrev = key, rt, ab

    if reasoning_type is None:
        raise ValueError(f"Cannot determine reasoning type from: {name_part!r}")

    base_model_m = re.match(r'^([\w\-\.]+)-lora_', name_part)
    base_model   = base_model_m.group(1) if base_model_m else name_part.split("_")[0]

    lora_m = re.search(r'_lora_(\d+)_(\d+)_', name_part)
    rank   = lora_m.group(1) if lora_m else "?"
    alpha  = lora_m.group(2) if lora_m else "?"

    lr_m = re.search(r'_lr_([^_]+)_', name_part)
    lr   = lr_m.group(1) if lr_m else "?"

    ep_m = re.search(r'_ep_(\d+)', name_part)
    ep   = ep_m.group(1) if ep_m else "?"

    return {
        "name_part":      name_part,
        "checkpoint":     checkpoint,
        "reasoning_key":  reasoning_key,
        "reasoning_type": reasoning_type,
        "abbrev":         abbrev,
        "add_no_think":   add_no_think,
        "rank":           rank,
        "alpha":          alpha,
        "lr":             lr,
        "ep":             ep,
        "two_step":       "_two_step_"   in name_part,
        "three_step":     "_three_step_" in name_part,
        "mask_history":   bool(re.search(r'_mh(_|$)', name_part)),
        "base_model":     base_model,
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


# ── Deployment helpers ────────────────────────────────────────────────────────

def _run(cmd: list[str], **kwargs) -> subprocess.CompletedProcess:
    print(f"  $ {' '.join(cmd)}", flush=True)
    kwargs.setdefault("env", ENV)
    return subprocess.run(cmd, **kwargs)


def deploy(model_path_s3: str, served_name: str) -> None:
    _run([
        "inference-deployment", "create", "--",
        "--config-path", "configs/code_modeling",
        "--config-name", "example-10min",
        f"namespace={NAMESPACE}",
        f"model.served_model_name={served_name}",
        f"model.model_path={model_path_s3}",
        "autoscaler.idle_seconds=6000",
    ], check=True)


def wait_for_litellm(served_name: str) -> bool:
    deadline = time.time() + MAX_WAIT_MINUTES * 60
    while time.time() < deadline:
        result = _run(
            ["inference-deployment", "list", "-n", NAMESPACE, "--check-litellm"],
            capture_output=True, text=True,
        )
        for line in result.stdout.splitlines():
            if served_name in line and "litellm: ok" in line:
                return True
        print(f"    [{served_name}] not ready, retrying in {POLL_INTERVAL}s...", flush=True)
        time.sleep(POLL_INTERVAL)
    return False


def delete_deployment(served_name: str) -> None:
    proc = subprocess.Popen(
        ["inference-deployment", "delete", "-n", NAMESPACE, f"{served_name}/"],
        stdin=subprocess.PIPE, text=True, env=ENV,
    )
    proc.communicate(input="y\n")
    proc.wait()


# ── Best-checkpoint discovery ─────────────────────────────────────────────────

_RESULTS_RE = re.compile(
    r"codeforces_results/[^/]+/fixed/lora/1-gpu/[^/]+/[^/]+/"
    r"([^/]+/checkpoint-\d+)/results\.json$"
)


def load_best_models() -> list[tuple[str, str]]:
    """Return [(modality, 'name_part/checkpoint'), ...] from summary.json."""
    with open(SUMMARY_PATH) as f:
        entries = json.load(f)

    result: list[tuple[str, str]] = []
    for entry in entries:
        modality = entry["modality"]
        path     = entry.get("best_checkpoint", "")
        m        = _RESULTS_RE.search(path)
        if not m:
            print(f"[discover] Skipping {modality!r}: non-LoRA path.", flush=True)
            continue
        full_name = m.group(1)
        try:
            parse_model_name(full_name)
        except ValueError as exc:
            print(f"[discover] Skipping {modality!r}: {exc}", flush=True)
            continue
        result.append((modality, full_name))

    print(f"[discover] {len(result)} model-modality pairs queued.", flush=True)
    return result


# ── Single-model pipeline ─────────────────────────────────────────────────────

def process_model(modality: str, full_name: str) -> str:
    log = lambda msg: print(f"[{modality}] {msg}", flush=True)

    parsed      = parse_model_name(full_name)
    served_name = build_served_model_name(parsed)
    s3_path     = f"{S3_MODEL_PREFIX}/{parsed['name_part']}/{parsed['checkpoint']}"

    log(f"served_name    = {served_name}")
    log(f"s3_path        = {s3_path}")
    log(f"reasoning_type = {parsed['reasoning_type']}  no_think={parsed['add_no_think']}")

    log("Deploying...")
    try:
        deploy(s3_path, served_name)
    except subprocess.CalledProcessError as exc:
        return f"FAILED: deploy error: {exc}"

    log("Waiting for litellm: ok...")
    if not wait_for_litellm(served_name):
        log("ERROR: timed out — cleaning up")
        delete_deployment(served_name)
        return "FAILED: deployment timeout"

    model_dir  = (
        f"train_200/fixed/lora/1-gpu/{parsed['base_model']}"
        f"/{parsed['reasoning_key']}/{parsed['name_part']}/{parsed['checkpoint']}"
    )
    model_name = served_name.removeprefix(MODEL_PREFIX)

    cmd = [
        "uv", "run", "python", "src/eval/run_codeforces_eval.py",
        "--reasoning-type", parsed["reasoning_type"],
        "--model-name",     model_name,
        "--model-dir",      model_dir,
        "--namespace",      NAMESPACE,
        "--dataset-path",   TRAIN_200_PATH,
    ]
    if parsed["add_no_think"]:
        cmd.append("--no-think")
    if parsed["three_step"]:
        cmd.append("--three-step")
    elif parsed["two_step"]:
        cmd.append("--two-step")

    log("Running evaluation on 200 train problems...")
    try:
        _run(cmd, check=True)
    except subprocess.CalledProcessError as exc:
        return f"FAILED: eval error: {exc}"
    finally:
        log("Deleting deployment...")
        delete_deployment(served_name)

    # _output_dir uses val_dataset_path stem for non-test evals:
    # codeforces_results/<dataset_stem>/<tag>/<model_dir>/summary.json
    dataset_stem = os.path.basename(TRAIN_200_PATH)
    think_suffix = "no_think" if parsed["add_no_think"] else "think"
    step_suffix  = "_three_step" if parsed["three_step"] else ("_two_step" if parsed["two_step"] else "")
    tag          = f"{parsed['reasoning_type'].lower()}_{think_suffix}{step_suffix}"
    summary_file = os.path.join(
        os.getcwd(), "codeforces_results", dataset_stem, tag, model_dir, "summary.json"
    )
    try:
        with open(summary_file) as f:
            s = json.load(f)
        stats = (
            f"solved={s['problems_fully_solved']}/{s['num_samples']}"
            f"  rate={s['solve_rate']:.4f}"
        )
    except Exception as exc:
        stats = f"summary unavailable: {exc}"

    log(f"Done!  {stats}")
    return stats


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--max-concurrent", type=int, default=MAX_CONCURRENT,
                        help=f"Max simultaneous deployments (default: {MAX_CONCURRENT})")
    args = parser.parse_args()

    if not os.path.exists(TRAIN_200_PATH):
        print(f"ERROR: {TRAIN_200_PATH!r} not found.", file=sys.stderr)
        sys.exit(1)

    best_models = load_best_models()
    if not best_models:
        print("No models found in summary.json.", file=sys.stderr)
        sys.exit(1)

    print(f"\nQueued {len(best_models)} evaluations, max {args.max_concurrent} concurrent.\n",
          flush=True)

    results: list[tuple[str, str]] = []
    with ThreadPoolExecutor(max_workers=args.max_concurrent) as executor:
        futures = {
            executor.submit(process_model, modality, full_name): (modality, full_name)
            for modality, full_name in best_models
        }
        for future in as_completed(futures):
            modality, _ = futures[future]
            try:
                stats = future.result()
                line  = f"[DONE] {modality:<45}  {stats}"
            except Exception as exc:
                line  = f"[FAIL] {modality:<45}  {exc}"
            print(f"\n{line}", flush=True)
            results.append((modality, line))

    print("\n" + "=" * 90)
    print("FINAL SUMMARY — train-200 evaluation")
    print("=" * 90)
    for _, line in sorted(results):
        print(line)
    print("=" * 90)
