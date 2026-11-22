#!/usr/bin/env python3
"""
Batch CRUXEval evaluation of exactly the checkpoints reported in tab:crux_results
of the thesis, using GEPA-optimised prompts (outputs/gepa_cruxeval_{input,output}_raw.yaml).

The model list is hardcoded (THESIS_MODELS) and corresponds 1-to-1 with the rows
in tab:crux_results, verified against the free-prompt pass@1 values in the thesis.

Results land in:
  cruxeval_results/gepa_cruxeval_{input,output}_raw/think/<model_dir>/

Usage:
    uv run python run_batch_crux_eval_gepa.py
    uv run python run_batch_crux_eval_gepa.py --max-concurrent 5
    uv run python run_batch_crux_eval_gepa.py --rerun-empty
"""

import argparse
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

S3_PREFIX = os.getenv("THESIS_S3_PREFIX", "")

# ── Thesis CRUXEval model list (tab:crux_results) ────────────────────────────
# Each entry is (label, full_name) where full_name = "name_part/checkpoint".
# The list mirrors the rows of tab:crux_results exactly; labels are for logging.
# Verified against free-prompt pass@1 values in the thesis.
THESIS_MODELS: list[tuple[str, str]] = [
    # ── AST / CAST ────────────────────────────────────────────────────────────
    # ("AST 1s ep=7",
    #  "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_ast_think_lora_32_32_lr_3e-5_bs_32_ep_7_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1589"),
    # ("CAST 2s ep=5 mh=F",
    #  "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_cast_two_step_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1135"),
    # # ── Runtime traces ────────────────────────────────────────────────────────
    # ("RUNTIME 1s ep=7",
    #  "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_runtime_think_lora_32_32_lr_3e-5_bs_32_ep_7_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1519"),
    # ("RUNTIME 2s ep=5 mh=F",
    #  "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_runtime_two_step_lora_32_32_lr_3e-5_bs_64_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-545"),
    ("RUNTIME_TRUNC 1s ep=7",
     "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_runtime_truncated_think_lora_32_32_lr_3e-5_bs_32_ep_7_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1519"),
    ("RUNTIME_TRUNC 2s ep=5 mh=F",
     "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_runtime_truncated_two_step_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1085"),
    # ("RUNTIME_SAT 2s ep=5 mh=F",
    #  "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_runtime_saturated_two_step_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1085"),
    # # RUNTIME_LOOPS: thesis "2s mh=F" row resolves to the single-step checkpoint
    # # (verified: loops_think checkpoint-1085 → in=27.50, out=24.50 matches thesis)
    # ("RUNTIME_LOOPS 1s ep=5",
    #  "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_runtime_loops_think_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1085"),
    # ("RUNTIME_LOOPS 2s ep=5 mh=T",
    #  "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_runtime_loops_two_step_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98_mh/checkpoint-1085"),
    # ("RUNTIME_VARS 2s ep=2 mh=T",
    #  "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_runtime_vars_two_step_lora_32_32_lr_3e-5_bs_64_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98_mh/checkpoint-218"),
    # ("RUNTIME_COMB 2s ep=2 mh=F",
    #  "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_runtime_combined_two_step_lora_32_32_lr_3e-5_bs_64_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-218"),
    # ("RUNTIME_COMB 2s ep=5 mh=T",
    #  "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_runtime_combined_two_step_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98_mh/checkpoint-1085"),
    # ("RUNTIME_COMB 2s ep=7 mh=F",
    #  "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_runtime_combined_two_step_lora_32_32_lr_3e-5_bs_32_ep_7_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1519"),
    # # ── Control flow graphs ───────────────────────────────────────────────────
    # ("CFG 1s ep=5",
    #  "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_cfg_think_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1130"),
    # ("CFG_STRUCT 1s ep=2",
    #  "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_cfg_struct_think_lora_32_32_lr_3e-5_bs_32_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-452"),
    # ("CFG_LEVELS 2s ep=2 mh=F",
    #  "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_cfg_levels_two_step_lora_32_32_lr_3e-5_bs_64_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-226"),
    # ("CFG_SF 2s ep=2 mh=F",
    #  "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_cfg_struct_full_two_step_lora_32_32_lr_3e-5_bs_64_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-226"),
    # ("CFG_LSF 1s ep=10",
    #  "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_cfg_levels_struct_full_think_lora_32_32_lr_3e-5_bs_32_ep_10_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-2260"),
    # ("CFG_LSF 2s ep=5 mh=T",
    #  "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_cfg_levels_struct_full_two_step_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98_mh/checkpoint-1130"),
]

GEPA_PROMPTS = [
    "outputs/gepa_cruxeval_input_raw.yaml",
    "outputs/gepa_cruxeval_output_raw.yaml",
]

NAMESPACE             = "mtl"
MAX_CONCURRENT        = 7
POLL_INTERVAL         = 30
MAX_WAIT_MINUTES      = 300
RERUN_EMPTY_THRESHOLD = 0.20

# ── Model name parsing (mirrors run_batch_crux_eval.py) ──────────────────────

_REASONING_MAP = [
    ("runtime_combined",       "rc"),
    ("runtime_saturated",      "rs"),
    ("runtime_truncated",      "rtr"),
    ("runtime_loops",          "rl"),
    ("runtime_vars",           "rv"),
    ("runtime",                "rt"),
    ("cfg_levels_struct_full", "clsf"),
    ("cfg_struct_full",        "csf"),
    ("cfg_levels",             "cl"),
    ("cfg_struct",             "cs"),
    ("cfg",                    "cfg"),
    ("cast",                   "cast"),
    ("ast",                    "ast"),
    ("none",                   "n"),
    ("nl",                     "nl"),
]


def parse_model_name(full_name: str) -> dict:
    parts      = full_name.rsplit("/", 1)
    name_part  = parts[0]
    checkpoint = parts[1] if len(parts) == 2 else ""

    reasoning_key = abbrev = None
    add_no_think  = False

    for key, ab in _REASONING_MAP:
        if f"_{key}_no_think_" in name_part or f"_{key}_nothink_" in name_part:
            reasoning_key, abbrev = key, ab
            add_no_think = True
            break
        if f"_{key}_think_" in name_part:
            reasoning_key, abbrev = key, ab
            break
        if f"_{key}_two_step_" in name_part:
            reasoning_key, abbrev = key, ab
        if f"_{key}_three_step_" in name_part:
            reasoning_key, abbrev = key, ab

    if reasoning_key is None:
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
        f"{MODEL_PREFIX}{parsed['abbrev']}"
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


# ── Results helpers ───────────────────────────────────────────────────────────

def _output_dir(parsed: dict, prompt_path: str) -> str:
    prompt_name  = os.path.basename(prompt_path).replace(".yaml", "")
    think_suffix = "no_think" if parsed["add_no_think"] else "think"
    model_dir    = (
        f"fixed/lora/1-gpu/{parsed['base_model']}/{parsed['reasoning_key']}"
        f"/{parsed['name_part']}/{parsed['checkpoint']}"
    )
    return os.path.join(os.getcwd(), "cruxeval_results", prompt_name, think_suffix, model_dir)


def _empty_fraction(parsed: dict, prompt_path: str) -> float | None:
    scored = os.path.join(_output_dir(parsed, prompt_path), "scored_results.json")
    if not os.path.exists(scored):
        return None
    with open(scored) as f:
        d = json.load(f)
    gens  = d.get("raw_generations", {})
    if not gens:
        return None
    empty = sum(1 for v in gens.values() if not v or v[0].strip() == "")
    return empty / len(gens)


def run_eval_for_prompt(parsed: dict, served_name: str,
                        prompt_path: str, rerun_empty: bool = False) -> dict:
    model_name = served_name.removeprefix(MODEL_PREFIX)
    model_dir  = (
        f"fixed/lora/1-gpu/{parsed['base_model']}/{parsed['reasoning_key']}"
        f"/{parsed['name_part']}/{parsed['checkpoint']}"
    )
    cmd = [
        "uv", "run", "python", "src/eval/run_crux_eval.py",
        "--model-name",  model_name,
        "--model-dir",   model_dir,
        "--namespace",   NAMESPACE,
        "--prompt-path", prompt_path,
    ]
    if parsed["add_no_think"]:
        cmd.append("--no-think")
    if rerun_empty:
        cmd.append("--rerun-empty")

    _run(cmd, check=True)

    scored = os.path.join(_output_dir(parsed, prompt_path), "scored_results.json")
    try:
        with open(scored) as f:
            s = json.load(f)
        return {
            "prompt":    os.path.basename(prompt_path),
            "pass_at_1": s.get("pass_at_1"),
            "pass_at_5": s.get("pass_at_5"),
        }
    except Exception as exc:
        return {"prompt": os.path.basename(prompt_path), "error": str(exc)}


# ── Thesis model list ─────────────────────────────────────────────────────────

def load_thesis_models() -> list[tuple[str, str]]:
    """Return THESIS_MODELS after validating that each full_name is parseable."""
    result: list[tuple[str, str]] = []
    for label, full_name in THESIS_MODELS:
        try:
            parse_model_name(full_name)
        except ValueError as exc:
            print(f"[discover] Skipping {label!r}: {exc}", flush=True)
            continue
        result.append((label, full_name))
    print(f"[discover] {len(result)} thesis models queued.", flush=True)
    return result


# ── Single-model pipeline ─────────────────────────────────────────────────────

def process_model(modality: str, full_name: str, rerun_empty: bool = False) -> list[dict]:
    log = lambda msg: print(f"[{modality}] {msg}", flush=True)

    parsed      = parse_model_name(full_name)
    served_name = build_served_model_name(parsed)
    s3_path     = f"{S3_PREFIX}/{parsed['name_part']}/{parsed['checkpoint']}"

    log(f"served_name   = {served_name}")
    log(f"s3_path       = {s3_path}")
    log(f"reasoning_key = {parsed['reasoning_key']}  no_think={parsed['add_no_think']}")

    prompts_to_run: list[tuple[str, bool]] = []
    for p in GEPA_PROMPTS:
        if rerun_empty:
            frac = _empty_fraction(parsed, p)
            if frac is None:
                prompts_to_run.append((p, False))
            elif frac > RERUN_EMPTY_THRESHOLD:
                log(f"  {os.path.basename(p)}: {frac:.1%} empty — rerunning")
                prompts_to_run.append((p, True))
            else:
                log(f"  {os.path.basename(p)}: {frac:.1%} empty — below threshold, skipping")
        else:
            prompts_to_run.append((p, False))

    if not prompts_to_run:
        log("Nothing to run.")
        return []

    log("Deploying...")
    deploy(s3_path, served_name)

    log("Waiting for litellm: ok...")
    if not wait_for_litellm(served_name):
        log("ERROR: timed out — cleaning up")
        delete_deployment(served_name)
        raise RuntimeError(f"Model {served_name} never became ready")

    results = []
    try:
        for prompt_path, do_rerun in prompts_to_run:
            log(f"Running {os.path.basename(prompt_path)}{' (rerun-empty)' if do_rerun else ''}...")
            r = run_eval_for_prompt(parsed, served_name, prompt_path, rerun_empty=do_rerun)
            results.append(r)
            log(f"  {r}")
    finally:
        log("Deleting deployment...")
        delete_deployment(served_name)

    return results


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--max-concurrent", type=int, default=MAX_CONCURRENT,
                        help=f"Max simultaneous deployments (default: {MAX_CONCURRENT})")
    parser.add_argument("--rerun-empty", action="store_true", default=False,
                        help=f"Only re-run prompts with >{RERUN_EMPTY_THRESHOLD:.0%} empty generations")
    args = parser.parse_args()

    best_models = load_thesis_models()
    if not best_models:
        print("No thesis models could be parsed.", file=sys.stderr)
        sys.exit(1)

    print(f"\nQueued {len(best_models)} models × {len(GEPA_PROMPTS)} prompts, "
          f"max {args.max_concurrent} concurrent.\n", flush=True)

    all_results: list[tuple[str, list[dict] | str]] = []
    with ThreadPoolExecutor(max_workers=args.max_concurrent) as executor:
        futures = {
            executor.submit(process_model, modality, full_name, args.rerun_empty): modality
            for modality, full_name in best_models
        }
        for future in as_completed(futures):
            modality = futures[future]
            try:
                stats = future.result()
                all_results.append((modality, stats))
                print(f"\n[DONE] {modality}", flush=True)
            except Exception as exc:
                all_results.append((modality, str(exc)))
                print(f"\n[FAIL] {modality}  |  {exc}", flush=True)

    print("\n" + "=" * 80)
    print("FINAL SUMMARY — GEPA CRUXEval prompts")
    print("=" * 80)
    for modality, result in sorted(all_results):
        print(f"\n{modality}")
        if isinstance(result, list):
            for r in result:
                if "error" in r:
                    print(f"  {r['prompt']}: ERROR — {r['error']}")
                else:
                    print(f"  {r['prompt']}: pass@1={r['pass_at_1']:.2f}  pass@5={r['pass_at_5']:.2f}")
        else:
            print(f"  FAILED: {result}")
    print("=" * 80)
