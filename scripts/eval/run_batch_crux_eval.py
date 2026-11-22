#!/usr/bin/env python3
"""
Batch CRUXEval evaluation script.

Deploys each model via inference-deployment, waits for litellm: ok,
runs run_crux_eval.py for each prompt (input/output × zero/few-shot),
then tears down the deployment.
Up to 3 models run simultaneously.

Usage:
    uv run python run_batch_crux_eval.py \\
        llama31-8b-lora_sonnet_synthetic_v1_train_ascii_cast_think_lora_16_32_lr_3e-5_bs_32_ep_2_mgn_1/checkpoint-228 \\
        llama31-8b-lora_sonnet_synthetic_v1_train_ascii_ast_think_lora_16_32_lr_3e-5_bs_32_ep_2_mgn_1/checkpoint-228

    # Or run all models listed in MODELS below:
    uv run python run_batch_crux_eval.py
"""

import json
import os
import re
import sys
import time
import subprocess
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dotenv import load_dotenv

MODEL_PREFIX = os.getenv("THESIS_MODEL_PREFIX", "")

load_dotenv()
ENV = os.environ.copy()

S3_PREFIX = os.getenv("THESIS_S3_PREFIX", "")
NAMESPACE = "mtl"
MAX_CONCURRENT = 5
POLL_INTERVAL = 30   # seconds between litellm status checks
MAX_WAIT_MINUTES = 300
RERUN_EMPTY_THRESHOLD = 0.20  # re-run prompt if fraction of empty generations exceeds this

# Prompt files to run for each model (relative to repo root)
# Each model is evaluated on input + output prediction for its own reasoning modality,
# plus the two free-reasoning prompts (model chooses its own strategy).
_MODALITY_PROMPT_MAP = {
    "none":                   ("input_few_shot_none",                   "output_few_shot_none"),
    "nl":                     ("input_few_shot_nl",                     "output_few_shot_nl"),
    "ast":                    ("input_few_shot_ast",                    "output_few_shot_ast"),
    "cast":                   ("input_few_shot_cast",                   "output_few_shot_cast"),
    "runtime":                ("input_few_shot_runtime",                "output_few_shot_runtime"),
    "runtime_truncated":      ("input_few_shot_runtime_truncated",      "output_few_shot_runtime_truncated"),
    "runtime_saturated":      ("input_few_shot_runtime_saturated",      "output_few_shot_runtime_saturated"),
    "runtime_loops":          ("input_few_shot_runtime_loops",          "output_few_shot_runtime_loops"),
    "runtime_vars":           ("input_few_shot_runtime_vars",           "output_few_shot_runtime_vars"),
    "runtime_combined":       ("input_few_shot_runtime_combined",       "output_few_shot_runtime_combined"),
    "cfg":                    ("input_few_shot_cfg",                    "output_few_shot_cfg"),
    "cfg_struct":             ("input_few_shot_cfg_struct",             "output_few_shot_cfg_struct"),
    "cfg_levels":             ("input_few_shot_cfg_levels",             "output_few_shot_cfg_levels"),
    "cfg_struct_full":        ("input_few_shot_cfg_struct_full",        "output_few_shot_cfg_struct_full"),
    "cfg_levels_struct_full": ("input_few_shot_cfg_levels_struct_full", "output_few_shot_cfg_levels_struct_full"),
}
_FREE_PROMPTS = [
    "prompts/cruxeval/input_few_shot_free.yaml",
    "prompts/cruxeval/output_few_shot_free.yaml",
]

def _prompts_for_model(parsed: dict) -> list[str]:
    """Return the prompt paths to run for a given model: free-prompt only."""
    return list(_FREE_PROMPTS)

# Fallback list used only when PROMPTS is referenced directly (unused in process_model)
PROMPTS = _FREE_PROMPTS

# Maps fragment found in model name → (reasoning key, short abbreviation for served_model_name)
# Checked in order — longer patterns must come first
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
    """Extract reasoning key, think mode, rank, alpha, lr, ep from a model path."""
    parts = full_name.rsplit("/", 1)
    name_part = parts[0]
    checkpoint = parts[1] if len(parts) == 2 else ""

    reasoning_key = abbrev = None
    add_no_think = False

    for key, ab in _REASONING_MAP:
        if f"_{key}_no_think_" in name_part or f"_{key}_nothink_" in name_part:
            reasoning_key, abbrev = key, ab
            add_no_think = True
            break
        if f"_{key}_think_" in name_part:
            reasoning_key, abbrev = key, ab
            add_no_think = False
            break
        if f"_{key}_two_step_" in name_part:
            reasoning_key, abbrev = key, ab
            add_no_think = False

    if reasoning_key is None:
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
    mask_history = "_mh" in name_part or bool(re.search(r'_mh_', name_part))

    return {
        "name_part":     name_part,
        "checkpoint":    checkpoint,
        "reasoning_key": reasoning_key,
        "abbrev":        abbrev,
        "add_no_think":  add_no_think,
        "rank":          rank,
        "alpha":         alpha,
        "lr":            lr,
        "ep":            ep,
        "two_step":      two_step,
        "mask_history":  mask_history,
        "base_model":    base_model,
    }


def build_served_model_name(parsed: dict) -> str:
    name = (
        f"{MODEL_PREFIX}{parsed['abbrev']}"
        f"_rank_{parsed['rank']}_a_{parsed['alpha']}"
        f"_lr_{parsed['lr']}_ep_{parsed['ep']}"
    )
    if parsed["two_step"]:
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


def delete_deployment(served_model_name: str) -> None:
    proc = subprocess.Popen(
        ["inference-deployment", "delete", "-n", NAMESPACE, f"{served_model_name}/"],
        stdin=subprocess.PIPE, text=True, env=ENV,
    )
    proc.communicate(input="y\n")
    proc.wait()


def _output_dir(parsed: dict, prompt_path: str) -> str:
    prompt_name = os.path.basename(prompt_path).replace(".yaml", "")
    think_suffix = "no_think" if parsed["add_no_think"] else "think"
    model_dir = (
        f"fixed/lora/1-gpu/{parsed['base_model']}/{parsed['reasoning_key']}"
        f"/{parsed['name_part']}/{parsed['checkpoint']}"
    )
    return os.path.join(os.getcwd(), "cruxeval_results", prompt_name, think_suffix, model_dir)


def _empty_fraction(parsed: dict, prompt_path: str) -> float | None:
    """Return the fraction of empty generations for an existing run, or None if not yet run."""
    scored = os.path.join(_output_dir(parsed, prompt_path), "scored_results.json")
    if not os.path.exists(scored):
        return None
    with open(scored) as f:
        d = json.load(f)
    gens = d.get("raw_generations", {})
    if not gens:
        return None
    empty = sum(1 for v in gens.values() if not v or v[0].strip() == "")
    return empty / len(gens)


def run_eval_for_prompt(parsed: dict, served_model_name: str, prompt_path: str, rerun_empty: bool = False) -> dict:
    """Run run_crux_eval.py for one prompt file. Returns summary dict."""
    model_name = served_model_name.removeprefix(MODEL_PREFIX)
    output_dir = _output_dir(parsed, prompt_path)

    cmd = [
        "uv", "run", "python", "src/eval/run_crux_eval.py",
        "--model-name",  model_name,
        "--model-dir",   f"fixed/lora/1-gpu/{parsed['base_model']}/{parsed['reasoning_key']}/{parsed['name_part']}/{parsed['checkpoint']}",
        "--namespace",   NAMESPACE,
        "--prompt-path", prompt_path,
    ]
    if parsed["add_no_think"]:
        cmd.append("--no-think")
    if rerun_empty:
        cmd.append("--rerun-empty")

    _run(cmd, check=True)

    scored = os.path.join(output_dir, "scored_results.json")
    try:
        with open(scored) as f:
            s = json.load(f)
        return {"prompt": os.path.basename(prompt_path), "pass_at_1": s.get("pass_at_1"), "pass_at_5": s.get("pass_at_5")}
    except Exception as exc:
        return {"prompt": os.path.basename(prompt_path), "error": str(exc)}


def process_model(full_name: str, rerun_empty: bool = False) -> list[dict]:
    tag = full_name.split("/")[-1]
    log = lambda msg: print(f"[{tag}] {msg}", flush=True)

    log("Parsing model name...")
    parsed = parse_model_name(full_name)
    served_model_name = build_served_model_name(parsed)
    model_path_s3 = f"{S3_PREFIX}/{parsed['name_part']}/{parsed['checkpoint']}"

    log(f"served_model_name = {served_model_name}")
    log(f"s3_path           = {model_path_s3}")
    log(f"reasoning_key     = {parsed['reasoning_key']}")
    log(f"add_no_think      = {parsed['add_no_think']}")

    all_prompts = _prompts_for_model(parsed)

    if rerun_empty:
        # Only include prompts whose existing run has > threshold fraction of empty generations.
        prompts_to_run = []
        for p in all_prompts:
            frac = _empty_fraction(parsed, p)
            if frac is None:
                log(f"  {os.path.basename(p)}: no existing results — will run fresh")
                prompts_to_run.append((p, False))
            elif frac > RERUN_EMPTY_THRESHOLD:
                log(f"  {os.path.basename(p)}: {frac:.1%} empty — will rerun empty samples")
                prompts_to_run.append((p, True))
            else:
                log(f"  {os.path.basename(p)}: {frac:.1%} empty — below threshold, skipping")
        if not prompts_to_run:
            log("Nothing to rerun for this model.")
            return []
    else:
        prompts_to_run = [(p, False) for p in all_prompts]

    log("Deploying...")
    deploy(model_path_s3, served_model_name)

    log("Waiting for litellm: ok...")
    if not wait_for_litellm(served_model_name):
        log("ERROR: timed out waiting for model — cleaning up")
        delete_deployment(served_model_name)
        raise RuntimeError(f"Model {served_model_name} never became ready")

    results = []
    try:
        for prompt_path, do_rerun in prompts_to_run:
            log(f"Running eval for {os.path.basename(prompt_path)}{' (rerun-empty)' if do_rerun else ''}...")
            result = run_eval_for_prompt(parsed, served_model_name, prompt_path, rerun_empty=do_rerun)
            results.append(result)
            log(f"  {result}")
    finally:
        log("Deleting deployment...")
        delete_deployment(served_model_name)

    return results


# ── Models to evaluate ────────────────────────────────────────────────────────
# Three configs whose CRUXEval cells are marked "---" in tab:crux_results.
# Corresponds to modalities where the best Codeforces config changed after the
# ep=2 bs=64 sweep (run_batch_eval 2026-04-27).
# All runs use free-prompt only (input_few_shot_free + output_few_shot_free).
MODELS: list[str] = [
    # ── Previously scheduled (ep=2 bs=64 new-best configs, tab:crux_results) ──────
    # RUNTIME_VARS two-step: ep=2 mh=T (16/422) — new best
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_runtime_vars_two_step_lora_32_32_lr_3e-5_bs_64_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98_mh/checkpoint-218",
    # CFG_LEVELS two-step: ep=2 mh=F (14/422) — new best
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_cfg_levels_two_step_lora_32_32_lr_3e-5_bs_64_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-226",
    # CFG_STRUCT_FULL two-step: ep=2 mh=F (16/422) — new best
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_cfg_struct_full_two_step_lora_32_32_lr_3e-5_bs_64_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-226",

    # ── Tied-best configs (same Codeforces solve count as already-evaluated config) ─
    # RUNTIME two-step ep=5 mh=F (18/422) — ties single-step ep=7
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_runtime_two_step_lora_32_32_lr_3e-5_bs_64_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-545",
    # RUNTIME_LOOPS two-step ep=5 mh=T (18/422) — ties two-step ep=5 mh=F
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_runtime_loops_two_step_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98_mh/checkpoint-1085",
    # RUNTIME_COMB two-step ep=2 mh=F (18/422) — three-way tie
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_runtime_combined_two_step_lora_32_32_lr_3e-5_bs_64_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-218",
    # RUNTIME_COMB two-step ep=5 mh=T (18/422) — three-way tie
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_runtime_combined_two_step_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98_mh/checkpoint-1085",
    # CFG_LSF single-step ep=10 (12/422) — ties two-step ep=5 mh=T
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_cfg_levels_struct_full_think_lora_32_32_lr_3e-5_bs_32_ep_10_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-2260",
]
# ──────────────────────────────────────────────────────────────────────────────


if __name__ == "__main__":
    _main_parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    _main_parser.add_argument("models", nargs="*", help="Model paths to evaluate (default: MODELS list)")
    _main_parser.add_argument(
        "--rerun-empty",
        action="store_true",
        default=False,
        help=(
            f"For each model, only re-run prompt files whose existing scored_results.json "
            f"has >{RERUN_EMPTY_THRESHOLD:.0%} empty generations. "
            "Passes --rerun-empty to run_crux_eval.py so only the empty sample_ids are queried."
        ),
    )
    _main_args = _main_parser.parse_args()

    model_names = _main_args.models or MODELS
    rerun_empty = _main_args.rerun_empty

    if not model_names:
        print(__doc__)
        sys.exit(1)

    print(f"Queued {len(model_names)} model(s), max {MAX_CONCURRENT} concurrent.")
    if rerun_empty:
        print(f"Mode: rerun-empty (threshold={RERUN_EMPTY_THRESHOLD:.0%})\n")
    else:
        print()

    all_results: list[tuple[str, list[dict] | str]] = []

    with ThreadPoolExecutor(max_workers=MAX_CONCURRENT) as executor:
        futures = {executor.submit(process_model, name, rerun_empty): name for name in model_names}
        for future in as_completed(futures):
            name = futures[future]
            try:
                stats = future.result()
                label = f"[DONE] {name}"
                all_results.append((name, stats))
            except Exception as exc:
                label = f"[FAIL] {name}  |  {exc}"
                all_results.append((name, str(exc)))
            print(f"\n{label}", flush=True)

    print("\n" + "=" * 80)
    print("FINAL SUMMARY")
    print("=" * 80)
    for name, result in all_results:
        print(f"\n{name}")
        if isinstance(result, list):
            for r in result:
                if "error" in r:
                    print(f"  {r['prompt']}: ERROR — {r['error']}")
                else:
                    print(f"  {r['prompt']}: pass@1={r['pass_at_1']:.2f}  pass@5={r['pass_at_5']:.2f}")
        else:
            print(f"  FAILED: {result}")
    print("=" * 80)
