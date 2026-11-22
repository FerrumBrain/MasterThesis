#!/usr/bin/env python3
"""
GEPA prompt optimisation + CRUXEval evaluation for raw LLaMA 3.1-8B.

Two pipelines run in parallel, each with its own dedicated model deployment:
  - input  pipeline: optimise for input  prediction → evaluate input_free
  - output pipeline: optimise for output prediction → evaluate output_free

Each pipeline:
  1. Deploys raw LLaMA under a unique served name.
  2. Runs GEPA optimisation (seed = input_few_shot_free / output_few_shot_free).
  3. Saves the best prompt to outputs/gepa_cruxeval_{mode}_raw.yaml.
  4. Runs CRUXEval generation + scoring against the optimised prompt.
  5. Deletes the deployment.

Usage:
    uv run python run_gepa_cruxeval.py
"""

import json
import os
import subprocess
import tempfile
import time
import yaml
from concurrent.futures import ThreadPoolExecutor, as_completed
from dotenv import load_dotenv

import gepa.optimize_anything as oa
from gepa.optimize_anything import (
    GEPAConfig, EngineConfig, ReflectionConfig, optimize_anything,
)

from src.utils import query_llm, Prompt, extract_last_python_code_block

MODEL_PREFIX = os.getenv("THESIS_MODEL_PREFIX", "")

load_dotenv()
ENV = os.environ.copy()
# GEPA's internal litellm calls read os.environ directly, so set credentials
# there (not just on ENV copy).  Must happen before any threads start.
os.environ["OPENAI_API_KEY"]  = os.environ.get("LITELLM_KEY", "")
os.environ["OPENAI_API_BASE"] = os.getenv("THESIS_BASE_URL", "http://localhost:8000/v1")

# ── Configuration ──────────────────────────────────────────────────────────────

NAMESPACE      = "mtl"
BASE_URL       = os.getenv("THESIS_BASE_URL", "http://localhost:8000/v1")
RAW_MODEL_PATH = "meta-llama/Llama-3.1-8B-Instruct"

REFLECTION_MODEL = "openai/claude-sonnet-4-6"

SEED_PROMPT_PATHS = {
    "input":  "prompts/cruxeval/input_few_shot_free.yaml",
    "output": "prompts/cruxeval/output_few_shot_free.yaml",
}

# Evaluation prompts written to a temp file and passed to run_crux_eval.py.
# These are the "free" variants so task_type detection (filename prefix) works.
EVAL_PROMPT_BASES = {
    "input":  "prompts/cruxeval/input_few_shot_free.yaml",
    "output": "prompts/cruxeval/output_few_shot_free.yaml",
}

DATA_PATH  = "cruxeval/data/cruxeval.jsonl"
OUTPUT_DIR = "outputs"

TRAIN_SIZE = 400
VAL_SIZE   = 100

MAX_METRIC_CALLS        = None   # no hard budget — stop by iteration count
MAX_CANDIDATE_PROPOSALS = 100

MAX_TOKENS  = 1024
TEMPERATURE = 0.0
MAX_RETRIES = 3
BACKOFF     = 1

POLL_INTERVAL    = 30    # seconds between litellm readiness checks
MAX_WAIT_MINUTES = 60

# ── Deployment helpers ──────────────────────────────────────────────────────────

def _run(cmd: list[str], **kwargs) -> subprocess.CompletedProcess:
    print(f"  $ {' '.join(cmd)}", flush=True)
    kwargs.setdefault("env", ENV)
    return subprocess.run(cmd, **kwargs)


def deploy(served_name: str) -> None:
    _run([
        "inference-deployment", "create", "--",
        "--config-path", "configs/code_modeling",
        "--config-name", "example-10min",
        f"namespace={NAMESPACE}",
        f"model.served_model_name={served_name}",
        f"model.model_path={RAW_MODEL_PATH}",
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


# ── GEPA optimisation ──────────────────────────────────────────────────────────

def _make_evaluator(mode: str, task_model_name: str):
    def _evaluate(candidate: dict, example: dict) -> tuple[float, dict]:
        if mode == "input":
            user = (candidate["user_template"]
                    .replace("{code}",   example["code"])
                    .replace("{output}", example["output"]))
        else:
            user = (candidate["user_template"]
                    .replace("{code}",  example["code"])
                    .replace("{input}", example["input"]))

        prompt = Prompt()
        prompt.system = candidate["system_prompt"]
        prompt.user   = user

        raw       = query_llm(prompt, MAX_RETRIES, BACKOFF, TEMPERATURE, MAX_TOKENS,
                              task_model_name, BASE_URL)
        predicted = extract_last_python_code_block(raw) or raw.strip()

        if mode == "input":
            predicted = f"f({predicted})"

        # For input mode: ground truth is the function's output (we predict the input).
        # For output mode: ground truth is the function's output (we predict it directly).
        # In both cases the CRUXEval ground truth lives in example["output"].
        expected = example["output"]
        correct  = float(predicted.strip() == expected.strip())

        oa.log(f"correct={bool(correct)} | predicted={predicted[:80]} | expected={expected[:80]}")
        return correct, {"Predicted": predicted[:200], "Expected": expected[:200]}

    return _evaluate


def run_gepa(mode: str, task_model_name: str) -> str:
    """Run GEPA optimisation; return path to saved best-candidate YAML."""
    log = lambda msg: print(f"[gepa/{mode}] {msg}", flush=True)

    with open(SEED_PROMPT_PATHS[mode]) as f:
        seed_yaml = yaml.safe_load(f)

    seed_candidate = {
        "system_prompt": seed_yaml["system"].strip(),
        "user_template": seed_yaml["user"].strip(),
    }

    with open(DATA_PATH) as f:
        raw_examples = [json.loads(line) for line in f]

    train = raw_examples[:TRAIN_SIZE]
    val   = raw_examples[TRAIN_SIZE:TRAIN_SIZE + VAL_SIZE]

    log(f"Optimising with {len(train)} train / {len(val)} val examples...")

    result = optimize_anything(
        seed_candidate=seed_candidate,
        evaluator=_make_evaluator(mode, task_model_name),
        dataset=train,
        valset=val,
        objective=(
            f"Maximise exact-match accuracy on CRUXEval {mode} prediction. "
            f"Given a Python function, predict the "
            f"{'input that produces a given output' if mode == 'input' else 'output for a given input'}."
        ),
        background=(
            "Answers must be valid Python literal(s) wrapped in a ```python block. "
            "No explanation, no extra text outside the code block."
        ),
        config=GEPAConfig(
            engine=EngineConfig(
                max_metric_calls=MAX_METRIC_CALLS,
                max_candidate_proposals=MAX_CANDIDATE_PROPOSALS,
            ),
            reflection=ReflectionConfig(reflection_lm=REFLECTION_MODEL),
        ),
    )

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_path = os.path.join(OUTPUT_DIR, f"gepa_cruxeval_{mode}_raw.yaml")
    # Remap GEPA candidate keys to the format run_crux_eval.py expects
    saved = {
        "system": result.best_candidate["system_prompt"],
        "user":   result.best_candidate["user_template"],
    }
    with open(out_path, "w") as f:
        yaml.dump(saved, f, allow_unicode=True, default_flow_style=False)

    log(f"Best prompt saved → {out_path}  (val score: {result.val_aggregate_scores[result.best_idx]:.4f})")
    return out_path


# ── CRUXEval evaluation ────────────────────────────────────────────────────────

def run_cruxeval(mode: str, optimised_yaml: str, task_model_name: str,
                 served_name: str) -> str:
    """
    Write a merged prompt YAML (base structure from EVAL_PROMPT_BASES[mode],
    but system/user overridden with the GEPA-optimised content), then invoke
    run_crux_eval.py against it.

    Returns a short result summary string.
    """
    log = lambda msg: print(f"[eval/{mode}] {msg}", flush=True)

    # Load the GEPA best candidate
    with open(optimised_yaml) as f:
        best = yaml.safe_load(f)

    # Build a prompt YAML in the format run_crux_eval.py expects:
    #   system: <str>
    #   user:   <str>
    # Keep the filename prefix ("input_..." / "output_...") so task_type detection works.
    prompt_data = {
        "system": best["system_prompt"],
        "user":   best["user_template"],
    }
    prefix = "input" if mode == "input" else "output"
    prompt_filename = f"{prefix}_few_shot_gepa_optimised_raw.yaml"

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=f"_{prompt_filename}", delete=False, dir="outputs"
    ) as tmp:
        yaml.dump(prompt_data, tmp, allow_unicode=True, default_flow_style=False)
        tmp_prompt_path = tmp.name

    # Rename so that the basename starts with "input" / "output" (task_type detection)
    named_path = os.path.join("outputs", prompt_filename)
    os.replace(tmp_prompt_path, named_path)

    model_dir = f"raw/llama31-raw/gepa_cruxeval_{mode}"

    log(f"Running CRUXEval with optimised prompt → {named_path}")
    result = subprocess.run(
        [
            "uv", "run", "python", "src/eval/run_crux_eval.py",
            "--model-name",  f"gepa-cruxeval-{mode}",
            "--model-dir",   model_dir,
            "--namespace",   NAMESPACE,
            "--prompt-path", named_path,
        ],
        env=ENV,
        check=False,
    )

    if result.returncode != 0:
        return f"FAILED: run_crux_eval.py exited with code {result.returncode}"

    # Read scored_results.json to report pass@1
    scored_path = os.path.join(
        os.getcwd(), "cruxeval_results",
        os.path.basename(named_path).replace(".yaml", ""),
        "think", model_dir,
        "scored_results.json",
    )
    if os.path.exists(scored_path):
        with open(scored_path) as f:
            scored = json.load(f)
        # scored_results.json format: {raw_generations, raw_scored_generations, pass_at_1, pass_at_5}
        pass_at_1 = scored.get("pass_at_1")
        raw_scored = scored.get("raw_scored_generations", {})
        total   = len(raw_scored)
        correct = sum(1 for v in raw_scored.values() if v and v[0])
        pct     = pass_at_1 if pass_at_1 is not None else (correct / total * 100 if total else 0)
        summary = f"pass@1={correct}/{total} ({pct:.2f}%)  → {scored_path}"
    else:
        summary = f"done (scored_results.json not found at {scored_path})"

    log(f"Done!  {summary}")
    return summary


# ── Per-mode pipeline ──────────────────────────────────────────────────────────

def run_pipeline(mode: str) -> str:
    """Full pipeline for one mode: deploy → gepa → eval → delete."""
    served_name      = f"{MODEL_PREFIX}gepa-cruxeval-{mode}"
    task_model_name  = f"{NAMESPACE}/{served_name}"
    log = lambda msg: print(f"[{mode}] {msg}", flush=True)

    log(f"Deploying {served_name}...")
    try:
        deploy(served_name)
    except subprocess.CalledProcessError as e:
        return f"FAILED: deploy error: {e}"

    log("Waiting for litellm: ok...")
    if not wait_for_litellm(served_name):
        log("ERROR: timed out waiting for model — cleaning up")
        delete_deployment(served_name)
        return "FAILED: deployment timeout"

    try:
        optimised_yaml = run_gepa(mode, task_model_name)
        summary        = run_cruxeval(mode, optimised_yaml, task_model_name, served_name)
        return summary
    except Exception as exc:
        log(f"Pipeline error: {exc}")
        return f"FAILED: {exc}"
    finally:
        log("Deleting deployment...")
        delete_deployment(served_name)


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Starting input + output GEPA-CRUXEval pipelines in parallel...\n", flush=True)

    results: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = {executor.submit(run_pipeline, mode): mode for mode in ("input", "output")}
        for future in as_completed(futures):
            mode = futures[future]
            try:
                summary = future.result()
            except Exception as exc:
                summary = f"FAILED: {exc}"
            results[mode] = summary
            print(f"\n[DONE] {mode:<8}  {summary}", flush=True)

    print("\n" + "=" * 70)
    print("FINAL SUMMARY")
    print("=" * 70)
    for mode in ("input", "output"):
        print(f"  {mode:<8}  {results.get(mode, 'not run')}")
    print("=" * 70)
