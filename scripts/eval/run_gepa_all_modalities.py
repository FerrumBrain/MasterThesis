#!/usr/bin/env python3
"""
Run GEPA prompt optimisation for AST, CAST, all RUNTIME variants, and all CFG variants
using raw LLaMA 3.1-8B (single-step, one-shot prompts only).

Each modality gets its own dedicated model deployment.  Up to 2 run in parallel.
Seed candidates are the standard per-modality prompts (prompt_{MODALITY}_reasoning.yaml).
Uses optimize_anything with max_candidate_proposals=100 (no call-count budget cap).

Prerequisites:
  - Piston sandbox running locally on port 2000
  - LITELLM_KEY set in .env (for JB LiteLLM proxy)
  - inference-deployment CLI available and configured

Usage:
    uv run python run_gepa_all_modalities.py [MODALITY ...]

    # Examples
    uv run python run_gepa_all_modalities.py                  # all modalities
    uv run python run_gepa_all_modalities.py AST CAST         # specific modalities

Outputs (per modality):
  outputs/gepa_codeforces_llama31_{modality_lower}.yaml   — best candidate
"""

import os
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import datasets
import yaml
from datasets import load_from_disk
from dotenv import load_dotenv
from gepa.optimize_anything import GEPAConfig, EngineConfig, ReflectionConfig, optimize_anything

from src.utils import (
    evaluate_solution,
    extract_last_python_code_block,
    format_problem_statement,
    load_prompt,
    query_llm,
    Prompt,
    replace_non_ascii,
)

MODEL_PREFIX = os.getenv("THESIS_MODEL_PREFIX", "")

load_dotenv()
ENV = os.environ.copy()

# ── Infrastructure ─────────────────────────────────────────────────────────────
NAMESPACE        = "mtl"
BASE_URL         = os.getenv("THESIS_BASE_URL", "http://localhost:8000/v1")
RAW_MODEL_PATH   = "meta-llama/Llama-3.1-8B-Instruct"
# Routed through JB LiteLLM proxy (OPENAI_API_BASE); openai/ prefix required.
REFLECTION_MODEL = "openai/claude-sonnet-4-6"

MAX_CONCURRENT   = 2
POLL_INTERVAL    = 30   # seconds between litellm status checks
MAX_WAIT_MINUTES = 600

# ── Data ───────────────────────────────────────────────────────────────────────
TRAIN_DATASET_PATH = "data/codeforces/raw/self_repair_merged_successful_train"
N_TRAIN_PROBLEMS   = 1000
GEPA_SEED          = 42

# ── GEPA ───────────────────────────────────────────────────────────────────────
MAX_CANDIDATE_PROPOSALS = 100   # exactly 100 proposal iterations, matching optimize_codeforces
MAX_METRIC_CALLS        = None  # no hard call budget — stop by iteration count

# ── Task LM ────────────────────────────────────────────────────────────────────
TASK_MAX_TOKENS      = 8192
TASK_TEMPERATURE     = 0.0
TASK_MAX_RETRIES     = 3
TASK_INITIAL_BACKOFF = 1

# ── Evaluation ─────────────────────────────────────────────────────────────────
PISTON_WORKERS      = 2
PISTON_HTTP_RETRIES = 2

# ── Modality table: (name, abbreviation for served-model-name) ─────────────────
MODALITIES = [
    # ("AST",                    "ast"),
    # ("CAST",                   "cast"),
    # ("RUNTIME",                "rt"),
    # ("RUNTIME_VARS",           "rv"),
    # ("RUNTIME_TRUNCATED",      "rtr"),
    # ("RUNTIME_LOOPS",          "rl"),
    # ("RUNTIME_SATURATED",      "rs"),
    # ("RUNTIME_COMBINED",       "rc"),
    # ("CFG",                    "cfg"),
    # ("CFG_LEVELS",             "cl"),
    ("CFG_STRUCT",             "cs"),
    ("CFG_STRUCT_FULL",        "csf"),
    # ("CFG_LEVELS_STRUCT_FULL", "clsf"),
]


# ── Deployment helpers ─────────────────────────────────────────────────────────
def _run(cmd: list[str], **kwargs) -> subprocess.CompletedProcess:
    print(f"  $ {' '.join(cmd)}")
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
        print(f"    [{served_name}] not ready, retrying in {POLL_INTERVAL}s...")
        time.sleep(POLL_INTERVAL)
    return False


def delete_deployment(served_name: str) -> None:
    proc = subprocess.Popen(
        ["inference-deployment", "delete", "-n", NAMESPACE, f"{served_name}/"],
        stdin=subprocess.PIPE, text=True, env=ENV,
    )
    proc.communicate(input="y\n")
    proc.wait()


# ── Data loading ───────────────────────────────────────────────────────────────
def load_train_problems(n: int = N_TRAIN_PROBLEMS, seed: int = GEPA_SEED) -> list[dict]:
    """Load `n` unique problems, enriched with problem statement metadata."""
    print(f"Loading training dataset from {TRAIN_DATASET_PATH}...")
    ds = load_from_disk(TRAIN_DATASET_PATH)

    has_description = "description" in ds.column_names
    problems_index_by_pid: dict[str, dict] = {}
    problems_index_by_ci: dict[tuple[str, str], dict] = {}

    if not has_description:
        print("  Enriching with metadata from open-r1/codeforces (this takes a moment)...")
        raw = datasets.load_dataset("open-r1/codeforces", "default", split="train")
        for p in raw:
            meta = {k: p.get(k, "") for k in
                    ("title", "description", "input_format", "output_format",
                     "examples", "note", "time_limit", "memory_limit")}
            pid = p.get("problem_id") or p.get("id")
            if pid:
                problems_index_by_pid[str(pid)] = meta
            c_id = p.get("contest_id") or p.get("contestId")
            p_idx = p.get("index") or p.get("problem_index")
            if c_id is not None and p_idx is not None:
                problems_index_by_ci[(str(c_id), str(p_idx))] = meta

    seen_pids: set[str] = set()
    unique: list[dict] = []
    for sample in ds:
        pid = str(sample.get("problem_id") or "")
        if not pid or pid in seen_pids:
            continue
        seen_pids.add(pid)
        enriched = dict(sample)
        if not has_description:
            meta = problems_index_by_pid.get(pid)
            if meta is None:
                c_id = str(enriched.get("contest_id") or enriched.get("contestId") or "")
                p_idx = str(enriched.get("problem_index") or enriched.get("index") or "")
                meta = problems_index_by_ci.get((c_id, p_idx))
            if meta:
                enriched = {**meta, **enriched}
        unique.append(enriched)

    rng = random.Random(seed)
    rng.shuffle(unique)
    problems = unique[:n]
    print(f"  Loaded {len(problems)} unique training problems.")
    return problems


# ── Per-example evaluator factory ──────────────────────────────────────────────
def make_evaluator(problem_statement_template: str, model_name: str):
    """Return an optimize_anything-compatible evaluator(candidate, example) -> (score, asi)."""

    def _evaluate(candidate: dict, example: dict) -> tuple[float, dict]:
        ps = format_problem_statement(example, problem_statement_template)
        user = replace_non_ascii(
            candidate["user_prompt"].replace("{problem_statement}", ps).strip()
        )

        prompt = Prompt()
        prompt.system = candidate["system_prompt"]
        prompt.user   = user

        raw = query_llm(
            prompt,
            TASK_MAX_RETRIES,
            TASK_INITIAL_BACKOFF,
            TASK_TEMPERATURE,
            TASK_MAX_TOKENS,
            model_name,
            BASE_URL,
        )
        if not raw:
            return 0.0, {"Error": "no_response"}

        code = extract_last_python_code_block(raw)
        if not code:
            return 0.0, {"Error": "no_code_block", "RawOutput": raw[:300]}

        try:
            test_results = evaluate_solution(
                code=code,
                all_tests=example.get("official_tests") or [],
                memory_limit=example.get("memory_limit", 256),
                time_limit=example.get("time_limit", 3.0),
                generated_checker=example.get("generated_checker"),
                input_mode=example.get("input_mode"),
                max_workers=PISTON_WORKERS,
                restart_every_n=0,
                restart_wait=10,
                http_retries=PISTON_HTTP_RETRIES,
            )
        except Exception as exc:
            return 0.0, {"Error": str(exc)[:300]}

        n_passed = sum(1 for r in test_results if r.get("ok"))
        total    = len(test_results)
        rate     = n_passed / total if total else 0.0

        asi: dict = {"PassRate": f"{rate:.1%}", "Passed": n_passed, "Total": total}
        failed = [r for r in test_results if not r.get("ok")]
        if failed:
            f = failed[0]
            piston_result = f.get("result", {})
            run = piston_result.get("run", {}) if isinstance(piston_result, dict) else {}
            asi["FailStdout"] = run.get("stdout", "")[:300]
            asi["FailStderr"] = run.get("stderr", "")[:200]

        return rate, asi

    return _evaluate


# ── Per-modality runner ────────────────────────────────────────────────────────
def run_gepa_for_modality(modality: str, abbrev: str, trainset: list[dict]) -> str:
    served_name = f"{MODEL_PREFIX}gepa-llama31-{abbrev}"
    model_full  = f"{NAMESPACE}/{served_name}"
    log = lambda msg: print(f"[{modality}] {msg}", flush=True)

    output_yaml = f"outputs/gepa_codeforces_llama31_{modality.lower()}.yaml"

    # Resume guard: skip if best-candidate YAML already written
    if os.path.exists(output_yaml):
        log(f"Output already exists: {output_yaml}  (skipping)")
        return "skipped"

    # Load seed candidate from the standard (non-GEPA) per-modality prompt
    prompt_path = f"prompts/codeforces/codeforces/prompt_{modality}_reasoning.yaml"
    if not os.path.exists(prompt_path):
        log(f"ERROR: prompt file not found — {prompt_path}")
        return "FAILED: missing prompt file"

    prompt_cfg = load_prompt(prompt_path)
    seed_candidate = {
        "system_prompt": prompt_cfg["system_prompt"].strip(),
        "user_prompt":   prompt_cfg["user_prompt"].strip(),
    }
    problem_statement_template = prompt_cfg.get("problem_statement", "").strip()

    log(f"Deploying {served_name}...")
    deploy(served_name)

    log("Waiting for litellm: ok...")
    if not wait_for_litellm(served_name):
        log("ERROR: timed out waiting for model — cleaning up")
        delete_deployment(served_name)
        return "FAILED: deployment timeout"

    log("Running GEPA optimisation (100 proposals)...")
    try:
        evaluator = make_evaluator(problem_statement_template, model_full)

        result = optimize_anything(
            seed_candidate=seed_candidate,
            evaluator=evaluator,
            dataset=trainset,
            objective=(
                "Maximize the fraction of Codeforces competitive programming problems "
                "solved correctly in Python3. A problem is solved when all test cases pass."
            ),
            background=(
                "Problems are algorithmic challenges with strict time and memory limits. "
                "Solutions must read from stdin (input()) and write to stdout (print()). "
                "No debug output. Python3 only."
            ),
            config=GEPAConfig(
                engine=EngineConfig(
                    max_metric_calls=MAX_METRIC_CALLS,
                    max_candidate_proposals=MAX_CANDIDATE_PROPOSALS,
                ),
                reflection=ReflectionConfig(reflection_lm=REFLECTION_MODEL),
            ),
        )

        best      = result.best_candidate
        best_score = getattr(result, "best_score", None) or getattr(result, "val_aggregate_scores", [0])[getattr(result, "best_idx", 0)]

        os.makedirs("outputs", exist_ok=True)
        with open(output_yaml, "w") as f:
            yaml.dump(best, f, default_flow_style=False, allow_unicode=True, sort_keys=False)

        summary = f"best_score={best_score:.4f}  candidates={MAX_CANDIDATE_PROPOSALS}  → {output_yaml}"
        log(f"Done!  {summary}")
        return summary

    except Exception as exc:
        log(f"GEPA optimisation raised: {exc}")
        return f"FAILED: {exc}"
    finally:
        log("Deleting deployment...")
        delete_deployment(served_name)


# ── Entry point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    os.environ["OPENAI_API_KEY"]  = os.environ["LITELLM_KEY"]
    os.environ["OPENAI_API_BASE"] = BASE_URL

    requested_names = [a.upper() for a in sys.argv[1:]]
    run_list = [(m, a) for m, a in MODALITIES if not requested_names or m in requested_names]
    if not run_list:
        print(f"No matching modalities.  Available: {[m for m, _ in MODALITIES]}")
        sys.exit(1)

    print(f"Loading {N_TRAIN_PROBLEMS} training problems...")
    trainset = load_train_problems()

    print(f"\nQueued {len(run_list)} modality/ies, max {MAX_CONCURRENT} concurrent.\n")

    results: list[tuple[str, str]] = []
    with ThreadPoolExecutor(max_workers=MAX_CONCURRENT) as executor:
        futures = {executor.submit(run_gepa_for_modality, m, a, trainset): m for m, a in run_list}
        for future in as_completed(futures):
            name = futures[future]
            try:
                stats = future.result()
                line = f"[DONE] {name:<25}  {stats}"
            except Exception as exc:
                line = f"[FAIL] {name:<25}  {exc}"
            print(f"\n{line}", flush=True)
            results.append((name, line))

    print("\n" + "=" * 80)
    print("FINAL SUMMARY")
    print("=" * 80)
    for _, line in sorted(results):
        print(line)
    print("=" * 80)
