#!/usr/bin/env python3
"""
Evaluate all GEPA-optimised prompts (outputs/gepa_codeforces_llama31_*.yaml)
on the Codeforces test split using raw LLaMA 3.1-8B.

Each YAML gets its own dedicated model deployment; up to MAX_CONCURRENT run in
parallel.  Results land in:
  codeforces_results/gepa_think/<modality>/

Usage:
    uv run python run_gepa_codeforces_eval.py [MODALITY ...]

    # Examples
    uv run python run_gepa_codeforces_eval.py            # all found YAMLs
    uv run python run_gepa_codeforces_eval.py ast cast   # specific modalities
"""

import glob
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from dotenv import load_dotenv

MODEL_PREFIX = os.getenv("THESIS_MODEL_PREFIX", "")

load_dotenv()
ENV = os.environ.copy()

# ── Infrastructure ──────────────────────────────────────────────────────────────
NAMESPACE        = "mtl"
BASE_URL         = os.getenv("THESIS_BASE_URL", "http://localhost:8000/v1")
RAW_MODEL_PATH   = "meta-llama/Llama-3.1-8B-Instruct"

MAX_CONCURRENT   = 3
POLL_INTERVAL    = 30   # seconds between litellm status checks
MAX_WAIT_MINUTES = 600

# ── Deployment helpers ──────────────────────────────────────────────────────────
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


# ── Per-modality eval ───────────────────────────────────────────────────────────
def run_eval_for_prompt(modality: str, prompt_yaml: str) -> str:
    served_name = f"{MODEL_PREFIX}gepa-eval-{modality}"
    model_name  = f"gepa-eval-{modality}"
    model_dir   = f"raw/llama31-raw/gepa_{modality}"
    log = lambda msg: print(f"[{modality}] {msg}", flush=True)

    # Resume guard: check if summary.json already exists
    output_dir = os.path.join(
        os.getcwd(), "codeforces_results", "gepa_think", model_dir,
    )
    summary_path = os.path.join(output_dir, "summary.json")
    if os.path.exists(summary_path):
        log(f"Summary already exists: {summary_path}  (skipping)")
        return "skipped"

    log(f"Deploying {served_name}...")
    deploy(served_name)

    log("Waiting for litellm: ok...")
    if not wait_for_litellm(served_name):
        log("ERROR: timed out waiting for model — cleaning up")
        delete_deployment(served_name)
        return "FAILED: deployment timeout"

    log(f"Running evaluation with prompt: {prompt_yaml}")
    try:
        result = subprocess.run(
            [
                "uv", "run", "python", "src/eval/run_codeforces_eval.py",
                "--model-name",     model_name,
                "--model-dir",      model_dir,
                "--reasoning-type", "GEPA",
                "--eval-on-test",
                "--prompt-path",    prompt_yaml,
                "--namespace",      NAMESPACE,
            ],
            env=ENV,
            check=False,
        )
        if result.returncode != 0:
            return f"FAILED: eval script exited with code {result.returncode}"

        # Read solve rate from summary.json
        if os.path.exists(summary_path):
            import json
            with open(summary_path) as f:
                s = json.load(f)
            solved   = s.get("problems_fully_solved", "?")
            total    = s.get("num_samples", "?")
            rate     = s.get("solve_rate", 0)
            summary  = f"solved={solved}/{total}  solve_rate={rate:.2%}  → {output_dir}"
        else:
            summary = f"done (no summary.json found) → {output_dir}"

        log(f"Done!  {summary}")
        return summary

    except Exception as exc:
        log(f"Eval raised: {exc}")
        return f"FAILED: {exc}"
    finally:
        log("Deleting deployment...")
        delete_deployment(served_name)


# ── Entry point ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Discover YAML files
    pattern = os.path.join("outputs", "gepa_codeforces_llama31_*.yaml")
    all_yamls = sorted(glob.glob(pattern))
    if not all_yamls:
        print(f"No GEPA prompt YAMLs found matching: {pattern}")
        sys.exit(1)

    # Build (modality, yaml_path) list, optionally filtered by CLI args
    requested = [a.lower() for a in sys.argv[1:]]
    run_list: list[tuple[str, str]] = []
    for yaml_path in all_yamls:
        # Extract modality from filename, e.g. gepa_codeforces_llama31_ast.yaml → ast
        stem = os.path.basename(yaml_path).replace("gepa_codeforces_llama31_", "").replace(".yaml", "")
        if not requested or stem in requested:
            run_list.append((stem, yaml_path))

    if not run_list:
        available = [
            os.path.basename(y).replace("gepa_codeforces_llama31_", "").replace(".yaml", "")
            for y in all_yamls
        ]
        print(f"No matching modalities.  Available: {available}")
        sys.exit(1)

    print(f"Found {len(run_list)} prompt(s) to evaluate:")
    for modality, yaml_path in run_list:
        print(f"  {modality:<30} {yaml_path}")
    print(f"\nMax {MAX_CONCURRENT} concurrent deployments.\n")

    results: list[tuple[str, str]] = []
    with ThreadPoolExecutor(max_workers=MAX_CONCURRENT) as executor:
        futures = {
            executor.submit(run_eval_for_prompt, modality, yaml_path): modality
            for modality, yaml_path in run_list
        }
        for future in as_completed(futures):
            modality = futures[future]
            try:
                stats = future.result()
                line  = f"[DONE] {modality:<30}  {stats}"
            except Exception as exc:
                line  = f"[FAIL] {modality:<30}  {exc}"
            print(f"\n{line}", flush=True)
            results.append((modality, line))

    print("\n" + "=" * 80)
    print("FINAL SUMMARY")
    print("=" * 80)
    for _, line in sorted(results):
        print(line)
    print("=" * 80)
