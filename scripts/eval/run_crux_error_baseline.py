#!/usr/bin/env python3
"""
Run CRUXEval (input + output prediction, free prompt) 5 times each on raw LLaMA 3.1-8B
to measure run-to-run variance.

Each of the 10 runs gets its own dedicated model deployment; up to 3 run in parallel.
Results are written to cruxeval_results/error_baseline/{input,output}/run_{i}/ and
a summary with mean ± std is printed at the end.

Usage:
    uv run python run_crux_error_baseline.py
"""

import json
import logging
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from statistics import mean, stdev

import yaml
from dotenv import load_dotenv

from src.utils import Prompt, extract_last_python_code_block, query_llm

MODEL_PREFIX = os.getenv("THESIS_MODEL_PREFIX", "")

load_dotenv()
ENV = os.environ.copy()

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
log = logging.getLogger(__name__)

# ── Infrastructure ─────────────────────────────────────────────────────────────
NAMESPACE        = "mtl"
BASE_URL         = os.getenv("THESIS_BASE_URL", "http://localhost:8000/v1")
RAW_MODEL_PATH   = "meta-llama/Llama-3.1-8B-Instruct"

MAX_CONCURRENT   = 3
POLL_INTERVAL    = 30   # seconds between litellm status checks
MAX_WAIT_MINUTES = 20

# ── LLM ────────────────────────────────────────────────────────────────────────
MAX_TOKENS       = 10_000
MAX_RETRIES      = 5
INITIAL_BACKOFF  = 1
TEMPERATURE      = 0.0

# ── Paths ──────────────────────────────────────────────────────────────────────
DATA_PATH        = os.path.join(os.getcwd(), "cruxeval/data/cruxeval.jsonl")
CRUX_EVAL_DIR    = os.path.join(os.getcwd(), "cruxeval/evaluation")
OUTPUT_ROOT      = os.path.join(os.getcwd(), "cruxeval_results/error_baseline")

INPUT_PROMPT_PATH  = "prompts/cruxeval/input_few_shot_free.yaml"
OUTPUT_PROMPT_PATH = "prompts/cruxeval/output_few_shot_free.yaml"

N_RUNS = 5   # repetitions per task


# ── Deployment helpers ─────────────────────────────────────────────────────────
def _run(cmd: list[str], **kwargs) -> subprocess.CompletedProcess:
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
        "autoscaler.idle_seconds=3600",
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
        log.info(f"[{served_name}] not ready, retrying in {POLL_INTERVAL}s...")
        time.sleep(POLL_INTERVAL)
    return False


def delete_deployment(served_name: str) -> None:
    proc = subprocess.Popen(
        ["inference-deployment", "delete", "-n", NAMESPACE, f"{served_name}/"],
        stdin=subprocess.PIPE, text=True, env=ENV,
    )
    proc.communicate(input="y\n")
    proc.wait()


# ── CRUXEval generation + scoring ──────────────────────────────────────────────
def generate(model_name_full: str, prompt_path: str, task: str, out_dir: str) -> str:
    """Generate predictions for all 800 CRUXEval samples; return path to generations.json."""
    with open(prompt_path) as f:
        cfg = yaml.safe_load(f)
    system_prompt = cfg["system"]
    user_template = cfg["user"]

    generations: dict[str, list[str]] = {}
    with open(DATA_PATH) as f:
        for line in f:
            sample      = json.loads(line)
            sid         = sample["id"]
            code        = sample["code"]
            sample_in   = sample["input"]
            sample_out  = sample["output"]

            if task == "input":
                user = user_template.replace("{code}", code).replace("{output}", sample_out)
            else:
                user = user_template.replace("{code}", code).replace("{input}", sample_in)

            prompt = Prompt()
            prompt.system = system_prompt
            prompt.user   = user

            response = query_llm(
                prompt, MAX_RETRIES, INITIAL_BACKOFF,
                TEMPERATURE, MAX_TOKENS, model_name_full, BASE_URL,
            )
            extracted = extract_last_python_code_block(response or "")
            if extracted:
                if task == "input":
                    extracted = f"f({extracted})"
                generations[sid] = [extracted]
            else:
                generations[sid] = [""]

    gen_path = os.path.join(out_dir, "generations.json")
    with open(gen_path, "w") as f:
        json.dump(generations, f, indent=2)
    return gen_path


def score(gen_path: str, out_dir: str, task: str) -> float:
    """Run evaluate_generations.py and return pass@1."""
    scored_path = os.path.join(out_dir, "scored_results.json")
    result = subprocess.run(
        [
            "python", "evaluate_generations.py",
            "--generations_path",  os.path.abspath(gen_path),
            "--scored_results_path", os.path.abspath(scored_path),
            "--mode", task,
        ],
        cwd=CRUX_EVAL_DIR,
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"evaluate_generations.py failed:\n{result.stderr}")
    with open(scored_path) as f:
        return float(json.load(f)["pass_at_1"])


# ── Per-run worker ─────────────────────────────────────────────────────────────
def run_one(task: str, run_idx: int) -> tuple[str, int, float]:
    """Deploy model, generate, score, delete. Returns (task, run_idx, pass@1)."""
    # Short name to stay within k8s label limits
    abbrev      = "in" if task == "input" else "out"
    served_name = f"{MODEL_PREFIX}crux-err-{abbrev}{run_idx}"
    model_full  = f"{NAMESPACE}/{served_name}"
    prompt_path = INPUT_PROMPT_PATH if task == "input" else OUTPUT_PROMPT_PATH
    out_dir     = os.path.join(OUTPUT_ROOT, task, f"run_{run_idx}")
    os.makedirs(out_dir, exist_ok=True)

    log.info(f"[{task}/{run_idx}] deploying {served_name}...")
    deploy(served_name)

    if not wait_for_litellm(served_name):
        delete_deployment(served_name)
        raise RuntimeError(f"[{task}/{run_idx}] deployment timed out")

    log.info(f"[{task}/{run_idx}] generating 800 predictions...")
    try:
        gen_path  = generate(model_full, prompt_path, task, out_dir)
        pass_at_1 = score(gen_path, out_dir, task)
        log.info(f"[{task}/{run_idx}] pass@1 = {pass_at_1:.4f}")
        return task, run_idx, pass_at_1
    finally:
        log.info(f"[{task}/{run_idx}] deleting deployment...")
        delete_deployment(served_name)


# ── Entry point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    os.makedirs(OUTPUT_ROOT, exist_ok=True)

    jobs = [(task, i) for task in ("input", "output") for i in range(N_RUNS)]
    print(f"Queued {len(jobs)} runs ({N_RUNS}× input + {N_RUNS}× output), "
          f"max {MAX_CONCURRENT} in parallel.\n")

    results: list[tuple[str, int, float]] = []
    with ThreadPoolExecutor(max_workers=MAX_CONCURRENT) as executor:
        futures = {executor.submit(run_one, task, i): (task, i) for task, i in jobs}
        for future in as_completed(futures):
            task, i = futures[future]
            try:
                results.append(future.result())
            except Exception as exc:
                log.error(f"[{task}/{i}] FAILED: {exc}")
                results.append((task, i, float("nan")))

    # ── Summary ────────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)

    for task in ("input", "output"):
        vals = sorted(
            [(i, v) for t, i, v in results if t == task],
            key=lambda x: x[0],
        )
        print(f"\n{task.upper()} prediction (pass@1, %):")
        scores = []
        for i, v in vals:
            mark = f"{v*100:.2f}%" if v == v else "FAILED"
            print(f"  run {i}: {mark}")
            if v == v:
                scores.append(v * 100)
        if len(scores) > 1:
            print(f"  mean : {mean(scores):.2f}%")
            print(f"  std  : {stdev(scores):.2f}%")
            print(f"  range: {min(scores):.2f}% – {max(scores):.2f}%")

    print("=" * 60)
