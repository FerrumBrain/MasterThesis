"""
Generate best-of-N training data from open-r1/codeforces verifiable train split.

For each problem, queries a model N times independently (with non-zero temperature).
If any attempt passes all tests, that solution is kept as the training example.

Saves train/val splits (stratified by rating bucket, 80/20) as HF datasets,
plus a JSONL with all results.
"""

import json
import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
from datasets import load_dataset, Dataset
from dotenv import load_dotenv
from tqdm import tqdm

from src.utils import (

    Prompt,
    query_llm,
    format_problem_statement,
    extract_last_python_code_block,
    evaluate_solution,
)

NAMESPACE = os.getenv("THESIS_NAMESPACE", "")
MODEL_PREFIX = os.getenv("THESIS_MODEL_PREFIX", "")

load_dotenv()

# ── Constants ────────────────────────────────────────────────────────────────

MODEL_NAME = f"{NAMESPACE}/{MODEL_PREFIX}qwen3-coder-30b"
BASE_URL = os.getenv("THESIS_BASE_URL", "http://localhost:8000/v1")
MAX_TOKENS = None
TEMPERATURE = 0.6
LLM_MAX_RETRIES = 5       # retries on API failure (backoff)
INITIAL_BACKOFF = 1

N_SAMPLES = 5             # independent attempts per problem

SYSTEM_PROMPT = """\
You are an expert competitive programmer. You will be given a problem statement, \
test case constraints and example test inputs and outputs. Please provide a complete \
implementation in Python 3 that respects memory and time limits.

Your solution must read all input exclusively using the built-in input() function and write all \
output exclusively using the built-in print() function. Do not use sys.stdin, sys.stdout, file I/O, \
or any other I/O method.
Do not include any debug prints or additional output.
Do not include any comments in the code.

You may reason about the problem before writing the solution. \
Your response must always end with a single code block containing the final solution:
```python
<your code here>
```\
"""

PROBLEM_STATEMENT_TEMPLATE = """\
Execution time limit: {time_limit}
Memory limit: {memory_limit}

# Problem
{description}

## Input Format
{input_format}

## Output Format
{output_format}

{examples}

## Note
{note}\
"""

USER_PROMPT_TEMPLATE = """\
{problem_statement}
{editorial_section}
Now solve the problem and return the code. \
Remember: use input() for reading input and print() for output.\
"""

MAX_WORKERS = 3
RESTART_PISTON_EVERY = 1000
RESTART_WAIT = 10
HTTP_RETRIES = 3
LLM_TIMEOUT = 120   # seconds before an LLM call is abandoned

SEED = 42
VAL_SPLIT = 0.2

OUTPUT_DIR = os.path.join(os.getcwd(), "data", "codeforces", "best_of_n")
OUTPUT_JSONL = os.path.join(OUTPUT_DIR, "results.jsonl")

RATING_BUCKETS = [
    ("800-999",   800,  999),
    ("1000-1199", 1000, 1199),
    ("1200-1399", 1200, 1399),
    ("1400-1599", 1400, 1599),
    ("1600-1799", 1600, 1799),
    ("1800-1999", 1800, 1999),
    ("2000-2199", 2000, 2199),
    ("2200-2399", 2200, 2399),
    ("2400-2599", 2400, 2599),
    ("2600-2799", 2600, 2799),
    ("2800-2999", 2800, 2999),
    ("3000-3199", 3000, 3199),
    ("3200-3399", 3200, 3399),
]


# ── Helpers ──────────────────────────────────────────────────────────────────

def _rating_bucket(rating):
    if rating is None:
        return "unrated"
    if rating >= 3400:
        return "3400+"
    for label, low, high in RATING_BUCKETS:
        if low <= rating <= high:
            return label
    return "<800" if rating < 800 else "other"


def run_tests(code: str, problem: dict) -> tuple[int, int]:
    """Return (passed, total). Tests are run sequentially (max_workers=1)
    because problems themselves are already processed in parallel."""
    all_tests = problem["official_tests"]
    if not all_tests:
        return 0, 0

    results = evaluate_solution(
        code,
        all_tests,
        problem["memory_limit"],
        problem["time_limit"],
        problem["generated_checker"],
        problem["input_mode"],
        max_workers=1,
        restart_every_n=RESTART_PISTON_EVERY,
        restart_wait=RESTART_WAIT,
        http_retries=HTTP_RETRIES,
    )
    passed = sum(1 for r in results if r["ok"])
    return passed, len(results)


def stratified_split(df: pd.DataFrame, target_col: str, test_size: float, random_state: int):
    rng = np.random.default_rng(random_state)
    train_idx, test_idx = [], []
    for _, group in df.groupby(target_col):
        n = len(group)
        if n == 0:
            continue
        n_test = max(1, int(round(n * test_size))) if n >= 2 else 0
        shuffled = group.index.values.copy()
        rng.shuffle(shuffled)
        test_idx.extend(shuffled[:n_test])
        train_idx.extend(shuffled[n_test:])
    return df.loc[train_idx], df.loc[test_idx]


def save_hf_splits(results: list[dict], output_dir: str) -> None:
    for split in ("train", "val"):
        rows = [
            {
                "problem_id":    r["problem_id"],
                "rating":        r["rating"],
                "rating_bucket": r["rating_bucket"],
                "passed":        r["passed"],
                "source":        r["winning_source"],
                "response":      r["winning_response"],
                "user_prompt":   r["user_prompt"],
                "n_attempts":    r["n_attempts"],
            }
            for r in results
            if r["split"] == split and r["passed"]
        ]
        if rows:
            Dataset.from_list(rows).save_to_disk(os.path.join(output_dir, split))


# ── LLM call with timeout ─────────────────────────────────────────────────────

def _query_with_timeout(prompt: Prompt) -> str | None:
    """Run query_llm in a daemon thread; retry up to LLM_MAX_RETRIES times on timeout."""
    for attempt in range(1, LLM_MAX_RETRIES + 1):
        result: list[str | None] = [None]

        def _target() -> None:
            result[0] = query_llm(
                prompt, LLM_MAX_RETRIES, INITIAL_BACKOFF,
                TEMPERATURE, MAX_TOKENS, MODEL_NAME, BASE_URL,
            )

        t = threading.Thread(target=_target, daemon=True)
        t.start()
        t.join(timeout=LLM_TIMEOUT)

        if not t.is_alive():
            return result[0]

        logging.warning(
            "LLM query timed out after %ds (attempt %d/%d)",
            LLM_TIMEOUT, attempt, LLM_MAX_RETRIES,
        )

    logging.warning("LLM query timed out %d times – giving up", LLM_MAX_RETRIES)
    return None


# ── Per-problem worker ────────────────────────────────────────────────────────

def _process_problem(sample: dict, train_ids: set[str]) -> dict:
    """Sample N solutions independently and keep the first one that passes all tests.
    Called from a thread pool – must not write to shared state."""
    problem_id = str(sample["id"])
    problem_statement = format_problem_statement(sample, PROBLEM_STATEMENT_TEMPLATE)
    editorial = sample.get("editorial") or ""
    editorial_section = f"\n## Editorial\n{editorial}" if editorial else ""

    user_prompt = USER_PROMPT_TEMPLATE.format(
        problem_statement=problem_statement,
        editorial_section=editorial_section,
    ).strip()

    prompt = Prompt()
    prompt.system = SYSTEM_PROMPT
    prompt.user = user_prompt

    record = {
        "problem_id":      problem_id,
        "split":           "train" if problem_id in train_ids else "val",
        "rating":          sample.get("rating"),
        "rating_bucket":   _rating_bucket(sample.get("rating")),
        "passed":          False,
        "n_attempts":      0,
        "user_prompt":     user_prompt,
        "winning_source":  None,
        "winning_response": None,
    }

    for i in range(1, N_SAMPLES + 1):
        logging.info("Problem %s – sample %d/%d", problem_id, i, N_SAMPLES)
        record["n_attempts"] = i

        response = _query_with_timeout(prompt)
        if response is None:
            logging.warning("Problem %s sample %d: no response or timeout", problem_id, i)
            continue

        code = extract_last_python_code_block(response)
        if not code:
            logging.warning("Problem %s sample %d: no code block", problem_id, i)
            continue

        passed, total = run_tests(code, sample)
        if total > 0 and passed == total:
            record["passed"] = True
            record["winning_source"] = code
            record["winning_response"] = response
            logging.info("Problem %s: PASSED on sample %d/%d", problem_id, i, N_SAMPLES)
            break
        else:
            logging.info("Problem %s sample %d: %d/%d tests passed", problem_id, i, passed, total)

    if not record["passed"]:
        logging.info("Problem %s: no passing solution in %d samples", problem_id, N_SAMPLES)

    return record


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    logging.info("Loading open-r1/codeforces verifiable train split…")
    ds_raw = load_dataset("open-r1/codeforces", "verifiable", split="train")
    logging.info("Loaded %d raw samples", len(ds_raw))

    def is_verifiable(x):
        return (
            x["input_mode"] == "stdio"
            and x["official_tests"] is not None
            and len(x["official_tests"]) > 0
            and x["interaction_format"] is None
            and x["examples"] is not None
            and len(x["examples"]) > 0
        )

    ds = ds_raw.filter(is_verifiable)
    logging.info("After filtering: %d problems", len(ds))

    buckets = [_rating_bucket(r) for r in ds["rating"]]
    ids = [str(x) for x in ds["id"]]

    df_problems = pd.DataFrame({"id": ids, "bucket": buckets})
    df_train_p, df_val_p = stratified_split(df_problems, "bucket", VAL_SPLIT, SEED)
    train_ids = set(df_train_p["id"])
    logging.info("Train problems: %d  Val problems: %d", len(train_ids), len(df_val_p))

    # Resume support
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    done_ids: set[str] = set()
    all_results: list[dict] = []

    if os.path.exists(OUTPUT_JSONL):
        with open(OUTPUT_JSONL) as f:
            for line in f:
                entry = json.loads(line)
                all_results.append(entry)
                done_ids.add(entry["problem_id"])
        logging.info("Resumed: %d problems already done", len(done_ids))

    pending = [sample for sample in ds if str(sample["id"]) not in done_ids]
    logging.info("Problems to process: %d", len(pending))

    write_lock = threading.Lock()

    with open(OUTPUT_JSONL, "a") as jsonl_file:
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = {
                executor.submit(_process_problem, sample, train_ids): sample
                for sample in pending
            }
            for future in tqdm(as_completed(futures), total=len(futures), desc="Generating best-of-N data"):
                try:
                    record = future.result()
                except Exception as exc:
                    sample = futures[future]
                    logging.error("Problem %s raised an exception: %s", sample["id"], exc)
                    continue

                with write_lock:
                    jsonl_file.write(json.dumps(record) + "\n")
                    jsonl_file.flush()
                all_results.append(record)

    logging.info("Saving final HF datasets…")
    save_hf_splits(all_results, OUTPUT_DIR)

    total = len(all_results)
    passed_total = sum(1 for r in all_results if r["passed"])
    logging.info(
        "Done. %d problems processed, %d solved (%.1f%%)",
        total, passed_total, 100 * passed_total / total if total else 0,
    )


if __name__ == "__main__":
    main()
