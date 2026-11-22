"""
Generate self-repair training data from open-r1/codeforces verifiable train split.

For each problem, queries a model to generate a solution, runs it against tests,
and if it fails sends the failure info back in the same chat for up to MAX_RETRIES
repair attempts.

Saves train/val splits (stratified by rating bucket, 80/20) as HF datasets,
plus a JSONL with all conversation trajectories.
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

load_dotenv()

# ── Constants ────────────────────────────────────────────────────────────────

MODEL_NAME = "anthropic/claude-sonnet-4-6"
BASE_URL = os.getenv("THESIS_BASE_URL", "http://localhost:8000/v1")
MAX_TOKENS = 50000
TEMPERATURE = None
LLM_MAX_RETRIES = 5       # retries on API failure (backoff)
INITIAL_BACKOFF = 1

MAX_REPAIR_ATTEMPTS = 5   # max feedback-and-retry loops per problem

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

REPAIR_PROMPT_TEMPLATE = """\
{problem_statement}
{editorial_section}
{attempts_history}
Please provide a corrected solution. \
Remember: use input() for reading input and print() for output.\
"""

ATTEMPT_BLOCK_TEMPLATE = """\
## Attempt {n}
Your solution:
```python
{code}
```
{feedback}\
"""

MAX_TEST_DISPLAY_CHARS = 500   # hide test input/output above this size

MAX_WORKERS = 3
RESTART_PISTON_EVERY = 1000
RESTART_WAIT = 10
HTTP_RETRIES = 3
LLM_TIMEOUT = 120   # seconds before an LLM call is abandoned

SEED = 42
VAL_SPLIT = 0.2

OUTPUT_DIR = os.path.join(os.getcwd(), "data", "codeforces", "self_repair")
OUTPUT_JSONL = os.path.join(OUTPUT_DIR, "trajectories.jsonl")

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


def _format_failed_test_feedback(test_result: dict, test_case: dict) -> str:
    """Build a user feedback message describing a failed test."""
    test_input  = test_case["input"]
    test_output = test_case["output"]
    is_big = (
        len(test_input)  > MAX_TEST_DISPLAY_CHARS
        or len(test_output) > MAX_TEST_DISPLAY_CHARS
    )

    lines = ["Your solution failed on a test case."]

    if is_big:
        lines.append("\nThe failing test case is too large to display.")
    else:
        lines.append(f"\nInput:\n{test_input}")
        lines.append(f"\nExpected output:\n{test_output}")

    r = test_result.get("result")
    if r:
        run = r.get("run", {})
        actual = run.get("stdout", "").strip()
        stderr = run.get("stderr", "").strip()
        compile_info = r.get("compile", {})
        compile_stderr = compile_info.get("stderr", "").strip() if compile_info else ""

        if compile_info and compile_info.get("code", 0) != 0:
            lines.append(f"\nCompilation error:\n{compile_stderr}")
        elif actual and not is_big:
            lines.append(f"\nYour output:\n{actual}")
        elif stderr:
            lines.append(f"\nRuntime error / stderr:\n{stderr}")
    elif "error" in test_result:
        lines.append(f"\nError: {test_result['error']}")

    lines.append("\nPlease fix your solution and return the corrected code.")
    return "\n".join(lines)


def run_tests(code: str, problem: dict) -> tuple[int, int, list[dict]]:
    """Return (passed, total, results). Tests are run sequentially (max_workers=1)
    because problems themselves are already processed in parallel."""
    all_tests = problem["official_tests"]
    if not all_tests:
        return 0, 0, []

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
    return passed, len(results), results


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


def save_hf_splits(trajectories: list[dict], output_dir: str) -> None:
    for split in ("train", "val"):
        rows = [
            {
                "problem_id":    t["problem_id"],
                "rating":        t["rating"],
                "rating_bucket": t["rating_bucket"],
                "final_passed":  t["final_passed"],
                "num_turns":     len(t["turns"]),
                "turns":         json.dumps(t["turns"]),
            }
            for t in trajectories
            if t["split"] == split and t["turns"]
        ]
        if rows:
            Dataset.from_list(rows).save_to_disk(os.path.join(output_dir, split))


# ── LLM call with timeout ─────────────────────────────────────────────────────

def _query_with_timeout(prompt: Prompt) -> str | None:
    """Run query_llm in a daemon thread; retry up to LLM_MAX_RETRIES times on timeout.

    Python threads cannot be forcibly killed, so a timed-out thread keeps running
    in the background until the HTTP request resolves on its own.  Using daemon=True
    ensures these threads do not prevent process exit.
    """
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
    """Run the full generate→evaluate→repair loop for one problem.
    Called from a thread pool – must not write to shared state."""
    problem_id = str(sample["id"])
    problem_statement = format_problem_statement(sample, PROBLEM_STATEMENT_TEMPLATE)
    editorial = sample.get("editorial") or ""
    editorial_section = f"\n## Editorial\n{editorial}" if editorial else ""

    trajectory = {
        "problem_id": problem_id,
        "split": "train" if problem_id in train_ids else "val",
        "rating": sample.get("rating"),
        "rating_bucket": _rating_bucket(sample.get("rating")),
        "turns": [],
        "final_passed": False,
    }

    failed_attempts: list[dict] = []

    attempt = 0
    while attempt <= MAX_REPAIR_ATTEMPTS:
        logging.info("Problem %s – attempt %d", problem_id, attempt)

        if not failed_attempts:
            user_prompt = USER_PROMPT_TEMPLATE.format(
                problem_statement=problem_statement,
                editorial_section=editorial_section,
            ).strip()
        else:
            last = failed_attempts[-1]
            last_attempt = ATTEMPT_BLOCK_TEMPLATE.format(
                n=len(failed_attempts),
                code=last["code"],
                feedback=last["feedback"],
            )
            user_prompt = REPAIR_PROMPT_TEMPLATE.format(
                problem_statement=problem_statement,
                editorial_section=editorial_section,
                attempts_history=last_attempt,
            ).strip()

        prompt = Prompt()
        prompt.system = SYSTEM_PROMPT
        prompt.user = user_prompt

        response = _query_with_timeout(prompt)
        if response is None:
            logging.warning("Problem %s: no response or timeout, skipping", problem_id)
            break

        code = extract_last_python_code_block(response)
        if not code:
            logging.warning("Problem %s: no code block in response", problem_id)
            passed, total, results = 0, 0, []
        else:
            passed, total, results = run_tests(code, sample)

        trajectory["turns"].append({
            "user": user_prompt,
            "assistant": response,
            "passed": passed,
            "total": total,
        })

        if total > 0 and passed == total:
            trajectory["final_passed"] = True
            logging.info("Problem %s: PASSED (%d/%d)", problem_id, passed, total)
            break

        if attempt == MAX_REPAIR_ATTEMPTS:
            logging.info("Problem %s: FAILED after %d attempts (%d/%d)", problem_id, attempt, passed, total)
            break

        failing_result = next((r for r in results if not r["ok"]), None)
        if failing_result is None:
            break

        test_case = sample["official_tests"][failing_result["i"]]
        feedback = _format_failed_test_feedback(failing_result, test_case)
        failed_attempts.append({"code": code or "", "feedback": feedback})

        attempt += 1

    return trajectory


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    # Load verifiable train split
    logging.info("Loading open-r1/codeforces verifiable train split…")
    ds_raw = load_dataset("open-r1/codeforces", "verifiable", split="train")
    logging.info("Loaded %d raw samples", len(ds_raw))

    # Filter – same criteria as codeforces_preprocessing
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

    # Build rating-bucket column for stratified split
    buckets = [_rating_bucket(r) for r in ds["rating"]]
    ids = [str(x) for x in ds["id"]]

    df_problems = pd.DataFrame({"id": ids, "bucket": buckets})

    df_train_p, df_val_p = stratified_split(df_problems, "bucket", VAL_SPLIT, SEED)
    train_ids = set(df_train_p["id"])

    logging.info("Train problems: %d  Val problems: %d", len(train_ids), len(df_val_p))

    # Resume support – collect already-finished problem IDs from the JSONL
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    done_ids: set[str] = set()
    trajectories: list[dict] = []

    if os.path.exists(OUTPUT_JSONL):
        with open(OUTPUT_JSONL) as f:
            for line in f:
                entry = json.loads(line)
                trajectories.append(entry)
                done_ids.add(entry["problem_id"])
        logging.info("Resumed: %d problems already done", len(done_ids))

    pending = [sample for sample in ds if str(sample["id"]) not in done_ids]
    logging.info("Problems to process: %d", len(pending))

    # Each future processes one problem; the main thread serialises all JSONL writes.
    write_lock = threading.Lock()

    with open(OUTPUT_JSONL, "a") as jsonl_file:
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = {
                executor.submit(_process_problem, sample, train_ids): sample
                for sample in pending
            }
            for future in tqdm(as_completed(futures), total=len(futures), desc="Generating self-repair data"):
                try:
                    trajectory = future.result()
                except Exception as exc:
                    sample = futures[future]
                    logging.error("Problem %s raised an exception: %s", sample["id"], exc)
                    continue

                with write_lock:
                    jsonl_file.write(json.dumps(trajectory) + "\n")
                    jsonl_file.flush()
                trajectories.append(trajectory)

    logging.info("Saving final HF datasets…")
    save_hf_splits(trajectories, OUTPUT_DIR)

    # Summary
    total = len(trajectories)
    passed_total = sum(1 for t in trajectories if t["final_passed"])
    logging.info(
        "Done. %d problems processed, %d fully solved (%.1f%%)",
        total, passed_total, 100 * passed_total / total if total else 0,
    )


if __name__ == "__main__":
    main()
