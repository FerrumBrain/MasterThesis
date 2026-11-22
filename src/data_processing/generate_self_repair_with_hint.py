"""
Re-run self-repair generation on problems that were NOT solved in
data/codeforces/self_repair/trajectories.jsonl, but add a passing
submission from open-r1/codeforces-submissions as a hint in the
first user prompt.

Results are appended to data/codeforces/self_repair_hint/trajectories.jsonl
(separate output so the original data is not polluted).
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

# ── Constants ─────────────────────────────────────────────────────────────────

MODEL_NAME      = "anthropic/claude-sonnet-4-6"
BASE_URL        = os.getenv("THESIS_BASE_URL", "http://localhost:8000/v1")
MAX_TOKENS      = 50000
TEMPERATURE     = None
LLM_MAX_RETRIES = 5
INITIAL_BACKOFF = 1

MAX_REPAIR_ATTEMPTS = 5

LLM_TIMEOUT          = 120
MAX_WORKERS          = 3
RESTART_PISTON_EVERY = 1000
RESTART_WAIT         = 10
HTTP_RETRIES         = 3

INPUT_JSONL = os.path.join(os.getcwd(), "data", "codeforces", "self_repair", "trajectories.jsonl")
OUTPUT_DIR  = os.path.join(os.getcwd(), "data", "codeforces", "self_repair_hint")
OUTPUT_JSONL = os.path.join(OUTPUT_DIR, "trajectories.jsonl")

MAX_TEST_DISPLAY_CHARS = 500

# ── Prompt templates (identical to generate_self_repair_data.py) ──────────────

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
{hint_section}
Now solve the problem and return the code. \
Remember: use input() for reading input and print() for output.\
"""

REPAIR_PROMPT_TEMPLATE = """\
{problem_statement}
{hint_section}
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

HINT_SECTION_TEMPLATE = """\
## Reference Solution (in {language})
The following solution written in {language} is known to pass all tests. \
Use it only to understand the algorithm — translate the logic to Python 3:
```
{code}
```
"""


# ── Helpers ───────────────────────────────────────────────────────────────────

def _format_failed_test_feedback(test_result: dict, test_case: dict) -> str:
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
        actual         = run.get("stdout", "").strip()
        stderr         = run.get("stderr", "").strip()
        compile_info   = r.get("compile", {})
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


def _query_with_timeout(prompt: Prompt) -> str | None:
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


# ── Per-problem worker ─────────────────────────────────────────────────────────

def _process_problem(sample: dict, hint_code: str, hint_language: str, original_split: str) -> dict:
    problem_id        = str(sample["id"])
    problem_statement = format_problem_statement(sample, PROBLEM_STATEMENT_TEMPLATE)
    hint_section      = HINT_SECTION_TEMPLATE.format(
        language=hint_language,
        code=hint_code,
    )

    trajectory = {
        "problem_id":    problem_id,
        "split":         original_split,
        "rating":        sample.get("rating"),
        "rating_bucket": sample.get("rating_bucket", ""),
        "turns":         [],
        "final_passed":  False,
        "hint_language": hint_language,
    }

    failed_attempts: list[dict] = []

    attempt = 0
    while attempt <= MAX_REPAIR_ATTEMPTS:
        logging.info("Problem %s – attempt %d (hint run)", problem_id, attempt)

        if not failed_attempts:
            user_prompt = USER_PROMPT_TEMPLATE.format(
                problem_statement=problem_statement,
                hint_section=hint_section,
            ).strip()
        else:
            last        = failed_attempts[-1]
            last_attempt = ATTEMPT_BLOCK_TEMPLATE.format(
                n=len(failed_attempts),
                code=last["code"],
                feedback=last["feedback"],
            )
            user_prompt = REPAIR_PROMPT_TEMPLATE.format(
                problem_statement=problem_statement,
                hint_section=hint_section,
                attempts_history=last_attempt,
            ).strip()

        prompt        = Prompt()
        prompt.system = SYSTEM_PROMPT
        prompt.user   = user_prompt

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
            "user":      user_prompt,
            "assistant": response,
            "passed":    passed,
            "total":     total,
        })

        if total > 0 and passed == total:
            trajectory["final_passed"] = True
            logging.info("Problem %s: PASSED (%d/%d)", problem_id, passed, total)
            break

        if attempt == MAX_REPAIR_ATTEMPTS:
            logging.info(
                "Problem %s: FAILED after %d attempts (%d/%d)",
                problem_id, attempt, passed, total,
            )
            break

        failing_result = next((r for r in results if not r["ok"]), None)
        if failing_result is None:
            break

        test_case = sample["official_tests"][failing_result["i"]]
        feedback  = _format_failed_test_feedback(failing_result, test_case)
        failed_attempts.append({"code": code or "", "feedback": feedback})
        attempt += 1

    return trajectory


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    # 1. Load original trajectories and collect unsolved problem ids + their split
    logging.info("Loading original trajectories from %s", INPUT_JSONL)
    unsolved: dict[str, str] = {}   # problem_id -> split
    with open(INPUT_JSONL) as f:
        for line in f:
            entry = json.loads(line)
            if not entry["final_passed"]:
                unsolved[entry["problem_id"]] = entry.get("split", "train")

    logging.info("Unsolved problems: %d", len(unsolved))

    # 2. Resume support
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    done_ids: set[str] = set()
    trajectories: list[dict] = []

    if os.path.exists(OUTPUT_JSONL):
        with open(OUTPUT_JSONL) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                    trajectories.append(entry)
                    done_ids.add(entry["problem_id"])
                except json.JSONDecodeError:
                    logging.warning("Skipping malformed line in %s (truncated write?)", OUTPUT_JSONL)
        logging.info("Resumed: %d problems already done", len(done_ids))

    pending_ids = [pid for pid in unsolved if pid not in done_ids]
    logging.info("Problems to process: %d", len(pending_ids))

    # 3. Load verifiable train split and index by problem_id
    logging.info("Loading open-r1/codeforces verifiable train split…")
    ds_verifiable = load_dataset("open-r1/codeforces", "verifiable", split="train")
    problems_by_id = {str(s["id"]): s for s in ds_verifiable}

    # 4. Load submissions and build index: problem_id -> one passing submission
    logging.info("Loading open-r1/codeforces-submissions…")
    ds_submissions = load_dataset("open-r1/codeforces-submissions", split="train")

    hint_by_pid: dict[str, dict] = {}
    for sub in ds_submissions:
        pid = sub.get("problem_id")
        if pid and sub.get("verdict") == "OK" and sub.get("source"):
            # Keep only the first passing submission per problem
            if pid not in hint_by_pid:
                hint_by_pid[pid] = {
                    "source":   sub["source"],
                    "language": sub.get("programmingLanguage", "unknown"),
                }

    logging.info("Hints available for %d problems", len(hint_by_pid))

    # Filter to problems that actually have a hint
    pending = []
    for pid in pending_ids:
        sample = problems_by_id.get(pid)
        hint   = hint_by_pid.get(pid)
        if sample is None:
            logging.warning("Problem %s not found in verifiable split, skipping", pid)
            continue
        if hint is None:
            logging.warning("Problem %s has no passing submission, skipping", pid)
            continue
        pending.append((pid, sample, hint))

    logging.info("Problems with hint ready: %d", len(pending))

    # 5. Run generation
    write_lock = threading.Lock()

    with open(OUTPUT_JSONL, "a") as jsonl_file:
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = {
                executor.submit(
                    _process_problem,
                    sample,
                    hint["source"],
                    hint["language"],
                    unsolved[pid],
                ): pid
                for pid, sample, hint in pending
            }
            for future in tqdm(as_completed(futures), total=len(futures), desc="Generating with hints"):
                pid = futures[future]
                try:
                    trajectory = future.result()
                except Exception as exc:
                    logging.error("Problem %s raised an exception: %s", pid, exc)
                    continue

                with write_lock:
                    jsonl_file.write(json.dumps(trajectory) + "\n")
                    jsonl_file.flush()
                trajectories.append(trajectory)

    # 6. Summary
    total        = len(trajectories)
    passed_total = sum(1 for t in trajectories if t["final_passed"])
    logging.info(
        "Done. %d problems processed, %d newly solved (%.1f%%)",
        total, passed_total, 100 * passed_total / total if total else 0,
    )


if __name__ == "__main__":
    main()
