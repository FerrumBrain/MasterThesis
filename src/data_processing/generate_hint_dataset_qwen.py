"""
Generate self-repair-with-hint training data from scratch using Qwen2.5-Coder-7B.

For every problem in open-r1/codeforces verifiable train that has a passing
submission in open-r1/codeforces-submissions, the hint (passing submission) is
shown in the very first user prompt. The model then generates a solution, which
is tested; on failure it receives feedback and can retry up to MAX_REPAIR_ATTEMPTS
times (same self-repair loop as generate_self_repair_data.py).

Results are written to data/codeforces/self_repair_hint_qwen/trajectories.jsonl
(one JSON object per line). Supports resume: already-processed problem IDs are
skipped on restart.
"""

import json
import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

from datasets import load_dataset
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

# ── Config ────────────────────────────────────────────────────────────────────

MODEL_NAME      = f"{NAMESPACE}/{MODEL_PREFIX}qwen2-5-coder-7b-instruct"
BASE_URL        = os.getenv("THESIS_BASE_URL", "http://localhost:8000/v1")
MAX_TOKENS      = 8192
TEMPERATURE     = 0.6
LLM_MAX_RETRIES = 5
INITIAL_BACKOFF = 1

MAX_REPAIR_ATTEMPTS  = 5
MAX_TEST_DISPLAY_CHARS = 500

LLM_TIMEOUT          = 180   # seconds; Qwen may be slower than Claude
MAX_WORKERS          = 8
RESTART_PISTON_EVERY = 1000
RESTART_WAIT         = 10
HTTP_RETRIES         = 3

OUTPUT_DIR   = os.path.join(os.getcwd(), "data", "codeforces", "self_repair_hint_qwen")
OUTPUT_JSONL = os.path.join(OUTPUT_DIR, "trajectories.jsonl")

# ── Prompt templates ──────────────────────────────────────────────────────────

SYSTEM_PROMPT = """\
You are an expert competitive programmer. You will be given a problem statement, \
test case constraints and example test inputs and outputs. Please provide a complete \
implementation in Python 3 that respects memory and time limits.

Your solution must read all input exclusively using the built-in input() function and write all \
output exclusively using the built-in print() function. Do not use sys.stdin, sys.stdout, file I/O, \
or any other I/O method.
Do not include any debug prints or additional output.
Do not include any comments in the code.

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

HINT_SECTION_TEMPLATE = """\

## Reference Solution (in {language})
The following solution written in {language} is known to pass all tests. \
Use it only to understand the algorithm — translate the logic to Python 3:
```
{code}
```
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
## Attempt {n}
Your solution:
```python
{code}
```
{feedback}
Please provide a corrected solution. \
Remember: use input() for reading input and print() for output.\
"""


# ── Helpers ───────────────────────────────────────────────────────────────────

def _format_feedback(test_result: dict, test_case: dict) -> str:
    inp  = test_case["input"]
    out  = test_case["output"]
    big  = len(inp) > MAX_TEST_DISPLAY_CHARS or len(out) > MAX_TEST_DISPLAY_CHARS

    lines = ["Your solution failed on a test case."]
    if big:
        lines.append("\nThe failing test case is too large to display.")
    else:
        lines.append(f"\nInput:\n{inp}\n\nExpected output:\n{out}")

    r = test_result.get("result")
    if r:
        run            = r.get("run", {})
        actual         = run.get("stdout", "").strip()
        stderr         = run.get("stderr", "").strip()
        compile_info   = r.get("compile", {})
        compile_stderr = (compile_info or {}).get("stderr", "").strip()
        if compile_info and compile_info.get("code", 0) != 0:
            lines.append(f"\nCompilation error:\n{compile_stderr}")
        elif actual and not big:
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

        logging.warning("LLM timeout after %ds (attempt %d/%d)", LLM_TIMEOUT, attempt, LLM_MAX_RETRIES)

    logging.warning("LLM timed out %d times – giving up", LLM_MAX_RETRIES)
    return None


# ── Per-problem worker ────────────────────────────────────────────────────────

def _process_problem(problem: dict, hint_code: str, hint_language: str) -> dict:
    problem_id        = str(problem["id"])
    problem_statement = format_problem_statement(problem, PROBLEM_STATEMENT_TEMPLATE)
    hint_section      = HINT_SECTION_TEMPLATE.format(language=hint_language, code=hint_code)

    trajectory = {
        "problem_id":    problem_id,
        "rating":        problem.get("rating"),
        "hint_language": hint_language,
        "turns":         [],
        "final_passed":  False,
    }

    last_code     = ""
    last_feedback = ""

    for attempt in range(MAX_REPAIR_ATTEMPTS + 1):
        logging.info("Problem %s – attempt %d", problem_id, attempt)

        if attempt == 0:
            user_prompt = USER_PROMPT_TEMPLATE.format(
                problem_statement=problem_statement,
                hint_section=hint_section,
            ).strip()
        else:
            user_prompt = REPAIR_PROMPT_TEMPLATE.format(
                problem_statement=problem_statement,
                hint_section=hint_section,
                n=attempt,
                code=last_code,
                feedback=last_feedback,
            ).strip()

        prompt        = Prompt()
        prompt.system = SYSTEM_PROMPT
        prompt.user   = user_prompt

        response = _query_with_timeout(prompt)
        if response is None:
            logging.warning("Problem %s attempt %d: no response", problem_id, attempt)
            break

        code = extract_last_python_code_block(response)
        if not code:
            logging.warning("Problem %s attempt %d: no code block", problem_id, attempt)
            passed, total, results = 0, 0, []
        else:
            passed, total, results = run_tests(code, problem)

        trajectory["turns"].append({
            "user":      user_prompt,
            "assistant": response,
            "passed":    passed,
            "total":     total,
        })

        if total > 0 and passed == total:
            trajectory["final_passed"] = True
            logging.info("Problem %s: PASSED on attempt %d", problem_id, attempt)
            break

        if attempt == MAX_REPAIR_ATTEMPTS:
            logging.info("Problem %s: FAILED after %d attempts (%d/%d)", problem_id, attempt, passed, total)
            break

        failing = next((r for r in results if not r["ok"]), None)
        if failing is None:
            break

        last_code     = code or ""
        last_feedback = _format_feedback(failing, problem["official_tests"][failing["i"]])

    return trajectory


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    logging.info("Loading open-r1/codeforces verifiable train…")
    ds_verifiable = load_dataset("open-r1/codeforces", "verifiable", split="train")

    def is_runnable(x):
        return (
            x["input_mode"] == "stdio"
            and x["official_tests"] is not None
            and len(x["official_tests"]) > 0
            and x["interaction_format"] is None
            and x["examples"] is not None
            and len(x["examples"]) > 0
        )

    ds = ds_verifiable.filter(is_runnable)
    logging.info("Runnable problems: %d", len(ds))

    logging.info("Loading open-r1/codeforces-submissions for hints…")
    ds_submissions = load_dataset("open-r1/codeforces-submissions", split="train")

    hint_by_pid: dict[str, dict] = {}
    for sub in ds_submissions:
        pid = sub.get("problem_id")
        if pid and sub.get("verdict") == "OK" and sub.get("source") and pid not in hint_by_pid:
            hint_by_pid[pid] = {
                "source":   sub["source"],
                "language": sub.get("programmingLanguage", "unknown"),
            }
    logging.info("Hints available for %d problems", len(hint_by_pid))

    # Resume support
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    done_ids: set[str] = set()

    if os.path.exists(OUTPUT_JSONL):
        with open(OUTPUT_JSONL) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    done_ids.add(json.loads(line)["problem_id"])
                except json.JSONDecodeError:
                    logging.warning("Skipping malformed line in %s", OUTPUT_JSONL)
        logging.info("Resumed: %d problems already done", len(done_ids))

    pending = [
        (problem, hint_by_pid[str(problem["id"])])
        for problem in ds
        if str(problem["id"]) not in done_ids and str(problem["id"]) in hint_by_pid
    ]
    logging.info("Problems to process: %d  (skipped %d without hint)",
                 len(pending),
                 sum(1 for p in ds if str(p["id"]) not in hint_by_pid) - len(done_ids))

    write_lock = threading.Lock()
    solved = 0
    total  = 0

    with open(OUTPUT_JSONL, "a") as jsonl_file:
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = {
                executor.submit(_process_problem, problem, hint["source"], hint["language"]): problem
                for problem, hint in pending
            }
            for future in tqdm(as_completed(futures), total=len(futures), desc="Generating hint dataset"):
                problem = futures[future]
                try:
                    trajectory = future.result()
                except Exception as exc:
                    logging.error("Problem %s raised: %s", problem["id"], exc)
                    continue

                with write_lock:
                    jsonl_file.write(json.dumps(trajectory) + "\n")
                    jsonl_file.flush()
                    total  += 1
                    solved += trajectory["final_passed"]

    logging.info(
        "Done. %d processed, %d solved (%.1f%%)",
        total, solved, 100 * solved / total if total else 0,
    )


if __name__ == "__main__":
    main()
