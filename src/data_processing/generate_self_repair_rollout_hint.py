"""
Generate self-repair training data using:
  1. Pre-computed rollout completions (codeforces_rollouts_qwen3_8b_temp0.6_rollouts.jsonl)
     as the first attempt, run against official tests.
  2. A random accepted CF submission — Python ones verified via Piston — as the hint
     for subsequent repair turns when the rollout fails.

Operates on unsolved problems from data/codeforces/self_repair_merged/trajectories.jsonl.

Output: data/codeforces/self_repair_rollout_hint/trajectories.jsonl
"""

import json
import logging
import os
import random
import re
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

load_dotenv()

# ── Constants ─────────────────────────────────────────────────────────────────

MODEL_NAME      = "anthropic/claude-sonnet-4-6"
BASE_URL        = os.getenv("THESIS_BASE_URL", "http://localhost:8000/v1")
MAX_TOKENS      = 50000
TEMPERATURE     = None
LLM_MAX_RETRIES = 5
INITIAL_BACKOFF = 1

MAX_REPAIR_ATTEMPTS      = 5
MAX_HINT_VERIFY_ATTEMPTS = 3
SEED                     = 42

LLM_TIMEOUT          = 120
MAX_WORKERS          = 3
RESTART_PISTON_EVERY = 1000
RESTART_WAIT         = 10
HTTP_RETRIES         = 3

INPUT_JSONL  = os.path.join(os.getcwd(), "data", "codeforces", "self_repair_merged", "trajectories.jsonl")
ROLLOUT_JSONL = os.path.join(os.getcwd(), "codeforces_rollouts_qwen3_8b_temp0.6_rollouts.jsonl")
OUTPUT_DIR   = os.path.join(os.getcwd(), "data", "codeforces", "self_repair_rollout_hint")
OUTPUT_JSONL = os.path.join(OUTPUT_DIR, "trajectories.jsonl")

MAX_TEST_DISPLAY_CHARS = 500
# How many successful solutions to collect for few-shot examples
N_FEWSHOT_EXAMPLES = 3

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

# ── Rollout parsing ───────────────────────────────────────────────────────────

_SYSTEM_RE = re.compile(r"^SystemMessage:\s*(.*?)(?=\nHumanMessage:)", re.DOTALL)
_HUMAN_RE  = re.compile(r"\nHumanMessage:\s*(.*?)(?=\nAIMessage:|$)",  re.DOTALL)


def _parse_rollout_prompt(full_prompt: str) -> str:
    m = _HUMAN_RE.search(full_prompt)
    return m.group(1).strip() if m else full_prompt.strip()


# ── Test execution ────────────────────────────────────────────────────────────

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


# ── Few-shot collection ───────────────────────────────────────────────────────

def _collect_fewshot_examples(input_jsonl: str, n: int = N_FEWSHOT_EXAMPLES) -> list[str]:
    """Return up to n clean Python solutions from successful trajectories."""
    examples = []
    code_re  = re.compile(r"```python\n(.*?)```", re.DOTALL)
    with open(input_jsonl) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not entry.get("final_passed"):
                continue
            for turn in reversed(entry.get("turns", [])):
                if turn.get("passed", 0) == turn.get("total", -1) and turn["total"] > 0:
                    matches = code_re.findall(turn.get("assistant", ""))
                    if matches:
                        code = matches[-1].strip()
                        # Pick solutions of moderate length for readable examples
                        lines = code.splitlines()
                        if 15 <= len(lines) <= 50:
                            examples.append(code)
                    break
            if len(examples) >= n:
                break
    return examples


# ── Hint formatting ───────────────────────────────────────────────────────────

REFORMAT_SYSTEM = """\
You are an expert competitive programmer. Rewrite the given Python solution \
so that it strictly follows these rules:
- Read all input using the built-in input() function only (no sys.stdin, no file I/O).
- Write all output using the built-in print() function only.
- No comments of any kind.
- No debug prints or extra output.
- Keep the algorithm identical — do not change the logic.

Your response must contain exactly one code block with the reformatted solution:
```python
<your code here>
```\
"""

# Synthetic messy "before" versions paired with the real clean "after" solutions.
# These illustrate the most common CF submission patterns that need cleaning.
_FEWSHOT_BEFORE = [
    # Before 1: sys.stdin.readline + sys.stdout + inline comments
    """\
import sys
input = sys.stdin.readline

# Solve using difference arrays
def solve():
    n = int(input())
    p = list(map(int, input().split()))
    d = [0] * (n + 2)
    df = [0] * (n + 2)
    def add_arith(l, r, base, coef):
        if l > r:
            return
        d[l] += base
        d[r + 1] -= base + coef * (r - l + 1)  # end of range
        df[l] += coef
        df[r + 1] -= coef
    for j in range(1, n + 1):
        v = p[j - 1]
        l1, r1 = 0, n - j
        z1 = v - j
        if l1 <= r1:
            if z1 < l1:
                add_arith(l1, r1, j - v + l1, 1)
            elif z1 >= r1:
                add_arith(l1, r1, v - j - l1, -1)
            else:
                add_arith(l1, z1, v - j - l1, -1)
                add_arith(z1 + 1, r1, 1, 1)
        if j >= 2:
            l2, r2 = n - j + 1, n - 1
            z2 = v + n - j
            if l2 <= r2:
                if z2 < l2:
                    add_arith(l2, r2, l2 - z2, 1)
                elif z2 >= r2:
                    add_arith(l2, r2, z2 - l2, -1)
                else:
                    add_arith(l2, z2, z2 - l2, -1)
                    add_arith(z2 + 1, r2, 1, 1)
    cur_df = 0
    cur_d = 0
    best = float('inf')
    best_k = 0
    for i in range(n):
        cur_d += d[i] + cur_df
        cur_df += df[i]
        if cur_d < best:
            best = cur_d
            best_k = i
    sys.stdout.write(str(best) + " " + str(best_k) + "\\n")
solve()\
""",
    # Before 2: bulk read + debug stderr
    """\
import sys

def main():
    import bisect
    # Read all input at once for speed
    data = sys.stdin.read().split()
    ptr = 0
    n = int(data[ptr]); ptr += 1
    xs = list(map(int, data[ptr:ptr+n])); ptr += n
    sorted_xs = sorted(xs)
    prefix = [0] * (n + 1)
    for i, v in enumerate(sorted_xs):
        prefix[i+1] = prefix[i] + v
    m = int(data[ptr]); ptr += 1
    results = []
    for _ in range(m):
        t = int(data[ptr]); ptr += 1
        if t == 1:
            p, d = int(data[ptr]), int(data[ptr+1]); ptr += 2
            old = xs[p-1]
            idx = bisect.bisect_left(sorted_xs, old)
            sorted_xs.pop(idx)
            xs[p-1] = old + d
            new_idx = bisect.bisect_left(sorted_xs, xs[p-1])
            sorted_xs.insert(new_idx, xs[p-1])
            # Rebuild prefix sums
            prefix = [0] * (len(sorted_xs) + 1)
            for i, v in enumerate(sorted_xs):
                prefix[i+1] = prefix[i] + v
        else:
            l, r = int(data[ptr]), int(data[ptr+1]); ptr += 2
            left = bisect.bisect_left(sorted_xs, l)
            right = bisect.bisect_right(sorted_xs, r)
            k = right - left
            if k < 2:
                results.append(0)
                continue
            ans = 0
            for i in range(left, right):
                ans += sorted_xs[i] * (i - left) - (prefix[i] - prefix[left])
            results.append(ans)
    print('\\n'.join(map(str, results)))

main()\
""",
    # Before 3: sys.stdin + debug print + comments
    """\
import sys
from collections import defaultdict

# Matrix exponentiation / polynomial convolution approach
def solve():
    MOD = 10**9 + 7
    line1 = sys.stdin.readline().split()
    N, L, M = int(line1[0]), int(line1[1]), int(line1[2])
    entry = list(map(int, sys.stdin.readline().split()))
    mid   = list(map(int, sys.stdin.readline().split()))
    last  = list(map(int, sys.stdin.readline().split()))

    def conv(a, b):
        c = [0] * M
        for i in range(M):
            if a[i] == 0: continue
            for j in range(M):
                if b[j] == 0: continue
                c[(i+j) % M] = (c[(i+j) % M] + a[i] * b[j]) % MOD
        return c

    def poly_pow(p, exp):
        result = [0] * M
        result[0] = 1  # identity
        while exp > 0:
            if exp % 2 == 1:
                result = conv(result, p)
            p = conv(p, p)
            exp //= 2
        return result

    A = [0] * M
    for x in entry:
        A[x % M] = (A[x % M] + 1) % MOD
    B = [0] * M
    for x in mid:
        B[x % M] = (B[x % M] + 1) % MOD
    C = [0] * M
    for i in range(N):
        r = (mid[i] + last[i]) % M
        C[r] = (C[r] + 1) % MOD

    # Fast exponentiation for L-2 middle layers
    Bpow = poly_pow(B, L - 2)
    res = conv(A, Bpow)
    res = conv(res, C)
    print(res[0] % MOD)

solve()\
""",
]

# These will be replaced at runtime with real solutions from the trajectories.
# Defined as module-level so _build_reformat_user() can populate them.
_FEWSHOT_AFTER: list[str] = []

REFORMAT_USER_TEMPLATE = """\
Rewrite the given Python solution following the rules above.

{examples}
Now rewrite this solution:
```python
{{code}}
```\
"""

_EXAMPLE_BLOCK_TEMPLATE = """\
Example {n}:
Input solution:
```python
{before}
```
Reformatted solution:
```python
{after}
```
"""


def _build_reformat_user(fewshot_after: list[str]) -> str:
    """Build the REFORMAT_USER template using real after-solutions from trajectories."""
    n = min(len(_FEWSHOT_BEFORE), len(fewshot_after))
    blocks = "".join(
        _EXAMPLE_BLOCK_TEMPLATE.format(n=i + 1, before=_FEWSHOT_BEFORE[i], after=fewshot_after[i])
        for i in range(n)
    )
    return REFORMAT_USER_TEMPLATE.format(examples=blocks)


# Will be set in main() after collecting examples
_REFORMAT_USER: str = ""


# ── LLM helpers ───────────────────────────────────────────────────────────────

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


def _reformat_python_hint(code: str) -> str:
    """Ask the LLM to reformat a Python solution to match the project style.
    Returns the original code unchanged if the LLM fails or produces no code block."""
    prompt        = Prompt()
    prompt.system = REFORMAT_SYSTEM
    prompt.user   = _REFORMAT_USER.format(code=code)
    response = _query_with_timeout(prompt)
    if response is None:
        return code
    reformatted = extract_last_python_code_block(response)
    return reformatted if reformatted else code


# ── Hint verification ─────────────────────────────────────────────────────────

def _find_verified_hint(
    problem_id: str,
    sample: dict,
    candidates: list[dict],
    rng: random.Random,
) -> tuple[str, str, bool] | None:
    """
    Return (code, language, piston_verified) for a passing accepted submission,
    or None if no candidates available.

    Python submissions are verified via Piston then reformatted.
    Non-Python submissions are trusted based on CF verdict=OK.
    """
    shuffled = candidates.copy()
    rng.shuffle(shuffled)

    python_ones = [c for c in shuffled if "python" in c["language"].lower()]
    other_ones  = [c for c in shuffled if "python" not in c["language"].lower()]

    for c in python_ones[:MAX_HINT_VERIFY_ATTEMPTS]:
        passed, total, _ = run_tests(c["source"], sample)
        if total > 0 and passed == total:
            logging.info("Problem %s: found verified Python hint (%s), reformatting…", problem_id, c["language"])
            return _reformat_python_hint(c["source"]), c["language"], True
        logging.debug("Problem %s: Python hint failed (%d/%d), trying next", problem_id, passed, total)

    if other_ones:
        c = other_ones[0]
        logging.info("Problem %s: using unverified non-Python hint (%s)", problem_id, c["language"])
        return c["source"], c["language"], False

    if python_ones:
        c = python_ones[0]
        logging.warning("Problem %s: no Python hint passed Piston, using unverified", problem_id)
        return _reformat_python_hint(c["source"]), c["language"], False

    return None


# ── Feedback formatting ───────────────────────────────────────────────────────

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


# ── Per-problem worker ─────────────────────────────────────────────────────────

def _process_problem(
    sample: dict,
    rollout_user_prompt: str,
    rollout_code: str,
    hint_candidates: list[dict],
    rng: random.Random,
) -> dict:
    problem_id        = str(sample["id"])
    problem_statement = format_problem_statement(sample, PROBLEM_STATEMENT_TEMPLATE)

    trajectory = {
        "problem_id":    problem_id,
        "rating":        sample.get("rating"),
        "rating_bucket": sample.get("rating_bucket", ""),
        "turns":         [],
        "final_passed":  False,
        "hint_language": None,
        "hint_verified": False,
    }

    # ── Turn 0: rollout attempt ───────────────────────────────────────────────
    logging.info("Problem %s – reformatting and running rollout attempt", problem_id)

    if rollout_code:
        rollout_code          = _reformat_python_hint(rollout_code)
        passed, total, results = run_tests(rollout_code, sample)
    else:
        passed, total, results = 0, 0, []

    rollout_response = f"```python\n{rollout_code}\n```" if rollout_code else ""
    trajectory["turns"].append({
        "user":      rollout_user_prompt,
        "assistant": rollout_response,
        "passed":    passed,
        "total":     total,
    })

    if total > 0 and passed == total:
        trajectory["final_passed"] = True
        logging.info("Problem %s: rollout PASSED (%d/%d)", problem_id, passed, total)
        return trajectory

    logging.info("Problem %s: rollout failed (%d/%d), looking for hint", problem_id, passed, total)

    # ── Find hint ─────────────────────────────────────────────────────────────
    hint_result = _find_verified_hint(problem_id, sample, hint_candidates, rng)
    if hint_result is None:
        logging.warning("Problem %s: no hint available, skipping repair", problem_id)
        return trajectory

    hint_code, hint_language, hint_verified = hint_result
    trajectory["hint_language"] = hint_language
    trajectory["hint_verified"] = hint_verified
    hint_section = HINT_SECTION_TEMPLATE.format(language=hint_language, code=hint_code)

    # ── Repair loop ───────────────────────────────────────────────────────────
    failed_attempts: list[dict] = []
    if rollout_code:
        failing_result = next((r for r in results if not r["ok"]), None)
        if failing_result is not None:
            test_case = sample["official_tests"][failing_result["i"]]
            feedback  = _format_failed_test_feedback(failing_result, test_case)
            failed_attempts.append({"code": rollout_code, "feedback": feedback})

    for attempt in range(1, MAX_REPAIR_ATTEMPTS + 1):
        logging.info("Problem %s – repair attempt %d", problem_id, attempt)

        last          = failed_attempts[-1] if failed_attempts else {"code": "", "feedback": ""}
        attempt_block = ATTEMPT_BLOCK_TEMPLATE.format(
            n=len(failed_attempts),
            code=last["code"],
            feedback=last["feedback"],
        )
        user_prompt = REPAIR_PROMPT_TEMPLATE.format(
            problem_statement=problem_statement,
            hint_section=hint_section,
            attempts_history=attempt_block,
        ).strip()

        prompt        = Prompt()
        prompt.system = SYSTEM_PROMPT
        prompt.user   = user_prompt

        response = _query_with_timeout(prompt)
        if response is None:
            logging.warning("Problem %s: no response or timeout on attempt %d", problem_id, attempt)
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
            logging.info("Problem %s: PASSED on repair attempt %d (%d/%d)", problem_id, attempt, passed, total)
            break

        if attempt == MAX_REPAIR_ATTEMPTS:
            logging.info("Problem %s: FAILED after %d repair attempts (%d/%d)", problem_id, attempt, passed, total)
            break

        failing_result = next((r for r in results if not r["ok"]), None)
        if failing_result is None:
            break

        test_case = sample["official_tests"][failing_result["i"]]
        feedback  = _format_failed_test_feedback(failing_result, test_case)
        failed_attempts.append({"code": code or "", "feedback": feedback})

    return trajectory


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    global _REFORMAT_USER

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    rng = random.Random(SEED)

    # 1. Collect few-shot examples from successful trajectories
    logging.info("Collecting few-shot examples from %s…", INPUT_JSONL)
    fewshot_after = _collect_fewshot_examples(INPUT_JSONL, N_FEWSHOT_EXAMPLES)
    if len(fewshot_after) < N_FEWSHOT_EXAMPLES:
        logging.warning(
            "Only found %d/%d few-shot examples; some example slots will be omitted",
            len(fewshot_after), N_FEWSHOT_EXAMPLES,
        )
    _REFORMAT_USER = _build_reformat_user(fewshot_after)
    logging.info("Built reformat prompt with %d few-shot example(s)", len(fewshot_after))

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

    # 3. Load unsolved problem IDs from merged trajectories
    logging.info("Loading unsolved problems from %s…", INPUT_JSONL)
    unsolved_ids: set[str] = set()
    with open(INPUT_JSONL) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not entry.get("final_passed"):
                unsolved_ids.add(entry["problem_id"])

    pending_ids = unsolved_ids - done_ids
    logging.info("Unsolved: %d  |  Already done: %d  |  To process: %d",
                 len(unsolved_ids), len(done_ids), len(pending_ids))

    # 4. Load verifiable split and build description→problem map
    logging.info("Loading open-r1/codeforces verifiable train split…")
    ds_verifiable = load_dataset("open-r1/codeforces", "verifiable", split="train")
    problems_by_id: dict[str, dict] = {str(s["id"]): s for s in ds_verifiable}
    desc_to_id: dict[str, str] = {}
    for s in ds_verifiable:
        if s["description"]:
            desc_to_id[s["description"][:100].strip()] = str(s["id"])

    # 5. Load rollouts and map to problem IDs (best rollout per problem)
    logging.info("Loading rollouts from %s…", ROLLOUT_JSONL)
    rollouts_by_idx: dict[int, list[dict]] = {}
    with open(ROLLOUT_JSONL) as f:
        for line in f:
            e = json.loads(line)
            idx = int(e["dataset_index"])
            rollouts_by_idx.setdefault(idx, []).append(e)

    rollout_by_pid: dict[str, tuple[str, str]] = {}  # pid → (user_prompt, code)
    unmatched = 0
    for idx, rollout_list in rollouts_by_idx.items():
        best   = max(rollout_list, key=lambda e: float(e.get("solved_percentage", 0)))
        prompt = best["full_prompt"]
        start  = prompt.find("# Problem:")
        if start == -1:
            unmatched += 1
            continue
        snippet = prompt[start + 11:start + 111].strip()
        pid     = desc_to_id.get(snippet)
        if pid is None:
            unmatched += 1
            continue
        rollout_by_pid[pid] = (_parse_rollout_prompt(prompt), best.get("model_completion", ""))

    logging.info("Rollouts mapped: %d  (unmatched: %d)", len(rollout_by_pid), unmatched)

    # Build pending list (only problems that are unsolved, not yet done, and have a rollout)
    pending: list[tuple[dict, str, str]] = []
    no_rollout = 0
    for pid in pending_ids:
        sample = problems_by_id.get(pid)
        if sample is None:
            logging.warning("Problem %s not found in verifiable split, skipping", pid)
            continue
        if pid not in rollout_by_pid:
            no_rollout += 1
            continue
        user_prompt, code = rollout_by_pid[pid]
        pending.append((sample, user_prompt, code))

    logging.info("Problems with rollout: %d  (no rollout: %d)", len(pending), no_rollout)

    # 6. Load submissions index
    logging.info("Loading open-r1/codeforces-submissions…")
    hints_by_pid: dict[str, list[dict]] = {}
    for sub in load_dataset("open-r1/codeforces-submissions", split="train"):
        pid = sub.get("problem_id")
        if pid and sub.get("verdict") == "OK" and sub.get("source"):
            hints_by_pid.setdefault(str(pid), []).append({
                "source":   sub["source"],
                "language": sub.get("programmingLanguage", "unknown"),
            })

    logging.info("Hints available for %d problems", len(hints_by_pid))

    # 7. Run generation
    write_lock = threading.Lock()

    with open(OUTPUT_JSONL, "a") as jsonl_file:
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = {
                executor.submit(
                    _process_problem,
                    sample,
                    user_prompt,
                    code,
                    hints_by_pid.get(str(sample["id"]), []),
                    rng,
                ): str(sample["id"])
                for sample, user_prompt, code in pending
            }
            for future in tqdm(as_completed(futures), total=len(futures), desc="Generating"):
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

    # 8. Summary
    total        = len(trajectories)
    passed_total = sum(1 for t in trajectories if t["final_passed"])
    rollout_only = sum(1 for t in trajectories if t["final_passed"] and len(t["turns"]) == 1)
    logging.info(
        "Done. %d problems, %d solved (%.1f%%)  [%d solved by rollout alone]",
        total, passed_total,
        100 * passed_total / total if total else 0,
        rollout_only,
    )


if __name__ == "__main__":
    main()
