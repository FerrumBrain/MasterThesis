import json
import os
import logging
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from dotenv import load_dotenv
from datasets import load_dataset, load_from_disk
from src.utils import query_llm, query_llm_messages, Prompt, load_prompt, format_problem_statement, \
    extract_last_python_code_block, evaluate_solution, replace_non_ascii

MODEL_PREFIX = os.getenv("THESIS_MODEL_PREFIX", "")

load_dotenv()

# ── Default config (used when running directly without CLI args) ───────────────
# NOTE: argparse always overrides these values, so run_batch_eval.py subprocess
#       calls are unaffected by whatever is set here.
#
# Deploy llama31-raw:
#   inference-deployment create -- --config-path configs/code_modeling \
#     --config-name example-10min namespace=mtl \
#     model.served_model_name=<prefix>llama31-raw \
#     model.model_path="meta-llama/Llama-3.1-8B-Instruct" \
#     autoscaler.idle_seconds=6000
#
# GEPA eval — pass --prompt-path on CLI (PROMPT_PATH is always reset by argparse):
#   GEPA NL seed:
#     uv run python src/eval/run_codeforces_eval.py \
#       --model-name llama31-raw --model-dir raw/llama31-raw/gepa_nl_seed \
#       --reasoning-type NL \
#       --prompt-path outputs/gepa_codeforces_llama31-raw_nl_seed.yaml
#
#   GEPA NONE seed:
#     uv run python src/eval/run_codeforces_eval.py \
#       --model-name llama31-raw --model-dir raw/llama31-raw/gepa_none_seed \
#       --reasoning-type NL \
#       --prompt-path outputs/gepa_codeforces_llama31-raw_none_seed.yaml
#
#   Raw NL prompt:
#     uv run python src/eval/run_codeforces_eval.py \
#       --model-name llama31-raw --model-dir raw/llama31-raw/nl_prompt \
#       --reasoning-type NL
# ──────────────────────────────────────────────────────────────────────────────
MODEL_NAME = "llama31-raw"
MODEL_DIR  = "raw/llama31-raw/gepa_nl_prompt"
PROMPT_PATH = "outputs/gepa_codeforces_llama31-raw_nl_seed.yaml"   # uses _prompt_path() → prompts/codeforces/codeforces/prompt_NL_reasoning.yaml
REASONING_TYPE = "NL"
ADD_NO_THINK = False
TWO_STEP = False
THREE_STEP = False

EVAL_ON_TEST = True
VAL_DATASET_PATH = "data/codeforces/raw/self_repair_successful_val"

NAMESPACE = "mtl"
MODEL_NAME_FORMATTED = f"{NAMESPACE}/{MODEL_PREFIX}{MODEL_NAME}"
BASE_URL = os.getenv("THESIS_BASE_URL", "http://localhost:8000/v1")
MAX_TOKENS = 25000
MAX_RETRIES = 5
INITIAL_BACKOFF = 1
TEMPERATURE = 0.0

LLM_WORKERS = 3           # parallel LLM+eval jobs
LLM_TIMEOUT = 300         # seconds before an LLM call is abandoned
MAX_WORKERS = 2           # piston workers per problem (1 since problems run in parallel)
RESTART_PISTON_EVERY = 1000
RESTART_WAIT = 10
HTTP_RETRIES = 3

SEED = 42

# PROMPT_PATH: set in the config block above. None → use _prompt_path() as usual.


def _prompt_path(reasoning_type: str, two_step: bool, three_step: bool = False) -> str:
    if three_step:
        return f"prompts/codeforces/codeforces/prompt_{reasoning_type}_three_step.yaml"
    if two_step:
        return f"prompts/codeforces/codeforces/prompt_{reasoning_type}_two_step.yaml"
    return f"prompts/codeforces/codeforces/prompt_{reasoning_type}_reasoning.yaml"


def _output_dir(reasoning_type: str, add_no_think: bool, two_step: bool,
                eval_on_test: bool, model_dir: str, val_dataset_path: str,
                three_step: bool = False) -> str:
    think_suffix = "no_think" if add_no_think else "think"
    step_suffix = "_three_step" if three_step else ("_two_step" if two_step else "")
    tag = f"{reasoning_type.lower()}_{think_suffix}{step_suffix}"
    if eval_on_test:
        return os.path.join(os.getcwd(), "codeforces_results", tag, model_dir)
    val_name = [s for s in val_dataset_path.split("/") if s.strip()][-1]
    return os.path.join(os.getcwd(), "codeforces_results", val_name, tag, model_dir)


def _query_with_timeout(messages: list[dict], max_tokens: int = MAX_TOKENS) -> str | None:
    """Send a multi-turn messages list; retry up to MAX_RETRIES times on timeout."""
    for attempt in range(1, MAX_RETRIES + 1):
        result: list[str | None] = [None]

        def _target() -> None:
            result[0] = query_llm_messages(
                messages, MAX_RETRIES, INITIAL_BACKOFF,
                TEMPERATURE, max_tokens, MODEL_NAME_FORMATTED, BASE_URL,
            )

        t = threading.Thread(target=_target, daemon=True)
        t.start()
        t.join(timeout=LLM_TIMEOUT)

        if not t.is_alive():
            return result[0]

        logging.warning(
            "LLM query timed out after %ds (attempt %d/%d)",
            LLM_TIMEOUT, attempt, MAX_RETRIES,
        )

    logging.warning("LLM query timed out %d times – giving up", MAX_RETRIES)
    return None


def _process_problem(
    counter: int,
    sample: dict,
    system_prompt: str,
    prompt_config: dict,
    problem_statement_template: str,
) -> dict:
    problem_statement = format_problem_statement(sample, problem_statement_template)
    problem_id = str(counter)

    base_result = {
        "problem_id": problem_id,
        "system_prompt": system_prompt,
        "tests_passed": 0,
        "tests_total": 0,
        "tests_results": [],
    }

    if THREE_STEP:
        step1_user = replace_non_ascii(
            prompt_config["step1_user_prompt"].replace("{problem_statement}", problem_statement).strip()
        )
        if ADD_NO_THINK:
            step1_user += " /no_think"

        messages_step1 = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": step1_user},
        ]

        step_max_tokens = MAX_TOKENS // 3

        logging.info(f"Problem {problem_id}: querying step 1 (structural IR)...")
        step1_response = _query_with_timeout(messages_step1, step_max_tokens)

        if not step1_response:
            logging.warning(f"Problem {problem_id}: step 1 failed to get response")
            return {**base_result, "user_prompt": step1_user, "ir_output": None, "output": None}

        step2_user = prompt_config["step2_user_prompt"].strip()
        messages_step2 = messages_step1 + [
            {"role": "assistant", "content": step1_response},
            {"role": "user", "content": step2_user},
        ]

        logging.info(f"Problem {problem_id}: querying step 2 (full IR)...")
        step2_response = _query_with_timeout(messages_step2, step_max_tokens)

        if not step2_response:
            logging.warning(f"Problem {problem_id}: step 2 failed to get response")
            return {**base_result, "user_prompt": step1_user, "ir_output": step1_response, "output": None}

        step3_user = prompt_config["step3_user_prompt"].strip()
        messages_step3 = messages_step2 + [
            {"role": "assistant", "content": step2_response},
            {"role": "user", "content": step3_user},
        ]

        logging.info(f"Problem {problem_id}: querying step 3 (code generation)...")
        code_response = _query_with_timeout(messages_step3, step_max_tokens)

        if not code_response:
            logging.warning(f"Problem {problem_id}: step 3 failed to get response")
            return {**base_result, "user_prompt": step1_user, "ir_output": f"{step1_response}\n---\n{step2_response}", "output": None}

        response = code_response
        base_result["user_prompt"] = step1_user
        base_result["ir_output"] = f"{step1_response}\n---\n{step2_response}"

    elif TWO_STEP:
        step1_user = replace_non_ascii(
            prompt_config["step1_user_prompt"].replace("{problem_statement}", problem_statement).strip()
        )
        if ADD_NO_THINK:
            step1_user += " /no_think"

        messages_step1 = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": step1_user},
        ]

        step_max_tokens = MAX_TOKENS // 2

        logging.info(f"Problem {problem_id}: querying step 1 (IR generation)...")
        ir_response = _query_with_timeout(messages_step1, step_max_tokens)

        if not ir_response:
            logging.warning(f"Problem {problem_id}: step 1 failed to get response")
            return {**base_result, "user_prompt": step1_user, "ir_output": None, "output": None}

        step2_user = prompt_config["step2_user_prompt"].strip()

        messages_step2 = messages_step1 + [
            {"role": "assistant", "content": ir_response},
            {"role": "user", "content": step2_user},
        ]

        logging.info(f"Problem {problem_id}: querying step 2 (code generation)...")
        code_response = _query_with_timeout(messages_step2, step_max_tokens)

        if not code_response:
            logging.warning(f"Problem {problem_id}: step 2 failed to get response")
            return {**base_result, "user_prompt": step1_user, "ir_output": ir_response, "output": None}

        response = code_response
        base_result["user_prompt"] = step1_user
        base_result["ir_output"] = ir_response

    else:
        user_prompt = replace_non_ascii(
            prompt_config["user_prompt"].replace("{problem_statement}", problem_statement).strip()
        )
        if ADD_NO_THINK:
            user_prompt += " /no_think"

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        logging.info(f"Querying LLM for problem {problem_id}...")
        response = _query_with_timeout(messages)
        base_result["user_prompt"] = user_prompt

        if not response:
            logging.warning(f"Problem {problem_id}: failed to get response")
            return {**base_result, "output": None}

    code = extract_last_python_code_block(response)
    if not code:
        logging.warning(f"Problem {problem_id}: no python code block found")
        return {**base_result, "output": response}

    all_tests = sample.get("official_tests") or []
    if not all_tests:
        logging.warning(f"Problem {problem_id}: no tests available")
        return {**base_result, "output": response}

    results = evaluate_solution(
        code,
        all_tests,
        sample["memory_limit"],
        sample["time_limit"],
        sample["generated_checker"],
        sample["input_mode"],
        max_workers=MAX_WORKERS,
        restart_every_n=RESTART_PISTON_EVERY,
        restart_wait=RESTART_WAIT,
        http_retries=HTTP_RETRIES,
    )
    passed = sum(1 for r in results if r["ok"])
    total = len(results)

    logging.info(
        f"Problem {problem_id}: {'passed' if passed == total and passed > 0 else 'failed'} ({passed}/{total} tests)"
    )

    return {
        **base_result,
        "output": response,
        "tests_passed": passed,
        "tests_total": total,
        "tests_results": results,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run Codeforces evaluation")
    parser.add_argument("--reasoning-type", default=REASONING_TYPE,
                        choices=["NONE", "AST", "CAST", "RUNTIME", "RUNTIME_VARS", "RUNTIME_COMBINED",
                                 "RUNTIME_LOOPS", "RUNTIME_SATURATED", "RUNTIME_TRUNCATED", "NL", "FREE",
                                 "CFG", "CFG_LEVELS", "CFG_STRUCT", "CFG_STRUCT_FULL", "CFG_LEVELS_STRUCT_FULL",
                                 "GEPA"],
                        help="Reasoning type (default: %(default)s)")
    parser.add_argument("--no-think", action="store_true", default=ADD_NO_THINK,
                        help="Append /no_think to prompts (default: %(default)s)")
    parser.add_argument("--two-step", action="store_true", default=TWO_STEP,
                        help="Use two-step generation: first IR then code (default: %(default)s)")
    parser.add_argument("--three-step", action="store_true", default=THREE_STEP,
                        help="Use three-step generation: struct IR → full IR → code (default: %(default)s)")
    parser.add_argument("--model-name", default=MODEL_NAME,
                        help="Short model name used for LiteLLM routing (default: %(default)s)")
    parser.add_argument("--model-dir", default=MODEL_DIR,
                        help="Relative model dir used for output path (default: %(default)s)")
    parser.add_argument("--eval-on-test", action="store_true", default=EVAL_ON_TEST,
                        help="Evaluate on the fixed test split (default: %(default)s)")
    parser.add_argument("--eval-on-val", action="store_true", default=False,
                        help="Evaluate on the validation split instead of test")
    parser.add_argument("--dataset-path", default=None,
                        help="Path to a local Arrow dataset to evaluate on (overrides test/val defaults). "
                             "Useful for evaluating on the training set to diagnose overfitting.")
    parser.add_argument("--subset-size", type=int, default=None,
                        help="Randomly sample this many problems from the dataset "
                             "(use with --dataset-path or --eval-on-val for quick sanity checks)")
    parser.add_argument("--namespace", default=NAMESPACE,
                        help="LiteLLM namespace prefix (default: %(default)s)")
    parser.add_argument("--prompt-path", default=None,
                        help="Path to a YAML prompt file (overrides _prompt_path(); "
                             "supports GEPA output files with problem_statement_template / user_prompt_template keys). "
                             "Default: None (use standard prompt derived from --reasoning-type)")
    args = parser.parse_args()

    # Override module-level config from parsed args
    REASONING_TYPE = args.reasoning_type
    ADD_NO_THINK = args.no_think
    TWO_STEP = args.two_step
    THREE_STEP = args.three_step
    MODEL_NAME = args.model_name
    MODEL_DIR = args.model_dir
    EVAL_ON_TEST = args.eval_on_test and not args.eval_on_val and args.dataset_path is None
    NAMESPACE = args.namespace
    # Always override PROMPT_PATH from CLI so that subprocess calls from run_batch_eval.py
    # (which never pass --prompt-path) correctly reset it to None and use standard prompts.
    PROMPT_PATH = args.prompt_path

    # Recompute derived variables
    MODEL_NAME_FORMATTED = f"{NAMESPACE}/{MODEL_PREFIX}{MODEL_NAME}"
    # Use dataset path stem as the val_dataset_path for output_dir naming when --dataset-path is set
    _val_path_for_naming = args.dataset_path if args.dataset_path else VAL_DATASET_PATH
    OUTPUT_DIR = _output_dir(REASONING_TYPE, ADD_NO_THINK, TWO_STEP, EVAL_ON_TEST, MODEL_DIR,
                             _val_path_for_naming, THREE_STEP)

    logging.basicConfig(level=logging.INFO)
    logging.info(f"MODEL_NAME: {MODEL_NAME}")
    logging.info(f"MODEL_DIR: {MODEL_DIR}")
    logging.info(f"TWO_STEP: {TWO_STEP}")
    logging.info(f"THREE_STEP: {THREE_STEP}")

    if args.dataset_path:
        logging.info(f"Loading custom dataset: {args.dataset_path} ...")
        ds = load_from_disk(args.dataset_path)
    elif EVAL_ON_TEST:
        logging.info("Loading open-r1/codeforces verifiable test split...")
        ds = load_dataset("open-r1/codeforces", "verifiable", split="test")
    else:
        logging.info(f"Loading {VAL_DATASET_PATH} dataset...")
        ds = load_from_disk(VAL_DATASET_PATH)
    logging.info(f"Loaded {len(ds)} samples")

    if args.subset_size and args.subset_size < len(ds):
        import random
        rng = random.Random(SEED)
        indices = rng.sample(range(len(ds)), args.subset_size)
        ds = ds.select(indices)
        logging.info(f"Subsampled to {len(ds)} problems (seed={SEED})")

    if PROMPT_PATH:
        import yaml
        with open(PROMPT_PATH) as _f:
            _raw = yaml.safe_load(_f)
        # GEPA output files use different key names — normalise to the standard format.
        prompt_config = {
            "system_prompt": _raw["system_prompt"],
            "problem_statement": _raw.get("problem_statement_template", _raw.get("problem_statement", "")),
            "user_prompt": _raw.get("user_prompt_template", _raw.get("user_prompt", "{problem_statement}")),
        }
    else:
        prompt_config = load_prompt(_prompt_path(REASONING_TYPE, TWO_STEP, THREE_STEP))
    system_prompt = prompt_config["system_prompt"].strip()

    # Some prompts (e.g. NL) embed all problem fields directly in user_prompt and
    # have no separate problem_statement key.  In that case, treat user_prompt as
    # the statement template and replace user_prompt with a pass-through so that
    # _process_problem's format(problem_statement=...) call works unchanged.
    # Exception: GEPA-style prompts that have user_prompt="{problem_statement}" (a
    # pass-through placeholder) but no problem_statement_template — for these, fall
    # back to the standard NONE problem_statement template so that
    # format_problem_statement receives a proper Codeforces-field template.
    if "problem_statement" not in prompt_config or not prompt_config["problem_statement"]:
        prompt_config = dict(prompt_config)   # shallow copy — don't mutate original
        user_prompt_val = prompt_config["user_prompt"]
        if "{problem_statement}" in user_prompt_val and not any(
            f in user_prompt_val for f in ("{description}", "{input_format}", "{output_format}", "{examples}", "{time_limit}", "{memory_limit}")
        ):
            # user_prompt is a pass-through — load standard problem_statement template
            _none_prompt = load_prompt(_prompt_path("NONE", two_step=False, three_step=False))
            prompt_config["problem_statement"] = _none_prompt["problem_statement"]
        else:
            prompt_config["problem_statement"] = user_prompt_val
            prompt_config["user_prompt"] = "{problem_statement}"
    problem_statement_template = prompt_config["problem_statement"]

    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    all_results: list[dict] = []
    results_path = os.path.join(OUTPUT_DIR, "results.json")

    if os.path.exists(results_path):
        with open(results_path, "r") as f:
            all_results = json.load(f)
        logging.info(f"Loaded {len(all_results)} previous results")

    done_ids = {r["problem_id"] for r in all_results}
    pending = [(i, sample) for i, sample in enumerate(ds) if str(i) not in done_ids]
    logging.info(f"Problems to process: {len(pending)}")

    write_lock = threading.Lock()

    with ThreadPoolExecutor(max_workers=LLM_WORKERS) as executor:
        futures = {
            executor.submit(
                _process_problem, i, sample,
                system_prompt, prompt_config, problem_statement_template,
            ): i
            for i, sample in pending
        }
        for future in tqdm(as_completed(futures), total=len(futures), desc="Evaluating"):
            try:
                result_entry = future.result()
            except Exception as exc:
                i = futures[future]
                logging.error(f"Problem {i} raised an exception: {exc}")
                continue

            with write_lock:
                all_results.append(result_entry)
                with open(results_path, "w") as f:
                    json.dump(all_results, f, indent=2)

    total_passed = sum(r["tests_passed"] for r in all_results)
    total_tests = sum(r["tests_total"] for r in all_results)
    problems_fully_solved = sum(
        1 for r in all_results if 0 < r["tests_total"] == r["tests_passed"])

    summary = {
        "model": MODEL_NAME,
        "num_samples": len(all_results),
        "total_passed_tests": total_passed,
        "total_tests": total_tests,
        "problems_fully_solved": problems_fully_solved,
        "pass_rate": total_passed / total_tests if total_tests > 0 else 0,
        "solve_rate": problems_fully_solved / len(all_results) if all_results else 0,
    }

    with open(os.path.join(OUTPUT_DIR, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    logging.info(f"Summary: {summary}")
    logging.info(f"Results saved to {OUTPUT_DIR}")
