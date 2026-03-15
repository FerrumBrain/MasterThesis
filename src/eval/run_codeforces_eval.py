import json
import os
import logging
from tqdm import tqdm
from dotenv import load_dotenv
from datasets import load_dataset, load_from_disk
from src.utils import query_llm, Prompt, load_prompt, format_problem_statement, \
    extract_last_python_code_block, evaluate_solution

load_dotenv()

MODEL_NAME = "qwen25-7b"
MODEL_DIR = "qwen2-5-7b-coder-instruct_codeforces_10_tested_limit_symbols_train_none_cleared_lr_5e-5_bs_16_ep_1_mgn_3/checkpoint-2184"
# MODEL_DIR = "qwen2-5-7b"

REASONING_TYPE = "NONE"
ADD_NO_THINK = True

EVAL_ON_TEST = False
VAL_DATASET_PATH = "data/codeforces/raw/1_tested__limit_symbols_top_level_val_rating_based_renorm"

PROMPT_PATH = f"prompts/codeforces/prompt_{REASONING_TYPE}_reasoning.yaml"

MODEL_NAME_FORMATTED = f"code-modeling/tkudas-{MODEL_NAME}"
BASE_URL = "https://litellm.labs.jb.gg/"
MAX_TOKENS = 30000
MAX_RETRIES = 5
INITIAL_BACKOFF = 1
TEMPERATURE = 0.0

MAX_WORKERS = 5
RESTART_PISTON_EVERY = 1000
RESTART_WAIT = 10
HTTP_RETRIES = 3

_think_suffix = "no_think" if ADD_NO_THINK else "think"
OUTPUT_DIR = os.path.join(os.getcwd(), "codeforces_results", f"{REASONING_TYPE.lower()}_{_think_suffix}", MODEL_DIR) if EVAL_ON_TEST else os.path.join(os.getcwd(), "codeforces_results", [s for s in VAL_DATASET_PATH.split("/") if s.strip()][-1], f"{REASONING_TYPE.lower()}_{_think_suffix}", MODEL_DIR)

SEED = 42


def evaluate_single_response(response, problem_data):
    if not response:
        logging.warning(f"Failed to get response")
        return {
            "passed": 0,
            "total": 0,
            "results": []
        }

    code = extract_last_python_code_block(response)
    if not code:
        logging.warning(f"No python code block found")
        return {
            "passed": 0,
            "total": 0,
            "results": []
        }

    all_tests = problem_data['official_tests']

    if not all_tests:
        logging.warning(f"No tests available")
        return {
            "passed": 0,
            "total": 0,
            "results": []
        }

    results = evaluate_solution(
        code,
        all_tests,
        problem_data['memory_limit'],
        problem_data['time_limit'],
        problem_data['generated_checker'],
        problem_data['input_mode'],
        max_workers=MAX_WORKERS,
        restart_every_n=RESTART_PISTON_EVERY,
        restart_wait=RESTART_WAIT,
        http_retries=HTTP_RETRIES,
    )
    passed = sum(1 for r in results if r["ok"])
    total = len(results)

    return {
        "passed": passed,
        "total": total,
        "results": results
    }

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # Load verifiable test split from HuggingFace
    if EVAL_ON_TEST:
        logging.info("Loading open-r1/codeforces verifiable test split...")
        ds = load_dataset("open-r1/codeforces", "verifiable", split="test")
    else:
        logging.info("Loading data/codeforces/raw/1_tested__limit_symbols_top_level_train_rating_based_renorm_cleared dataset...")
        ds = load_from_disk(VAL_DATASET_PATH)
    logging.info(f"Loaded {len(ds)} samples")

    # Load prompt config
    prompt_config = load_prompt(PROMPT_PATH)
    system_prompt = prompt_config['system_prompt'].strip()
    user_prompt_template = prompt_config['user_prompt']
    problem_statement_template = prompt_config['problem_statement']

    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    all_results = []
    results_path = os.path.join(OUTPUT_DIR, "results.json")

    if not os.path.exists(results_path):
        for counter, sample in enumerate(tqdm(ds, desc="Processing samples")):
            problem_statement = format_problem_statement(sample, problem_statement_template)

            user_prompt = user_prompt_template.format(
                problem_statement=problem_statement
            ).strip()

            if ADD_NO_THINK:
                user_prompt += "/no_think"

            problem_id = str(counter)

            prompt = Prompt()
            prompt.system = system_prompt
            prompt.user = user_prompt

            logging.info(f"Querying LLM for problem {problem_id}...")
            response = query_llm(
                prompt,
                MAX_RETRIES,
                INITIAL_BACKOFF,
                TEMPERATURE,
                MAX_TOKENS,
                MODEL_NAME_FORMATTED,
                BASE_URL
            )

            eval_result = evaluate_single_response(response, sample)

            logging.info(
                f"Problem {problem_id}: {'passed' if eval_result['passed'] == eval_result['total'] and eval_result['passed'] != 0 else 'failed'} ({eval_result['passed']}/{eval_result['total']} tests)")

            result_entry = {
                "problem_id": problem_id,
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "output": response,
                "tests_passed": eval_result["passed"],
                "tests_total": eval_result["total"],
                "tests_results": eval_result["results"],
            }

            all_results.append(result_entry)

            with open(results_path, "w") as f:
                json.dump(all_results, f, indent=2)

    else:
        raise Exception(f"Results file already exists: {results_path}")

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
        "solve_rate": problems_fully_solved / len(all_results) if all_results else 0
    }

    with open(os.path.join(OUTPUT_DIR, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    logging.info(f"Summary: {summary}")
    logging.info(f"Results saved to {OUTPUT_DIR}")
