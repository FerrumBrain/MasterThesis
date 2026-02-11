import json
import os
import re
import logging
import requests
from tqdm import tqdm
from dotenv import load_dotenv
from datasets import load_dataset
from src.utils import query_llm, Prompt, load_dataset as load_dataset_from_path, format_problem_statement, extract_last_python_code_block

load_dotenv()

MODEL_NAME = "finetuned-qwen25-7b"
S3_DATASET_PATH = "s3://jettrain-experiments/Timur.Kudashev/thesis/data/codeforces/sharegpt/all_python3__ok__compilable__verifiable__limit_non_empty_lines_100__limit_solutions_per_problem_1_val_rating_based+ast+cast_sharegpt_none_nothink.json"


MODEL_NAME_FORMATTED = f"code-modeling/tkudas-{MODEL_NAME}"
BASE_URL = "https://litellm.labs.jb.gg/"
MAX_TOKENS = 30000
MAX_RETRIES = 5
INITIAL_BACKOFF = 1
TEMPERATURE = 0.0

_dataset_filename = os.path.basename(S3_DATASET_PATH).replace('.json', '')
_dataset_parts = _dataset_filename.split('_')
REASONING_TYPE = _dataset_parts[-2]
THINK_MODE = _dataset_parts[-1]

OUTPUT_DIR = os.path.join(os.getcwd(), "codeforces_results", REASONING_TYPE, THINK_MODE, MODEL_NAME)

PISTON_ENDPOINT = "http://localhost:2000/api/v2"
PISTON_LANGUAGE = "cf_python3"
EXTENSION = "py"

SEED = 42

PROBLEM_STATEMENT_TEMPLATE = """Title: 
{title}

Description: 
{description}

Input: 
{input_format}

Output: 
{output_format}

Examples:
{examples}

Note:
{note}

Constraints:
Time limit: {time_limit} seconds.
Memory limit: {memory_limit} MB."""


def extract_problem_statement_from_user_prompt(user_prompt: str) -> str:
    """Extract the problem statement from user prompt (works with various prompt templates)."""
    # Try to find problem statement between "Problem Statement:" and "TASK:"
    pattern = r"Problem Statement:\s*\n(.*?)\nTASK:"
    match = re.search(pattern, user_prompt, flags=re.DOTALL)
    if match:
        return match.group(1).strip()

    # Fallback: return the whole prompt if pattern not found
    return user_prompt.strip()


def get_all_tests(problem_data):
    all_tests = list(problem_data.get('official_tests') or [])
    return all_tests


def evaluate_code(code, problem_data, all_tests):
    results = []
    for i, test_case in enumerate(all_tests):
        payload = {
            "language": PISTON_LANGUAGE,
            "version": "*",
            "files": [
                {
                    "name": f"main.{EXTENSION}",
                    "content": code
                },
                {
                    "name": "input.txt",
                    "content": test_case['input']
                },
                {
                    "name": "correct_output.txt",
                    "content": test_case['output']
                },
                *([{"name": "checker.py", "content": problem_data['generated_checker']}] if problem_data.get(
                    'generated_checker') else []),
                {
                    "name": "grader_config",
                    "content": "\n".join(
                        f"{key}={value}" for key, value in {
                            "TIME_LIMIT": problem_data['time_limit'],
                            "MEMORY_LIMIT": max(300, problem_data['memory_limit']),
                            "INPUT_MODE": problem_data['input_mode']
                        }.items()
                    )
                }
            ]
        }

        try:
            response_post = requests.post(f"{PISTON_ENDPOINT}/execute", json=payload,
                                          headers={"Content-Type": "application/json"})
            result = response_post.json()

            result_is_correct = (
                    result
                    and 'compile' in result
                    and result['compile']['code'] == 0
                    and 'run' in result
                    and result['run']['code'] == 0
                    and result['run']['stdout'].strip() == '1'
            )

            results.append({
                "i": i,
                "ok": result_is_correct,
                "result": result
            })
        except Exception as e:
            results.append({
                "i": i,
                "ok": False,
                "error": str(e)
            })

    return results


def evaluate_single_response(response, user_prompt, problems_dict):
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

    problem_statement = extract_problem_statement_from_user_prompt(user_prompt)
    if problem_statement not in problems_dict:
        logging.warning(f"No problem data found for user_prompt")
        return {
            "passed": 0,
            "total": 0,
            "results": []
        }

    problem_data = problems_dict[problem_statement]
    all_tests = get_all_tests(problem_data)

    if not all_tests:
        logging.warning(f"No tests available")
        return {
            "passed": 0,
            "total": 0,
            "results": []
        }

    results = evaluate_code(code, problem_data, all_tests)
    passed = sum(1 for r in results if r["ok"])
    total = len(results)

    # logging.info(f"passed {passed}/{total}")

    return {
        "passed": passed,
        "total": total,
        "results": results
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    problems_raw = load_dataset("open-r1/codeforces", "default", split="train")
    logging.info("Preprocessing problems dataset into dictionary...")
    problems_dict = {format_problem_statement(p, PROBLEM_STATEMENT_TEMPLATE): p for p in problems_raw}
    logging.info(f"Loaded {len(problems_dict)} problems")

    logging.info(f"Loading dataset from S3: {S3_DATASET_PATH}")
    dataset = load_dataset_from_path(S3_DATASET_PATH, 'sharegpt')

    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    all_results = []
    results_path = os.path.join(OUTPUT_DIR, "results.json")

    if not os.path.exists(results_path):
        for counter, item in enumerate(tqdm(dataset, desc="Processing samples")):
            system_prompt = item.get("system", "")
            conversations = item.get("conversations", [])
            user_prompt = ""
            for conv in conversations:
                if conv.get("from") == "user":
                    user_prompt = conv.get("value", "")
                    break

            problem_id = str(counter)

            # Extract assistant answer from dataset
            assistant_answer = ""
            for conv in conversations:
                if conv.get("from") == "assistant":
                    assistant_answer = conv.get("value", "")
                    break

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

            eval_result = evaluate_single_response(response, user_prompt, problems_dict)

            logging.info(f"Problem {problem_id}: {'passed' if eval_result['passed'] == eval_result['total'] else 'failed'} ({eval_result['passed']}/{eval_result['total']} tests)")

            result_entry = {
                "problem_id": problem_id,
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "output": response,
                "tests_passed": eval_result["passed"],
                "tests_total": eval_result["total"],
                "tests_results": eval_result["results"],
                "ground_truth": assistant_answer
            }

            all_results.append(result_entry)

            with open(results_path, "w") as f:
                json.dump(all_results, f, indent=2)

    else:
        logging.info(f"Results file already exists: {results_path}")
        with open(results_path, "r") as f:
            all_results = json.load(f)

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
