import os
import random
import re
import subprocess
import time
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
import yaml
import json
import pandas as pd
import datasets
import fsspec
import tempfile
import shutil

import openai
from dotenv import load_dotenv

load_dotenv()
PISTON_ENDPOINT = "http://localhost:2000/api/v2"
PISTON_LANGUAGE = "cf_python3"
EXTENSION = "py"
PISTON_CONTAINER_NAME = "piston_worker"

_piston_eval_count = 0


class Prompt:
    system: str
    user: str


def query_llm(prompt: Prompt, max_retries, initial_backoff, temperature, max_tokens, model_name, base_url) -> str:
    load_dotenv()

    api_key = os.getenv("LITELLM_KEY", os.getenv("LITELLM_API_KEY", "not-needed"))

    client = openai.OpenAI(
        base_url=base_url,
        api_key=api_key
    )

    retries = 0
    backoff = initial_backoff

    while retries < max_retries:
        try:
            response = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": prompt.system},
                    {"role": "user", "content": prompt.user}
                ],
                temperature=temperature,
                max_tokens=max_tokens
            )

            if response and response.choices:
                return response.choices[0].message.content
            else:
                logging.warning(f"Empty response from model. Retry {retries + 1}/{max_retries}")

        except Exception as e:
            logging.warning(f"Error during generation: {str(e)}. Retry {retries + 1}/{max_retries}")

        sleep_time = backoff + (random.random() * 2)
        logging.info(f"Waiting {sleep_time:.2f} seconds before retry...")
        time.sleep(sleep_time)
        backoff *= 2
        retries += 1

    return None


def load_prompt(path):
    with open(path, 'r') as f:
        return yaml.safe_load(f)


def format_input_output_examples(examples):
    if not examples:
        return ""

    formatted = ""
    for i, ex in enumerate(examples, 1):
        formatted += f"Example {i}:\nInput:\n{ex.get('input', '')}\nOutput:\n{ex.get('output', '')}\n\n"
    return formatted


def format_problem_statement(sample, problem_statement_template):
    return problem_statement_template.format(
        title=sample.get('title', ''),
        description=sample.get('description', ''),
        input_format=sample.get('input_format', ''),
        output_format=sample.get('output_format', ''),
        examples=format_input_output_examples(sample.get('examples', [])),
        note=sample.get('note', ''),
        time_limit=sample.get('time_limit', ''),
        memory_limit=sample.get('memory_limit', '')
    )


def load_dataset(path, format):
    if format not in ['sharegpt', 'parquet', 'hf']:
        raise ValueError(f"Unsupported format: {format}. Supported formats: 'sharegpt', 'parquet', 'hf'")

    is_s3 = path.startswith("s3://")

    if format == 'sharegpt':
        if is_s3:
            with fsspec.open(path, 'r') as f:
                return json.load(f)
        else:
            with open(path, 'r') as f:
                return json.load(f)

    elif format == 'parquet':
        if is_s3:
            with tempfile.NamedTemporaryFile(suffix=".parquet", delete=False) as tmp:
                tmp_path = tmp.name
            try:
                fs, _ = fsspec.core.url_to_fs(path)
                fs.get(path, tmp_path)
                return pd.read_parquet(tmp_path)
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
        else:
            return pd.read_parquet(path)

    elif format == 'hf':
        if is_s3:
            tmp_dir = tempfile.mkdtemp()
            fs, _ = fsspec.core.url_to_fs(path)
            fs.get(path, tmp_dir, recursive=True)
            return datasets.load_from_disk(tmp_dir)
        else:
            return datasets.load_from_disk(path)


def save_dataset(path, dataset, format):
    if format not in ['sharegpt', 'parquet', 'hf']:
        raise ValueError(f"Unsupported format: {format}. Supported formats: 'sharegpt', 'parquet', 'hf'")

    is_s3 = path.startswith("s3://")

    if not is_s3:
        os.makedirs(os.path.dirname(path), exist_ok=True)

    if format == 'sharegpt':
        if is_s3:
            with fsspec.open(path, 'w') as f:
                json.dump(dataset, f, indent=2)
        else:
            with open(path, 'w') as f:
                json.dump(dataset, f, indent=2)

    elif format == 'parquet':
        if isinstance(dataset, list):
            df = pd.DataFrame(dataset)
        elif isinstance(dataset, datasets.Dataset):
            df = dataset.to_pandas()
        else:
            df = dataset

        if is_s3:
            with tempfile.NamedTemporaryFile(suffix=".parquet", delete=False) as tmp:
                tmp_path = tmp.name
            try:
                df.to_parquet(tmp_path, index=False)
                fs, _ = fsspec.core.url_to_fs(path)
                fs.put(tmp_path, path)
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
        else:
            df.to_parquet(path, index=False)

    elif format == 'hf':
        if not isinstance(dataset, datasets.Dataset):
            if isinstance(dataset, list):
                dataset = datasets.Dataset.from_list(dataset)
            elif isinstance(dataset, pd.DataFrame):
                dataset = datasets.Dataset.from_pandas(dataset)
            else:
                raise ValueError("Dataset must be a datasets.Dataset or convertible to it for 'hf' format")

        if is_s3:
            tmp_dir = tempfile.mkdtemp()
            try:
                dataset.save_to_disk(tmp_dir)
                fs, _ = fsspec.core.url_to_fs(path)
                fs.put(tmp_dir, path, recursive=True)
            finally:
                if os.path.exists(tmp_dir):
                    shutil.rmtree(tmp_dir)
        else:
            dataset.save_to_disk(path)


def restart_piston(wait):
    """Restart the Piston Docker container and wait for it to become healthy."""
    logging.info(f"Restarting Piston container '{PISTON_CONTAINER_NAME}'...")
    subprocess.run(["docker", "restart", PISTON_CONTAINER_NAME], check=True)
    time.sleep(wait)
    # Wait until Piston is responsive
    for _ in range(30):
        try:
            r = requests.get(f"{PISTON_ENDPOINT}/runtimes", timeout=5)
            if r.status_code == 200:
                logging.info("Piston is back up.")
                return
        except Exception:
            pass
        time.sleep(2)
    logging.warning("Piston did not become healthy after restart.")


def maybe_restart_piston(every_n, wait):
    """Periodically restart Piston to prevent disk exhaustion. Call after each evaluation."""
    global _piston_eval_count
    _piston_eval_count += 1
    if _piston_eval_count % every_n == 0:
        restart_piston(wait)


def extract_last_python_code_block(text: str) -> str:
    pattern = r"```(?:python)\s*\r?\n(.*?)\r?\n```"
    blocks = re.findall(pattern, text, flags=re.DOTALL | re.IGNORECASE)
    return blocks[-1].strip() if blocks else ""


def _evaluate_single_test(args):
    i, test_case, code, memory_limit, time_limit, generated_checker, input_mode = args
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
            *([{"name": "checker.py", "content": generated_checker}] if generated_checker else []),
            {
                "name": "grader_config",
                "content": "\n".join(
                    f"{key}={value}" for key, value in {
                        "TIME_LIMIT": time_limit,
                        "MEMORY_LIMIT": memory_limit,
                        "INPUT_MODE": input_mode
                    }.items()
                )
            }
        ]
    }

    try:
        response_post = requests.post(
            f"{PISTON_ENDPOINT}/execute",
            json=payload,
            headers={"Content-Type": "application/json"},
            timeout=60,
        )
        result = response_post.json()

        result_is_correct = (
                result
                and 'compile' in result
                and result['compile']['code'] == 0
                and 'run' in result
                and result['run']['code'] == 0
                and result['run']['stdout'].strip() == '1'
        )

        return {
            "i": i,
            "ok": result_is_correct,
            "result": result
        }
    except Exception as e:
        return {
            "i": i,
            "ok": False,
            "error": str(e)
        }


def _run_evaluation(code, all_tests, memory_limit, time_limit, generated_checker, input_mode, max_workers):
    """Run a single evaluation pass (sequential or parallel), stopping on first failure."""
    if max_workers <= 1:
        # Sequential execution – stop on first failure
        results = []
        for i, test_case in enumerate(all_tests):
            result = _evaluate_single_test(
                (i, test_case, code, memory_limit, time_limit, generated_checker, input_mode)
            )
            results.append(result)
            if not result["ok"]:
                break
    else:
        # Parallel execution – cancel remaining on first failure
        args_list = [
            (i, test_case, code, memory_limit, time_limit, generated_checker, input_mode)
            for i, test_case in enumerate(all_tests)
        ]
        results = []
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(_evaluate_single_test, args): args[0] for args in args_list}
            for future in as_completed(futures):
                result = future.result()
                results.append(result)
                if not result["ok"]:
                    # Cancel remaining futures
                    for f in futures:
                        f.cancel()
                    break
        # Sort by test index to maintain order
        results.sort(key=lambda x: x["i"])
    return results


def evaluate_solution(
    code,
    all_tests,
    memory_limit,
    time_limit,
    generated_checker,
    input_mode,
    max_workers,
    restart_every_n,
    restart_wait,
    http_retries,
):
    """Evaluate a solution against all tests with HTTP handling exactly like codeforces_preprocessing.

    Retries up to `http_retries` times ONLY when:
    - error contains 'rosetta error' -> increase memory limit by 50 and retry;
    - error contains "HTTPConnectionPool(host='localhost', port=2000)" -> restart_piston(10) and retry.
    Any other error stops retries immediately.
    """

    retries = 0
    current_memory_limit = memory_limit

    while True:
        results = _run_evaluation(
            code, all_tests, current_memory_limit, time_limit, generated_checker, input_mode, max_workers
        )

        first_fail = next((r for r in results if not r.get("ok")), None)
        if not first_fail:
            break

        if retries >= http_retries:
            break

        err_str = str(first_fail.get("result") if "result" in first_fail else first_fail.get("error"))
        is_rosetta = 'rosetta error' in err_str
        is_conn = "HTTPConnectionPool(host='localhost', port=2000)" in err_str

        if not is_rosetta and not is_conn:
            break

        retries += 1

        if is_rosetta:
            current_memory_limit = current_memory_limit + 50
        if is_conn:
            restart_piston(restart_wait)

    if restart_every_n > 0:
        maybe_restart_piston(restart_every_n, restart_wait)

    return results
