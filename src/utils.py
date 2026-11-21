import io
import os
import random
import re
import subprocess
import time
import tokenize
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


def query_llm_messages(messages: list[dict], max_retries, initial_backoff, temperature, max_tokens, model_name, base_url) -> str:
    load_dotenv()
    api_key = os.getenv("LITELLM_KEY", os.getenv("LITELLM_API_KEY", "not-needed"))
    client = openai.OpenAI(base_url=base_url, api_key=api_key)
    retries = 0
    backoff = initial_backoff
    while retries < max_retries:
        try:
            kwargs = {"model": model_name}
            if temperature is not None:
                kwargs["temperature"] = temperature
            if max_tokens is not None:
                kwargs["max_tokens"] = max_tokens
            response = client.chat.completions.create(messages=messages, **kwargs)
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
            kwargs = {}
            kwargs["model"] = model_name
            if temperature is not None:
                kwargs["temperature"] = temperature
            if max_tokens is not None:
                kwargs["max_tokens"] = max_tokens

            response = client.chat.completions.create(
                messages=[
                    {"role": "system", "content": prompt.system},
                    {"role": "user", "content": prompt.user}
                ],
                **kwargs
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

    formatted_parts = []
    for ex in examples:
        input_str = ex.get('input', '').strip()
        output_str = ex.get('output', '').strip()
        part = f"```input\n{input_str}\n```\n```output\n{output_str}\n```"
        formatted_parts.append(part)

    return "## Examples\n" + "\n-----\n".join(formatted_parts)


def format_problem_statement(sample, problem_statement_template):
    def _str(val):
        return val if val is not None else ''

    return problem_statement_template.format(
        title=_str(sample.get('title')),
        description=_str(sample.get('description')),
        input_format=_str(sample.get('input_format')),
        output_format=_str(sample.get('output_format')),
        examples=format_input_output_examples(sample.get('examples') or []),
        note=_str(sample.get('note')),
        time_limit=_str(sample.get('time_limit')),
        memory_limit=_str(sample.get('memory_limit'))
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


_NON_ASCII_REPLACEMENTS: dict[str, str] = {
    "\u00a0": " ",   "\u2009": " ",   "\u2002": " ",   "\u200b": "",
    "\u2014": "-",   "\u2013": "-",   "\u2212": "-",
    "\u00ab": '<<',   "\u00bb": '>>',   "\u2019": "'",   "\u2018": "'",
    "\u201c": '"',   "\u201d": '"',
    "\u2264": "<=",  "\u2265": ">=",  "\u2260": "!=",  "\u2261": "==",
    "\u2248": "~=",  "\u00d7": "*",   "\u00f7": "/",   "\u00b7": "*",
    "\u22c5": "*",   "\u2022": "*",   "\u2192": "->",  "\u221e": "inf",
    "\u2026": "...", "\u2116": "No.",
    "\u230a": "floor(", "\u230b": ")",
    "\u03c0": "pi",  "\u03b1": "alpha", "\u03b5": "eps", "\u03c1": "rho",
    "\u03c9": "omega", "\u03a6": "Phi",
    "\u00e9": "e",   "\u010d": "c",   "\u010c": "C",   "\u0131": "i",
    "\uff0c": ",",   "\u2122": "",
}


def replace_non_ascii(text: str) -> str:
    import unicodedata
    result = []
    for ch in text:
        if ord(ch) <= 127:
            result.append(ch)
        elif ch in _NON_ASCII_REPLACEMENTS:
            result.append(_NON_ASCII_REPLACEMENTS[ch])
        else:
            normalized = unicodedata.normalize("NFKD", ch)
            result.append(normalized.encode("ascii", "ignore").decode("ascii"))
    return "".join(result)


def remove_comments(source: str) -> str:
    """Remove # comments from Python source using tokenize (safe w.r.t. strings).

    Lines that become empty after comment removal are dropped.
    Falls back to the original source on tokenization errors.
    """
    try:
        lines = source.splitlines(keepends=True)
        comment_cols: dict[int, int] = {}
        for tok_type, _, tok_start, _, _ in tokenize.generate_tokens(
            io.StringIO(source).readline
        ):
            if tok_type == tokenize.COMMENT:
                comment_cols[tok_start[0]] = tok_start[1]

        result = []
        for i, line in enumerate(lines, start=1):
            if i in comment_cols:
                stripped = line[: comment_cols[i]].rstrip()
                if stripped:  # skip lines that are now blank
                    result.append(stripped + "\n")
            else:
                result.append(line)

        return "".join(result)
    except tokenize.TokenError:
        return source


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
