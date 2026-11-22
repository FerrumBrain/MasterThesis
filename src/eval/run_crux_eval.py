import argparse
import subprocess
import os
import logging
import json
import yaml
from dotenv import load_dotenv
from src.utils import query_llm, Prompt, extract_last_python_code_block
MODEL_PREFIX = os.getenv("THESIS_MODEL_PREFIX", "")


load_dotenv()

BASE_URL = os.getenv("THESIS_BASE_URL", "http://localhost:8000/v1")
MAX_TOKENS = 10000
MAX_RETRIES = 5
INITIAL_BACKOFF = 1
TEMPERATURE = 0.0

# ── CLI / defaults ─────────────────────────────────────────────────────────────
_parser = argparse.ArgumentParser(add_help=False)
_parser.add_argument("--model-name",  default="llama31-raw")
_parser.add_argument("--model-dir",   default="llama31/raw")
_parser.add_argument("--namespace",   default="mtl")
_parser.add_argument("--prompt-path", default=os.path.join(os.getcwd(), "prompts/cruxeval/input_few_shot_none.yaml"))
_parser.add_argument("--no-think",    action="store_true", default=False)
_parser.add_argument("--rerun-empty", action="store_true", default=False,
                     help="Load existing generations.json and re-query only empty-string entries.")
_args, _ = _parser.parse_known_args()

MODEL_NAME   = _args.model_name
MODEL_DIR    = _args.model_dir
NAMESPACE    = _args.namespace
ADD_NO_THINK = _args.no_think
PROMPT_PATH  = _args.prompt_path
RERUN_EMPTY  = _args.rerun_empty

DATA_PATH = os.path.join(os.getcwd(), "cruxeval/data/cruxeval.jsonl")
OUTPUT_DIR = os.path.join(
    os.getcwd(), "cruxeval_results",
    os.path.basename(PROMPT_PATH).replace(".yaml", ""),
    "no_think" if ADD_NO_THINK else "think",
    MODEL_DIR,
)
GENERATIONS_PATH = "generations.json"
RAW_RESPONSES_PATH = "raw_responses.json"
PROMPTS_AND_RESPONSES_PATH = "prompts_and_responses.json"
SCORED_RESULTS_PATH = "scored_results.json"
MODEL_NAME_FORMATTED = f"{NAMESPACE}/{MODEL_PREFIX}{MODEL_NAME}"


def run_crux_eval(generations_path, scored_results_path, mode):
    cwd = os.getcwd()
    evaluation_dir = os.path.join(cwd, "cruxeval", "evaluation")

    command = [
        "python", "evaluate_generations.py",
        "--generations_path", os.path.abspath(generations_path),
        "--scored_results_path", os.path.abspath(scored_results_path),
        "--mode", mode
    ]

    logging.info(f"Running command: {' '.join(command)} in {evaluation_dir}")

    result = subprocess.run(command, cwd=evaluation_dir, capture_output=True, text=True)

    if result.returncode != 0:
        logging.error(f"Error running cruxeval: {result.stderr}")
    else:
        logging.info(f"Cruxeval finished successfully: {result.stdout}")
        logging.info(result.stdout)

    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    with open(PROMPT_PATH, "r") as f:
        prompt_config = yaml.safe_load(f)

    system_prompt = prompt_config["system"]
    user_prompt_template = prompt_config["user"]

    task_type = PROMPT_PATH.split('/')[-1].split('.')[0].split('_')[0]

    generations_path = os.path.join(OUTPUT_DIR, GENERATIONS_PATH)
    raw_responses_path = os.path.join(OUTPUT_DIR, RAW_RESPONSES_PATH)
    prompts_and_responses_path = os.path.join(OUTPUT_DIR, PROMPTS_AND_RESPONSES_PATH)

    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    # Load existing state when re-running only the empty samples.
    if RERUN_EMPTY and os.path.exists(generations_path):
        with open(generations_path) as f:
            generations = json.load(f)
        raw_responses = json.load(open(raw_responses_path)) if os.path.exists(raw_responses_path) else {}
        prompts_and_responses = json.load(open(prompts_and_responses_path)) if os.path.exists(prompts_and_responses_path) else {}
        empty_ids = {k for k, v in generations.items() if not v or v[0].strip() == ""}
        logging.info(f"rerun-empty: {len(empty_ids)} of {len(generations)} samples are empty — will re-query those.")
    else:
        generations = {}
        raw_responses = {}
        prompts_and_responses = {}
        empty_ids = None  # run all

    logging.info(f"Generating generations to {generations_path}")

    with open(DATA_PATH, "r") as f:
        for i, line in enumerate(f):
            sample = json.loads(line)
            sample_id = sample["id"]
            code = sample["code"]
            sample_input = sample["input"]
            sample_output = sample["output"]

            if empty_ids is not None and sample_id not in empty_ids:
                continue  # already has a non-empty generation — skip

            if task_type == "input":
                user_prompt = user_prompt_template.replace("{code}", code).replace("{output}", sample_output)
            else:
                user_prompt = user_prompt_template.replace("{code}", code).replace("{input}", sample_input)

            prompt = Prompt()
            prompt.system = system_prompt
            prompt.user = user_prompt

            if ADD_NO_THINK:
                prompt.user += "/no_think"

            logging.info(f"Querying LLM for {sample_id}...")
            response = query_llm(
                prompt,
                MAX_RETRIES,
                INITIAL_BACKOFF,
                TEMPERATURE,
                MAX_TOKENS,
                MODEL_NAME_FORMATTED,
                BASE_URL
            )

            raw_responses[sample_id] = response
            prompts_and_responses[sample_id] = {
                "system_prompt": system_prompt,
                "user_prompt": prompt.user,
                "response": response
            }

            extracted_response = extract_last_python_code_block(response)

            if extracted_response:
                if task_type == "input":
                    extracted_response = f"f({extracted_response})"
                generations[sample_id] = [extracted_response]
            else:
                logging.warning(f"Failed to get response for {sample_id}")
                generations[sample_id] = [""]

    with open(generations_path, "w") as f:
        json.dump(generations, f, indent=4)

    logging.info(f"Saved generations to {generations_path}")

    with open(raw_responses_path, "w") as f:
        json.dump(raw_responses, f, indent=4)

    logging.info(f"Saved raw responses to {raw_responses_path}")

    with open(prompts_and_responses_path, "w") as f:
        json.dump(prompts_and_responses, f, indent=4)

    logging.info(f"Saved prompts and responses to {prompts_and_responses_path}")

    run_crux_eval(generations_path, os.path.join(OUTPUT_DIR, SCORED_RESULTS_PATH), task_type)
