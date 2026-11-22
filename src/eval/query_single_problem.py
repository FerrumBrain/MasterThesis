"""Query two models on a single problem and print their responses."""

import os
from dotenv import load_dotenv
from datasets import load_dataset

from src.utils import query_llm, Prompt, load_prompt, format_problem_statement

NAMESPACE = os.getenv("THESIS_NAMESPACE", "")

MODEL_PREFIX = os.getenv("THESIS_MODEL_PREFIX", "")

load_dotenv()

# ── Constants ─────────────────────────────────────────────────────────────────

MODEL_A_NAME = "qwen-25-coder-7b"
MODEL_B_NAME = "qwen-shuffle-synthetic"

REASONING_TYPE = "NONE"
ADD_NO_THINK   = True
PROMPT_PATH    = f"prompts/codeforces/codeforces/prompt_{REASONING_TYPE}_reasoning.yaml"

BASE_URL      = os.getenv("THESIS_BASE_URL", "http://localhost:8000/v1")
MAX_TOKENS    = 30000
MAX_RETRIES   = 5
INITIAL_BACKOFF = 1
TEMPERATURE   = 0.0


# ── Helpers ───────────────────────────────────────────────────────────────────

def build_prompt(sample: dict, system_prompt: str, user_prompt_template: str,
                 problem_statement_template: str) -> Prompt:
    problem_statement = format_problem_statement(sample, problem_statement_template)
    user = user_prompt_template.format(problem_statement=problem_statement).strip()
    if ADD_NO_THINK:
        user += " /no_think"
    p = Prompt()
    p.system = system_prompt
    p.user = user
    return p


def query_model(name: str, prompt: Prompt) -> str | None:
    model_id = f"{NAMESPACE}/{MODEL_PREFIX}{name}"
    print(f"\n{'='*60}")
    print(f"Model: {name})")
    print(f"{'='*60}")
    response = query_llm(prompt, MAX_RETRIES, INITIAL_BACKOFF, TEMPERATURE,
                         MAX_TOKENS, model_id, BASE_URL)
    print(response)
    return response


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    ds = load_dataset("open-r1/codeforces", "verifiable", split="train")
    sample = ds.filter(lambda x: x['description'] == "You are given array consisting of n integers. Your task is to find the maximum length of an increasing subarray of the given array.\n\nA subarray is the sequence of consecutive elements of the array. Subarray is called increasing if each element of this subarray strictly greater than previous.")[0]
    prompt_config = load_prompt(PROMPT_PATH)
    system_prompt             = prompt_config["system_prompt"].strip()
    user_prompt_template      = prompt_config["user_prompt"]
    problem_statement_template = prompt_config["problem_statement"]

    prompt = build_prompt(sample, system_prompt, user_prompt_template,
                          problem_statement_template)

    print(f"\nProblem: {sample.get('problem_id')}")
    print(f"User prompt:\n{prompt.user}\n")

    query_model(MODEL_A_NAME, prompt)
    query_model(MODEL_B_NAME, prompt)
