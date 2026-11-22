"""
Prompt optimization for CRUXEval using GEPA.

Usage:
    uv run python -m src.prompt_opt.optimize_cruxeval
"""
import os
import json
import yaml
import gepa.optimize_anything as oa
from gepa.optimize_anything import optimize_anything, GEPAConfig, ReflectionConfig
from dotenv import load_dotenv

from src.utils import query_llm, extract_last_python_code_block, Prompt
MODEL_PREFIX = os.getenv("THESIS_MODEL_PREFIX", "")


load_dotenv()

# ── Configuration ──────────────────────────────────────────────────────────────

# Small model being evaluated — deployed on cluster, accessed via NAMESPACE/MODEL_PREFIX.
TASK_MODEL = "none_rank_16_a_32_lr_3e-5_ep_2"

# Large frontier model that proposes prompt mutations — used as a full litellm model name.
REFLECTION_MODEL = "gpt-4.1"

# "input"  → predict the input that produces a given output
# "output" → predict the output produced by a given input
MODE = "input"

NAMESPACE = "mtl"
BASE_URL  = os.getenv("THESIS_BASE_URL", "http://localhost:8000/v1")

SEED_PROMPT_PATHS = {
    "input":  "prompts/cruxeval/input_prediction_few_shot_none.yaml",
    "output": "prompts/cruxeval/output_prediction_few_shot_none.yaml",
}
DATA_PATH = "cruxeval/data/cruxeval.jsonl"

TRAIN_SIZE = 400
VAL_SIZE   = 100

MAX_METRIC_CALLS = 500

MAX_TOKENS  = 1024
TEMPERATURE = 0.0
MAX_RETRIES = 3
BACKOFF     = 1

# ──────────────────────────────────────────────────────────────────────────────

_task_model_name = f"{NAMESPACE}/{MODEL_PREFIX}{TASK_MODEL}"


def _evaluate(candidate: dict, example: dict) -> tuple[float, dict]:
    if MODE == "input":
        user = (candidate["user_template"]
                .replace("{code}",   example["code"])
                .replace("{output}", example["output"]))
    else:
        user = (candidate["user_template"]
                .replace("{code}",  example["code"])
                .replace("{input}", example["input"]))

    prompt = Prompt()
    prompt.system = candidate["system_prompt"]
    prompt.user   = user

    raw       = query_llm(prompt, MAX_RETRIES, BACKOFF, TEMPERATURE, MAX_TOKENS, _task_model_name, BASE_URL)
    predicted = extract_last_python_code_block(raw) or raw.strip()

    if MODE == "input":
        predicted = f"f({predicted})"

    expected = example["expected_output"]
    correct  = float(predicted.strip() == expected.strip())

    oa.log(f"correct={bool(correct)} | predicted={predicted[:80]} | expected={expected[:80]}")
    return correct, {"Predicted": predicted[:200], "Expected": expected[:200]}


def main() -> None:
    os.environ.setdefault("OPENAI_API_KEY",  os.environ["LITELLM_KEY"])
    os.environ.setdefault("OPENAI_API_BASE", BASE_URL)

    with open(SEED_PROMPT_PATHS[MODE]) as f:
        seed_yaml = yaml.safe_load(f)

    seed_candidate = {
        "system_prompt": seed_yaml["system"].strip(),
        "user_template": seed_yaml["user"].strip(),
    }

    with open(DATA_PATH) as f:
        raw_examples = [json.loads(line) for line in f]

    # Attach the ground-truth field used by the evaluator
    examples = []
    for ex in raw_examples:
        ex = dict(ex)
        ex["expected_output"] = ex["output"] if MODE == "input" else ex["output"]
        examples.append(ex)

    train = examples[:TRAIN_SIZE]
    val   = examples[TRAIN_SIZE:TRAIN_SIZE + VAL_SIZE]

    result = optimize_anything(
        seed_candidate=seed_candidate,
        evaluator=_evaluate,
        dataset=train,
        valset=val,
        objective=(
            f"Maximize exact-match accuracy on CRUXEval {MODE} prediction. "
            f"Given a Python function, predict the "
            f"{'input that produces a given output' if MODE == 'input' else 'output for a given input'}."
        ),
        background=(
            "Answers must be valid Python literal(s) wrapped in a ```python block. "
            "No explanation, no extra text outside the code block."
        ),
        config=GEPAConfig(
            reflection=ReflectionConfig(reflection_lm=REFLECTION_MODEL),
            max_metric_calls=MAX_METRIC_CALLS,
        ),
    )

    os.makedirs("outputs", exist_ok=True)
    out_path = f"outputs/gepa_cruxeval_{MODE}_{TASK_MODEL.replace('/', '_')}.yaml"
    with open(out_path, "w") as f:
        yaml.dump(result.best_candidate, f, allow_unicode=True, default_flow_style=False)

    print(f"\nSaved best candidate → {out_path}")
    print(f"Val score: {result.val_score:.4f}")


if __name__ == "__main__":
    main()
