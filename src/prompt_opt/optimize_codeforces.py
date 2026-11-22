"""
Prompt optimization for Codeforces using GEPA.

Usage:
    uv run python -m src.prompt_opt.optimize_codeforces
"""
import os
import yaml
import gepa.optimize_anything as oa
from gepa.optimize_anything import optimize_anything, GEPAConfig, EngineConfig, ReflectionConfig
from datasets import load_from_disk, load_dataset
from dotenv import load_dotenv

from src.utils import query_llm, evaluate_solution, format_problem_statement, \
    extract_last_python_code_block, Prompt

MODEL_PREFIX = os.getenv("THESIS_MODEL_PREFIX", "")

load_dotenv()

# ── Configuration ──────────────────────────────────────────────────────────────

# Small model being evaluated — deployed on cluster, accessed via NAMESPACE/MODEL_PREFIX.
TASK_MODEL = "llama31-raw"

# Large frontier model that proposes prompt mutations.
# Must be an openai/-prefixed model name so litellm routes it through BASE_URL proxy
# rather than directly to the provider (which would require a separate API key).
# The proxy handles auth and forwards to the actual model.
REFLECTION_MODEL = "openai/claude-sonnet-4-6"

NAMESPACE = "mtl"
BASE_URL  = os.getenv("THESIS_BASE_URL", "http://localhost:8000/v1")

SEED_PROMPT_PATH = "prompts/codeforces/codeforces/prompt_NONE_reasoning.yaml"
TRAIN_DATASET_PATH = "data/codeforces/processed/self_repair_merged_successful_train+ast+cast+clean"
# Validation uses the full open-r1/codeforces verifiable test split (422 problems).
VAL_SIZE   = 422

TRAIN_SIZE = 1000  # problems used during optimization (training mini-batches)

# Budget: each call = 1 model query + 1 Piston run.
# Increase MAX_METRIC_CALLS for longer search; increase MAX_CANDIDATE_PROPOSALS
# to allow more prompt mutations per iteration before stopping.
MAX_METRIC_CALLS        = None  # no hard budget — stop by iteration count instead
MAX_CANDIDATE_PROPOSALS = 100   # 100 proposal iterations

MAX_TOKENS   = 4096
TEMPERATURE  = 0.0
MAX_RETRIES  = 3
BACKOFF      = 1

# ──────────────────────────────────────────────────────────────────────────────

_task_model_name = f"{NAMESPACE}/{MODEL_PREFIX}{TASK_MODEL}"


def _evaluate(candidate: dict, example: dict) -> tuple[float, dict]:
    try:
        ps = format_problem_statement(example, candidate["problem_statement_template"])
    except KeyError as e:
        oa.log(f"Bad problem_statement_template — unknown key {e}, skipping")
        return 0.0, {"Error": f"bad_template_key_{e}"}
    user = candidate["user_prompt_template"].replace("{problem_statement}", ps).strip()

    prompt = Prompt()
    prompt.system = candidate["system_prompt"]
    prompt.user   = user

    raw  = query_llm(prompt, MAX_RETRIES, BACKOFF, TEMPERATURE, MAX_TOKENS, _task_model_name, BASE_URL)
    if not raw:
        oa.log("LLM returned no response")
        return 0.0, {"Error": "no_response"}
    code = extract_last_python_code_block(raw)

    if not code:
        oa.log("No code block in model output")
        return 0.0, {"Error": "no_code_block", "RawOutput": raw[:300]}

    results = evaluate_solution(
        code,
        example["official_tests"],
        example["memory_limit"],
        example["time_limit"],
        example.get("generated_checker"),
        example["input_mode"],
        max_workers=2,
        restart_every_n=0,
        restart_wait=10,
        http_retries=3,
    )
    n_passed = sum(1 for r in results if r["ok"])
    total    = len(results)
    rate     = n_passed / total if total else 0.0

    asi = {"PassRate": f"{rate:.1%}", "Passed": n_passed, "Total": total}
    failed = [r for r in results if not r["ok"]]
    if failed:
        f = failed[0]
        piston_result = f.get("result", {})
        run = piston_result.get("run", {}) if isinstance(piston_result, dict) else {}
        asi["FailStdout"] = run.get("stdout", "")[:300]
        asi["FailStderr"] = run.get("stderr", "")[:200]

    oa.log(f"pass={rate:.1%} ({n_passed}/{total})")
    return rate, asi


def main() -> None:
    # Route all litellm calls (including the GEPA reflection model) through the proxy.
    os.environ["OPENAI_API_KEY"]  = os.environ["LITELLM_KEY"]
    os.environ["OPENAI_API_BASE"] = BASE_URL

    with open(SEED_PROMPT_PATH) as f:
        seed_yaml = yaml.safe_load(f)

    # Some prompts (e.g. NL) embed problem fields directly in user_prompt without a
    # separate problem_statement key. Fall back to NONE's problem_statement template.
    if "problem_statement" in seed_yaml:
        problem_statement_template = seed_yaml["problem_statement"].strip()
        user_prompt_template = seed_yaml["user_prompt"].strip()
    else:
        with open("prompts/codeforces/codeforces/prompt_NONE_reasoning.yaml") as f:
            problem_statement_template = yaml.safe_load(f)["problem_statement"].strip()
        user_prompt_template = "{problem_statement}\n\nNow solve the problem and return the code."

    seed_candidate = {
        "system_prompt":              seed_yaml["system_prompt"].strip(),
        "problem_statement_template": problem_statement_template,
        "user_prompt_template":       user_prompt_template,
    }

    train_ds = load_from_disk(TRAIN_DATASET_PATH)
    train    = [dict(ex) for ex in train_ds][:TRAIN_SIZE]

    val_ds = load_dataset("open-r1/codeforces", "verifiable", split="test")
    val    = [dict(ex) for ex in val_ds][:VAL_SIZE]

    result = optimize_anything(
        seed_candidate=seed_candidate,
        evaluator=_evaluate,
        dataset=train,
        valset=val,
        objective=(
            "Maximize the fraction of Codeforces competitive programming problems "
            "solved correctly in Python3. A problem is solved when all test cases pass."
        ),
        background=(
            "Problems are algorithmic challenges with strict time and memory limits. "
            "Solutions must read from stdin (input()) and write to stdout (print()). "
            "No debug output. Python3 only."
        ),
        config=GEPAConfig(
            engine=EngineConfig(
                max_metric_calls=MAX_METRIC_CALLS,
                max_candidate_proposals=MAX_CANDIDATE_PROPOSALS,
            ),
            reflection=ReflectionConfig(reflection_lm=REFLECTION_MODEL),
        ),
    )

    os.makedirs("outputs", exist_ok=True)
    seed_name = SEED_PROMPT_PATH.split("/")[-1].replace("prompt_", "").replace("_reasoning.yaml", "").lower()
    out_path = f"outputs/gepa_codeforces_{TASK_MODEL.replace('/', '_')}_{seed_name}_seed.yaml"
    with open(out_path, "w") as f:
        yaml.dump(result.best_candidate, f, allow_unicode=True, default_flow_style=False)

    print(f"\nSaved best candidate → {out_path}")
    print(f"Val score: {result.val_aggregate_scores[result.best_idx]:.4f}")


if __name__ == "__main__":
    main()
