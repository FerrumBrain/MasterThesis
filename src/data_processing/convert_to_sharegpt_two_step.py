"""Convert processed Codeforces datasets to two-step ShareGPT format.

Two-step format: a 4-message multi-turn conversation:
  user_1 → "generate the IR for this problem"
  asst_1 → the IR (AST/CAST/runtime trace)
  user_2 → "now write the code"
  asst_2 → the Python solution

This allows training with `mask_history: true` in LLaMa-Factory to supervise
only the code-generation turn, or with `mask_history: false` to supervise both.

Usage (run from repo root):
  python src/data_processing/convert_to_sharegpt_two_step.py

Configure NAMES, REASONING_TYPE at the top of this file.
"""

import os

import datasets
from datasets import load_from_disk
from tqdm import tqdm

from src.utils import load_prompt, save_dataset, format_problem_statement, replace_non_ascii

# ── Configuration ─────────────────────────────────────────────────────────────
# For AST / CAST use the +ast+cast+clean dataset.
# For RUNTIME* use the +ast+cast+runtime+compressed+clean dataset.
NAMES = [
    # AST / CAST two-step — use +ast+cast+clean:
    # "self_repair_merged_successful_train+ast+cast+clean",
    # "self_repair_successful_test+ast+cast+clean",
    # RUNTIME two-step — use +runtime+compressed+clean:
    "self_repair_merged_successful_train+ast+cast+runtime+compressed+clean",
    "self_repair_successful_test+ast+cast+runtime+compressed+clean",
]

# Available reasoning types for two-step:
#   AST, CAST,
#   RUNTIME, RUNTIME_VARS,
#   RUNTIME_TRUNCATED, RUNTIME_LOOPS, RUNTIME_SATURATED, RUNTIME_COMBINED
REASONING_TYPE = "RUNTIME"

DATASET_DIR = "data/codeforces/processed/"
OUTPUT_DIR = "data/codeforces/sharegpt_ascii/"

# ── Mapping: reasoning type → dataset column name ─────────────────────────────
_IR_COLUMN = {
    "AST":               "ast_data",
    "CAST":              "compressed_ast_data",
    "RUNTIME":           "runtime_data",
    "RUNTIME_VARS":      "runtime_vars_data",
    "RUNTIME_TRUNCATED": "runtime_data_truncated",
    "RUNTIME_LOOPS":     "runtime_data_loops",
    "RUNTIME_SATURATED": "runtime_data_saturated",
    "RUNTIME_COMBINED":  "runtime_data_combined",
}

# ── Runtime modalities whose assistant_1 template uses plain text (no fences) ──
_RUNTIME_TYPES = {
    "RUNTIME", "RUNTIME_VARS", "RUNTIME_TRUNCATED",
    "RUNTIME_LOOPS", "RUNTIME_SATURATED", "RUNTIME_COMBINED",
}


def convert(name: str) -> None:
    dataset_path = os.path.join(DATASET_DIR, name)
    print(f"Loading dataset from {dataset_path}")
    ds = load_from_disk(dataset_path)

    # ── Enrich with problem metadata if 'title' column is missing ─────────────
    problems_index_by_pid: dict | None = None
    problems_index_by_ci: dict | None = None
    if hasattr(ds, "column_names") and "title" not in ds.column_names:
        print("'title' not found — loading open-r1/codeforces to merge metadata…")
        problems_raw = datasets.load_dataset("open-r1/codeforces", "default", split="train")

        def _core(p: dict) -> dict:
            return {k: p.get(k, "") for k in
                    ("title", "description", "input_format", "output_format",
                     "examples", "note", "time_limit", "memory_limit")}

        problems_index_by_pid = {}
        problems_index_by_ci = {}
        for p in problems_raw:
            core = _core(p)
            pid = p.get("problem_id") or p.get("id")
            if pid:
                problems_index_by_pid[str(pid)] = core
            c_id = p.get("contest_id") or p.get("contestId")
            p_idx = p.get("index") or p.get("problem_index")
            if c_id is not None and p_idx is not None:
                problems_index_by_ci[(str(c_id), str(p_idx))] = core

    # ── Load prompt config ─────────────────────────────────────────────────────
    prompt_path = f"prompts/codeforces/codeforces/prompt_{REASONING_TYPE}_two_step.yaml"
    prompt_config = load_prompt(prompt_path)

    system_prompt = prompt_config["system_prompt"].strip()
    problem_statement_template = prompt_config.get("problem_statement")
    step1_user_template  = prompt_config["step1_user_prompt"]
    step1_asst_template  = prompt_config["step1_assistant_template"]
    step2_user_prompt    = prompt_config["step2_user_prompt"].strip()
    step2_asst_template  = prompt_config["step2_assistant_template"]

    ir_col = _IR_COLUMN[REASONING_TYPE]

    sharegpt_data = []
    skipped = 0

    for sample in tqdm(ds, desc=f"Converting {name} → two_step/{REASONING_TYPE.lower()}"):
        # ── Enrich with metadata ───────────────────────────────────────────────
        enriched = dict(sample)
        if problems_index_by_pid is not None and "title" not in enriched:
            meta = None
            pid = enriched.get("problem_id")
            if pid is not None:
                meta = problems_index_by_pid.get(str(pid))
            if meta is None:
                c_id = enriched.get("contest_id") or enriched.get("contestId")
                p_idx = enriched.get("problem_index") or enriched.get("index")
                if c_id is not None and p_idx is not None:
                    meta = problems_index_by_ci.get((str(c_id), str(p_idx)))
            if meta:
                enriched = {**meta, **enriched}

        # ── Problem statement ──────────────────────────────────────────────────
        if problem_statement_template is not None:
            problem_statement = format_problem_statement(enriched, problem_statement_template)
        else:
            problem_statement = ""

        # ── IR value ──────────────────────────────────────────────────────────
        ir_value = (enriched.get(ir_col) or "").strip()
        if not ir_value:
            skipped += 1
            continue

        # ── Step-1 user prompt ─────────────────────────────────────────────────
        step1_user = step1_user_template.format(
            problem_statement=problem_statement
        ).strip()
        step1_user = replace_non_ascii(step1_user)

        # ── Step-1 assistant (the IR) ──────────────────────────────────────────
        if REASONING_TYPE in _RUNTIME_TYPES:
            step1_asst = step1_asst_template.format(runtime=ir_value).strip()
        elif REASONING_TYPE == "AST":
            step1_asst = step1_asst_template.format(ast=ir_value).strip()
        elif REASONING_TYPE == "CAST":
            step1_asst = step1_asst_template.format(cast=ir_value).strip()
        else:
            raise ValueError(f"Unknown REASONING_TYPE: {REASONING_TYPE}")

        # ── Step-2 user prompt (static per modality) ───────────────────────────
        step2_user = replace_non_ascii(step2_user_prompt)

        # ── Step-2 assistant (the code) ────────────────────────────────────────
        solution_code = enriched.get("source", "")
        step2_asst = step2_asst_template.format(solution=solution_code).strip()

        sharegpt_data.append({
            "system": system_prompt,
            "conversations": [
                {"from": "user",      "value": step1_user},
                {"from": "assistant", "value": step1_asst},
                {"from": "user",      "value": step2_user},
                {"from": "assistant", "value": step2_asst},
            ],
        })

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_name = f"{name}_sharegpt_v3_{REASONING_TYPE.lower()}_two_step_ascii.json"
    output_path = os.path.join(OUTPUT_DIR, out_name)
    print(f"Saving {len(sharegpt_data)} samples (skipped {skipped} with missing IR) → {output_path}")
    save_dataset(output_path, sharegpt_data, "sharegpt")


if __name__ == "__main__":
    for name in NAMES:
        convert(name)
