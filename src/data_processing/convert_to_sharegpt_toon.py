"""Convert processed Codeforces datasets to ShareGPT format with TOON-encoded AST/CAST.

Generates four output files per run (configured by NAMES list below):
  *_sharegpt_v3_ast_toon_think.json      -- one-step AST (TOON)
  *_sharegpt_v3_cast_toon_think.json     -- one-step CAST (TOON)
  *_sharegpt_v3_ast_toon_two_step.json   -- two-step AST (TOON)
  *_sharegpt_v3_cast_toon_two_step.json  -- two-step CAST (TOON)

Source datasets must already contain 'ast_data' and 'compressed_ast_data' columns
(produced by src/data_processing/expand_with_ast.py).

Usage (from repo root):
  uv run python src/data_processing/convert_to_sharegpt_toon.py
"""

from __future__ import annotations

import json
import os

from datasets import load_from_disk
from tqdm import tqdm

import toons
from src.utils import format_problem_statement, load_prompt, replace_non_ascii, save_dataset

# ── Configuration ─────────────────────────────────────────────────────────────

NAMES = [
    "self_repair_merged_successful_train+ast+cast+clean",
    "self_repair_successful_test+ast+cast+clean",
]

DATASET_DIR = "data/codeforces/processed/"
OUTPUT_DIR = "data/codeforces/sharegpt/"

# ── Prompt paths ──────────────────────────────────────────────────────────────

_PROMPTS = {
    ("AST", "one_step"):  "prompts/codeforces/codeforces/prompt_AST_TOON_reasoning.yaml",
    ("CAST", "one_step"): "prompts/codeforces/codeforces/prompt_CAST_TOON_reasoning.yaml",
    ("AST", "two_step"):  "prompts/codeforces/codeforces/prompt_AST_TOON_two_step.yaml",
    ("CAST", "two_step"): "prompts/codeforces/codeforces/prompt_CAST_TOON_two_step.yaml",
}


# ── Helpers ───────────────────────────────────────────────────────────────────

def _encode_context(raw_json_str: str) -> str:
    """Parse a JSON string and re-encode it as TOON."""
    try:
        data = json.loads(raw_json_str)
    except (json.JSONDecodeError, TypeError):
        return raw_json_str  # fall back to original on parse failure
    return toons.dumps(data)


def _make_one_step(
    ds,
    reasoning_type: str,
    name: str,
) -> None:
    prompt_cfg = load_prompt(_PROMPTS[(reasoning_type, "one_step")])
    system_prompt = prompt_cfg["system_prompt"].strip()
    user_tmpl = prompt_cfg["user_prompt"]
    ps_tmpl = prompt_cfg.get("problem_statement")
    asst_tmpl = prompt_cfg["assistant_answer_template"]

    data_field = "ast_data" if reasoning_type == "AST" else "compressed_ast_data"
    fmt_key = "ast" if reasoning_type == "AST" else "cast"

    sharegpt: list[dict] = []

    for sample in tqdm(ds, desc=f"{name} one-step {reasoning_type} TOON"):
        if ps_tmpl is not None:
            ps = format_problem_statement(sample, ps_tmpl)
            user = user_tmpl.format(problem_statement=ps).strip()
        else:
            user = format_problem_statement(sample, user_tmpl).strip()

        raw_context = sample.get(data_field, "{}")
        toon_context = _encode_context(raw_context)

        asst = asst_tmpl.format(
            **{fmt_key: toon_context},
            solution=sample.get("source", ""),
        ).rstrip()

        sharegpt.append({
            "system": system_prompt,
            "conversations": [
                {"from": "user", "value": replace_non_ascii(user)},
                {"from": "assistant", "value": replace_non_ascii(asst)},
            ],
        })

    out_name = f"{name}_sharegpt_v3_{reasoning_type.lower()}_toon_think_ascii.json"
    out_path = os.path.join(OUTPUT_DIR, out_name)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"  Saving {len(sharegpt)} samples → {out_path}")
    save_dataset(out_path, sharegpt, "sharegpt")


def _make_two_step(
    ds,
    reasoning_type: str,
    name: str,
) -> None:
    prompt_cfg = load_prompt(_PROMPTS[(reasoning_type, "two_step")])
    system_prompt = prompt_cfg["system_prompt"].strip()
    ps_tmpl = prompt_cfg.get("problem_statement")
    step1_user_tmpl = prompt_cfg["step1_user_prompt"]
    step2_user = prompt_cfg["step2_user_prompt"].strip()

    data_field = "ast_data" if reasoning_type == "AST" else "compressed_ast_data"
    fmt_key = "ast" if reasoning_type == "AST" else "cast"

    sharegpt: list[dict] = []

    for sample in tqdm(ds, desc=f"{name} two-step {reasoning_type} TOON"):
        if ps_tmpl is not None:
            ps = format_problem_statement(sample, ps_tmpl)
            step1_user = step1_user_tmpl.format(problem_statement=ps).strip()
        else:
            step1_user = format_problem_statement(sample, step1_user_tmpl).strip()

        raw_context = sample.get(data_field, "{}")
        toon_context = _encode_context(raw_context)

        step1_asst = f"```toon\n{toon_context}\n```"
        step2_asst = f"```python\n{sample.get('source', '')}\n```"

        sharegpt.append({
            "system": system_prompt,
            "conversations": [
                {"from": "user",      "value": replace_non_ascii(step1_user)},
                {"from": "assistant", "value": replace_non_ascii(step1_asst)},
                {"from": "user",      "value": replace_non_ascii(step2_user)},
                {"from": "assistant", "value": replace_non_ascii(step2_asst)},
            ],
        })

    out_name = f"{name}_sharegpt_v3_{reasoning_type.lower()}_toon_two_step_ascii.json"
    out_path = os.path.join(OUTPUT_DIR, out_name)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"  Saving {len(sharegpt)} samples → {out_path}")
    save_dataset(out_path, sharegpt, "sharegpt")


def convert(name: str) -> None:
    dataset_path = os.path.join(DATASET_DIR, name)
    print(f"\nLoading {dataset_path}")
    ds = load_from_disk(dataset_path)

    for reasoning_type in ("AST", "CAST"):
        _make_one_step(ds, reasoning_type, name)
        _make_two_step(ds, reasoning_type, name)


if __name__ == "__main__":
    for name in NAMES:
        convert(name)
