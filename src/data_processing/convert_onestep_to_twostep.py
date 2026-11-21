"""Convert existing one-step ShareGPT datasets to two-step format.

Reads the already-generated one-step JSON files (which contain a single
assistant turn combining the IR sketch and the Python code) and splits
each sample into the standard 4-message two-step conversation:

  user_1   → problem statement + "output only a ```json block"
  asst_1   → the IR (```json ... ```)
  user_2   → "now write the code based on the IR above"
  asst_2   → the Python solution (```python ... ```)

This is equivalent to convert_to_sharegpt_two_step.py but operates on the
already-generated one-step JSON files rather than the raw HF Arrow datasets.

Usage (run from repo root):
  uv run python src/data_processing/convert_onestep_to_twostep.py
"""

import json
import os
import re

from tqdm import tqdm

from src.utils import load_prompt, save_dataset

# ── Configuration ─────────────────────────────────────────────────────────────
INPUT_DIR  = "/Users/Timur.Kudashev/PycharmProjects/LLaMA-Factory/data/codeforces/supposedly_final_v1"
OUTPUT_DIR = "/Users/Timur.Kudashev/PycharmProjects/LLaMA-Factory/data/codeforces/supposedly_final_v1"

# (input_filename, reasoning_type) pairs to process
INPUTS = [
    ("self_repair_merged_successful_train+ast+cast+clean_sharegpt_v3_ast_think_ascii.json",  "AST"),
    ("self_repair_merged_successful_train+ast+cast+clean_sharegpt_v3_cast_think_ascii.json", "CAST"),
    ("self_repair_successful_test+ast+cast+clean_sharegpt_v3_ast_think_ascii.json",          "AST"),
    ("self_repair_successful_test+ast+cast+clean_sharegpt_v3_cast_think_ascii.json",         "CAST"),
]

# The trailing instruction appended by the one-step prompt template.
# Used to strip it off and recover the raw problem statement.
_ONE_STEP_SUFFIX = {
    "AST":  "\n\nNow solve the problem. First output a ```json AST sketch, then the final ```python solution.",
    "CAST": "\n\nNow solve the problem. First output a ```json CAST sketch, then the final ```python solution.",
}

_JSON_BLOCK_RE   = re.compile(r"```json\s*\n(.*?)\n```",   re.DOTALL)
_PYTHON_BLOCK_RE = re.compile(r"```python\s*\n(.*?)\n```", re.DOTALL)


def _extract_blocks(assistant_text: str) -> tuple[str | None, str | None]:
    """Return (ir_fenced, code_fenced) or (None, None) on parse failure.

    Both returned strings include the ``` fences so they slot directly into
    the step1/step2 assistant templates.
    """
    jm = _JSON_BLOCK_RE.search(assistant_text)
    pm = _PYTHON_BLOCK_RE.search(assistant_text)
    if not jm or not pm:
        return None, None
    ir_fenced   = f"```json\n{jm.group(1)}\n```"
    code_fenced = f"```python\n{pm.group(1)}\n```"
    return ir_fenced, code_fenced


def convert(input_filename: str, reasoning_type: str) -> None:
    input_path = os.path.join(INPUT_DIR, input_filename)
    print(f"Loading {input_path}")
    with open(input_path) as f:
        data = json.load(f)

    # Load two-step prompt config
    prompt_path = f"prompts/codeforces/codeforces/prompt_{reasoning_type}_two_step.yaml"
    prompt_config   = load_prompt(prompt_path)
    step1_user_tmpl = prompt_config["step1_user_prompt"]
    step2_user      = prompt_config["step2_user_prompt"].strip()

    suffix = _ONE_STEP_SUFFIX[reasoning_type]

    two_step_data = []
    skipped = 0

    for sample in tqdm(data, desc=f"{input_filename} → two_step"):
        convs = sample["conversations"]
        if len(convs) < 2:
            skipped += 1
            continue

        one_step_user      = convs[0]["value"]
        one_step_assistant = convs[1]["value"]

        # Recover the problem statement by stripping the one-step instruction suffix
        if one_step_user.endswith(suffix):
            problem_statement = one_step_user[: -len(suffix)]
        else:
            # Suffix not found — fall back to using the full user message as-is
            problem_statement = one_step_user

        # Rebuild step1_user with the two-step template (asks for IR only)
        step1_user = step1_user_tmpl.format(
            problem_statement=problem_statement
        ).strip()

        # Extract IR and code blocks from the combined one-step response
        ir_fenced, code_fenced = _extract_blocks(one_step_assistant)
        if ir_fenced is None:
            skipped += 1
            continue

        two_step_data.append({
            "system": sample["system"],
            "conversations": [
                {"from": "user",      "value": step1_user},
                {"from": "assistant", "value": ir_fenced},
                {"from": "user",      "value": step2_user},
                {"from": "assistant", "value": code_fenced},
            ],
        })

    # Output filename: replace the reasoning suffix with _two_step variant
    out_name = input_filename.replace(
        f"_sharegpt_v3_{reasoning_type.lower()}_think_ascii.json",
        f"_sharegpt_v3_{reasoning_type.lower()}_two_step_ascii.json",
    )
    output_path = os.path.join(OUTPUT_DIR, out_name)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"  {len(two_step_data)} samples saved (skipped {skipped}) → {output_path}")
    save_dataset(output_path, two_step_data, "sharegpt")


if __name__ == "__main__":
    for filename, rtype in INPUTS:
        convert(filename, rtype)
