import os
import json

from datasets import load_from_disk
from tqdm import tqdm
import datasets

from src.utils import load_prompt, save_dataset, load_dataset, format_problem_statement

# Constants
# For RUNTIME_TRUNCATED / RUNTIME_LOOPS / RUNTIME_SATURATED / RUNTIME_COMBINED
# use the +compressed dataset which has the extra columns produced by
# src/data_processing/compress_runtime_data.py:
#   "self_repair_merged_successful_train+ast+cast+runtime+compressed"
#   "self_repair_successful_test+ast+cast+runtime+compressed"
NAMES = [
    "codeforces_successful_train",
    "codeforces_successful_val",
]

# Available reasoning types:
#   NONE, NL, AST, CAST,
#   RUNTIME, RUNTIME_VARS,
#   RUNTIME_TRUNCATED, RUNTIME_LOOPS,
#   RUNTIME_SATURATED, RUNTIME_COMBINED
REASONING_TYPE = "NONE"
ADD_NO_THINK = True

PROMPT_PATH = f"prompts/codeforces/codeforces/prompt_{REASONING_TYPE}_reasoning.yaml"

DATASET_DIR = "data/codeforces/processed/"
OUTPUT_DIR = "data/codeforces/sharegpt/"

def convert(name):
    dataset_path = os.path.join(DATASET_DIR, name)
    print(f"Loading dataset from {dataset_path}")
    ds = load_from_disk(dataset_path)

    # If problem metadata is missing (e.g., 'title'), enrich samples from the problems dataset
    problems_index_by_pid = None
    problems_index_by_ci = None
    if hasattr(ds, 'column_names') and 'title' not in ds.column_names:
        print("'title' not found in dataset columns. Loading problems dataset to merge metadata...")
        problems_raw = datasets.load_dataset("open-r1/codeforces", "default", split="train")

        def _extract_core_fields(p):
            return {
                'title': p.get('title', ''),
                'description': p.get('description', ''),
                'input_format': p.get('input_format', ''),
                'output_format': p.get('output_format', ''),
                'examples': p.get('examples', []),
                'note': p.get('note', ''),
                'time_limit': p.get('time_limit', ''),
                'memory_limit': p.get('memory_limit', ''),
            }

        problems_index_by_pid = {}
        problems_index_by_ci = {}
        for p in problems_raw:
            core = _extract_core_fields(p)
            pid = p.get('problem_id') or p.get('id')
            if pid:
                problems_index_by_pid[str(pid)] = core
            # Build (contest_id, index) key as a fallback
            c_id = p.get('contest_id') or p.get('contestId')
            p_idx = p.get('index') or p.get('problem_index')
            if c_id is not None and p_idx is not None:
                problems_index_by_ci[(str(c_id), str(p_idx))] = core

    prompt_config = load_prompt(PROMPT_PATH)
    system_prompt = prompt_config['system_prompt'].strip()
    user_prompt_template = prompt_config['user_prompt']
    # problem_statement is optional: some prompts (e.g. NL) embed the problem
    # fields directly in user_prompt rather than via a {problem_statement} slot.
    problem_statement_template = prompt_config.get('problem_statement')

    sharegpt_data = []

    for sample in tqdm(ds, desc="Converting to ShareGPT"):
        # Enrich with problem metadata if needed
        enriched_sample = sample
        if problems_index_by_pid is not None and 'title' not in sample:
            meta = None
            pid = sample.get('problem_id')
            if pid is not None:
                meta = problems_index_by_pid.get(str(pid))
            if meta is None:
                c_id = sample.get('contest_id') or sample.get('contestId')
                p_idx = sample.get('problem_index') or sample.get('index')
                if c_id is not None and p_idx is not None:
                    meta = problems_index_by_ci.get((str(c_id), str(p_idx)))
            if meta is not None:
                enriched_sample = {**meta, **sample}

        if problem_statement_template is not None:
            # Standard layout: separate problem_statement template + {problem_statement} slot
            problem_statement = format_problem_statement(enriched_sample, problem_statement_template)
            user_prompt = user_prompt_template.format(
                problem_statement=problem_statement
            ).strip()
        else:
            # Flat layout: problem fields are embedded directly in user_prompt
            user_prompt = format_problem_statement(enriched_sample, user_prompt_template).strip()

        if ADD_NO_THINK:
            user_prompt += " /no_think"

        solution_code = sample.get('source', '')

        # Default assistant template if not provided
        assistant_template = prompt_config.get('assistant_answer_template', "```python\n{solution}\n```")

        if REASONING_TYPE == "AST":
            assistant_answer = assistant_template.format(
                ast=sample.get('ast_data', '{}'),
                solution=solution_code,
            )
        elif REASONING_TYPE == "CAST":
            assistant_answer = assistant_template.format(
                cast=sample.get('compressed_ast_data', '{}'),
                solution=solution_code,
            )
        elif REASONING_TYPE == "RUNTIME":
            assistant_answer = assistant_template.format(
                runtime=sample.get('runtime_data', ''),
                solution=solution_code,
            )
        elif REASONING_TYPE == "RUNTIME_VARS":
            assistant_answer = assistant_template.format(
                runtime=sample.get('runtime_vars_data', ''),
                solution=solution_code,
            )
        # Compressed runtime variants — sourced from the +compressed dataset
        elif REASONING_TYPE == "RUNTIME_TRUNCATED":
            assistant_answer = assistant_template.format(
                runtime=sample.get('runtime_data_truncated', ''),
                solution=solution_code,
            )
        elif REASONING_TYPE == "RUNTIME_LOOPS":
            assistant_answer = assistant_template.format(
                runtime=sample.get('runtime_data_loops', ''),
                solution=solution_code,
            )
        elif REASONING_TYPE == "RUNTIME_SATURATED":
            assistant_answer = assistant_template.format(
                runtime=sample.get('runtime_data_saturated', ''),
                solution=solution_code,
            )
        elif REASONING_TYPE == "RUNTIME_COMBINED":
            assistant_answer = assistant_template.format(
                runtime=sample.get('runtime_data_combined', ''),
                solution=solution_code,
            )
        elif REASONING_TYPE in ("NL", "NONE"):
            assistant_answer = assistant_template.format(solution=solution_code)
        else:
            raise ValueError(f"Invalid REASONING_TYPE: {REASONING_TYPE}")

        sharegpt_data.append({
            "system": system_prompt,
            "conversations": [
                {
                    "from": "user",
                    "value": user_prompt,
                },
                {
                    "from": "assistant",
                    "value": assistant_answer
                }
            ]
        })

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_path = os.path.join(OUTPUT_DIR,
                               f"{name}_sharegpt_v3_{REASONING_TYPE.lower()}_{'no' if ADD_NO_THINK else ''}think.json")

    print(f"Saving to {output_path}")
    save_dataset(output_path, sharegpt_data, 'sharegpt')


if __name__ == "__main__":
    for name in NAMES:
        convert(name)
