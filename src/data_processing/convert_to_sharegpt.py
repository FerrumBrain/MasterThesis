import os
import json
from tqdm import tqdm
import datasets

from src.utils import load_prompt, format_problem_statement, save_dataset, load_dataset

# Constants
NAMES = [
    "3_nochecker_tested__limit_symbols_train_rating_based+ast+cast",
    "3_nochecker_tested__limit_symbols_val_rating_based+ast+cast",
]

REASONING_TYPE = "NONE"
ADD_NO_THINK = True

PROMPT_PATH = f"prompts/codeforces/prompt_{REASONING_TYPE}_reasoning.yaml"

DATASET_DIR = f"data/codeforces/processed/"
OUTPUT_DIR = "data/codeforces/sharegpt/"

def convert(name):
    dataset_path = os.path.join(DATASET_DIR, name)
    print(f"Loading dataset from {dataset_path}")
    ds = load_dataset(dataset_path, 'hf')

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
    problem_statement_template = prompt_config['problem_statement']
    assistant_template = prompt_config['assistant_answer_template']

    sharegpt_data = []

    i = 0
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

        problem_statement = format_problem_statement(enriched_sample, problem_statement_template)

        user_prompt = user_prompt_template.format(
            problem_statement=problem_statement
        ).strip()

        if ADD_NO_THINK:
            user_prompt += "/no_think"

        solution_code = sample.get('source', '')

        if REASONING_TYPE == "AST":
            assistant_answer = assistant_template.format(
                ast=sample['ast_data'],
                solution=solution_code
            )
        elif REASONING_TYPE == "CAST":
            assistant_answer = assistant_template.format(
                cast=sample['compressed_ast_data'],
                solution=solution_code
            )
        elif REASONING_TYPE == "RUNTIME":
            assistant_answer = assistant_template.format(
                runtime=sample['runtime_data'],
                solution=solution_code
            )
        elif REASONING_TYPE == "RUNTIME_VARS":
            assistant_answer = assistant_template.format(
                runtime=sample['runtime_vars_data'],
                solution=solution_code,
            )
        elif REASONING_TYPE == "NL":
            assistant_answer = assistant_template.format(solution=solution_code)
        elif REASONING_TYPE == "NONE":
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
        i += 1

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_path = os.path.join(OUTPUT_DIR,
                               f"{name}_sharegpt_{REASONING_TYPE.lower()}_{'no' if ADD_NO_THINK else ''}think.json")

    print(f"Saving to {output_path}")
    save_dataset(output_path, sharegpt_data, 'sharegpt')


if __name__ == "__main__":
    for name in NAMES:
        convert(name)
