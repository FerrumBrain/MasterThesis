import os

import datasets
import pandas as pd
from tqdm import tqdm
from src.utils import load_prompt, format_problem_statement, save_dataset, load_dataset

DATASET_NAME = "1_tested__limit_symbols_top_level_val_rating_based_renorm"

REASONING_TYPE = "NONE"
ADD_NO_THINK = True
PROMPT_PATH = f"prompts/codeforces/prompt_{REASONING_TYPE}_reasoning.yaml"

DATASET_PATH = f"data/codeforces/raw/{DATASET_NAME}"
OUTPUT_DIR = "data/codeforces/parquet/"
SPLIT = "test"

def convert():
    print(f"Loading dataset from {DATASET_PATH}")
    ds = load_dataset(DATASET_PATH, 'hf')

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

    parquet_data = []

    i = 0
    for sample in tqdm(ds, desc="Converting to Parquet"):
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

        official_tests = sample.get('official_tests', [])
        parquet_data.append({
            "prompt": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            "extra_info": {
                "split": SPLIT,
                "index": i,
                "difficulty_bucket": sample['rating_bucket'],
                "tests": official_tests,
                "tools_kwargs": {"test_cases": official_tests},
            }
        })
        i += 1

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_filename = f"{DATASET_NAME}_parquet_{REASONING_TYPE.lower()}_{'no' if ADD_NO_THINK else ''}think.parquet"
    output_path = os.path.join(OUTPUT_DIR, output_filename)

    print(f"Saving to {output_path}")
    save_dataset(output_path, parquet_data, 'parquet')


if __name__ == "__main__":
    convert()
