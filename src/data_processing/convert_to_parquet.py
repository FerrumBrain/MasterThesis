import os

import datasets
import pandas as pd
from tqdm import tqdm
from src.utils import load_prompt, format_problem_statement, save_dataset, load_dataset

DATASET_NAME = "3_nochecker_tested__limit_symbols_val_rating_based+ast+cast"

REASONING_TYPE = "NONE"
ADD_NO_THINK = True
PROMPT_PATH = f"prompts/codeforces/prompt_{REASONING_TYPE}_reasoning.yaml"

DATASET_PATH = f"data/codeforces/processed/{DATASET_NAME}"
OUTPUT_DIR = "data/codeforces/parquet/"
SPLIT = "test"

def convert():
    print(f"Loading dataset from {DATASET_PATH}")
    ds = load_dataset(DATASET_PATH, 'hf')

    prompt_config = load_prompt(PROMPT_PATH)
    system_prompt = prompt_config['system_prompt'].strip()
    user_prompt_template = prompt_config['user_prompt']
    problem_statement_template = prompt_config['problem_statement']

    parquet_data = []

    i = 0
    for sample in tqdm(ds, desc="Converting to Parquet"):
        problem_statement = format_problem_statement(sample, problem_statement_template)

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
