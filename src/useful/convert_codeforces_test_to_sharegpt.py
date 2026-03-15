"""
Load open-r1/codeforces verifiable test split and convert it to parquet format
with system and user prompts (like convert_to_parquet.py but for the test split).
"""

import os

from datasets import load_dataset
from tqdm import tqdm

from src.utils import load_prompt, format_problem_statement, save_dataset

REASONING_TYPE = "NONE"
ADD_NO_THINK = True

PROMPT_PATH = f"prompts/codeforces/prompt_{REASONING_TYPE}_reasoning.yaml"
OUTPUT_DIR = "data/codeforces/parquet/"
SPLIT = "test"


def main():
    print("Loading open-r1/codeforces verifiable test split …")
    ds = load_dataset("open-r1/codeforces", "verifiable", split="test")
    print(f"  → {len(ds)} rows")

    prompt_config = load_prompt(PROMPT_PATH)
    system_prompt = prompt_config['system_prompt'].strip()
    user_prompt_template = prompt_config['user_prompt']
    problem_statement_template = prompt_config['problem_statement']

    parquet_data = []

    for i, sample in enumerate(tqdm(ds, desc="Converting to Parquet")):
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
                # "difficulty_bucket": sample.get('rating', ''),
                "tests": official_tests,
                "tools_kwargs": {"test_cases": official_tests},
            }
        })

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_filename = f"codeforces_verifiable_test_parquet_{REASONING_TYPE.lower()}_{'no' if ADD_NO_THINK else ''}think.parquet"
    output_path = os.path.join(OUTPUT_DIR, output_filename)

    print(f"Saving {len(parquet_data)} samples to {output_path}")
    save_dataset(output_path, parquet_data, 'parquet')
    print("Done.")


if __name__ == "__main__":
    main()
