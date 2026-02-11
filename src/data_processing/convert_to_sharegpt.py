import os
import json
import datasets
from tqdm import tqdm

from src.utils import load_prompt, format_problem_statement, save_dataset, load_dataset

# Constants
DATASET_NAME = "all_python3__ok__compilable__verifiable__limit_non_empty_lines_100__limit_solutions_per_problem_1_val_rating_based+ast+cast"
DATASET_PATH = f"data/codeforces/processed/{DATASET_NAME}"
REASONING_TYPE = "NONE"
PROMPT_PATH = f"prompts/codeforces/prompt_{REASONING_TYPE}_reasoning.yaml"
OUTPUT_DIR = "data/codeforces/sharegpt/"
ADD_NO_THINK = True
N = 250

def convert():
    print(f"Loading dataset from {DATASET_PATH}")
    ds = load_dataset(DATASET_PATH, 'hf')

    prompt_config = load_prompt(PROMPT_PATH)
    system_prompt = prompt_config['system_prompt'].strip()
    user_prompt_template = prompt_config['user_prompt']
    problem_statement_template = prompt_config['problem_statement']
    assistant_template = prompt_config['assistant_answer_template']

    sharegpt_data = []

    i = 0
    total = len(ds) if N == -1 else N
    for sample in tqdm(ds, desc="Converting to ShareGPT", total=total):
        problem_statement = format_problem_statement(sample, problem_statement_template)

        user_prompt = user_prompt_template.format(
            problem_statement=problem_statement
        ).strip()

        if ADD_NO_THINK:
            user_prompt += "/no_think"

        assistant_answer = assistant_template.format(solution=sample.get('source', ''))
        # TODO: add reasoning to the prompt
        if REASONING_TYPE not in ["NONE"]:
            raise NotImplementedError(f"Reasoning {REASONING_TYPE} is not yet supported")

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

        if i == N:
            break

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_path = os.path.join(OUTPUT_DIR,
                               f"{DATASET_NAME}_sharegpt_{REASONING_TYPE.lower()}_{'no' if ADD_NO_THINK else ''}think{f'_top_{N}' if N != -1 else ''}.json")

    print(f"Saving to {output_path}")
    save_dataset(output_path, sharegpt_data, 'sharegpt')


if __name__ == "__main__":
    convert()
