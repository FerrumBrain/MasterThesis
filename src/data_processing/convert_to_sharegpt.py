import os
import json
import datasets
from tqdm import tqdm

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

    prompt_config = load_prompt(PROMPT_PATH)
    system_prompt = prompt_config['system_prompt'].strip()
    user_prompt_template = prompt_config['user_prompt']
    problem_statement_template = prompt_config['problem_statement']
    assistant_template = prompt_config['assistant_answer_template']

    sharegpt_data = []

    i = 0
    for sample in tqdm(ds, desc="Converting to ShareGPT"):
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

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_path = os.path.join(OUTPUT_DIR,
                               f"{name}_sharegpt_{REASONING_TYPE.lower()}_{'no' if ADD_NO_THINK else ''}think.json")

    print(f"Saving to {output_path}")
    save_dataset(output_path, sharegpt_data, 'sharegpt')


if __name__ == "__main__":
    for name in NAMES:
        convert(name)
