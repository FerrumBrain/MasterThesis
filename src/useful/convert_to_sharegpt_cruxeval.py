import os
import json
import yaml
from tqdm import tqdm
from src.data_processing.utils import save_dataset

# Constants
DATA_PATH = "cruxeval/data/cruxeval.jsonl"
PROMPT_PATH = "prompts/cruxeval/output_prediction_few_shot.yaml"
OUTPUT_DIR = "data/cruxeval/sharegpt/"
DATASET_NAME = "cruxeval"

def convert():
    print(f"Loading prompt from {PROMPT_PATH}")
    with open(PROMPT_PATH, "r") as f:
        prompt_config = yaml.safe_load(f)
    
    system_prompt = prompt_config["system"].strip()
    user_prompt_template = prompt_config["user"].strip()

    sharegpt_data = []

    print(f"Loading data from {DATA_PATH}")
    with open(DATA_PATH, "r") as f:
        lines = f.readlines()

    for line in tqdm(lines, desc="Converting CruxEval to ShareGPT"):
        sample = json.loads(line)
        code = sample["code"]
        sample_input = sample["input"]
        sample_output = sample["output"]

        user_prompt = user_prompt_template.replace("{code}", code).replace("{input}", sample_input)
        
        # In run_crux_eval.py, the prompt ends with "Output: " and expects the LLM to complete it.
        # Here we follow the ShareGPT format where the assistant provides the whole output.
        
        sharegpt_data.append({
            "system": system_prompt,
            "conversations": [
                {
                    "from": "user",
                    "value": user_prompt,
                },
                {
                    "from": "assistant",
                    "value": sample_output
                }
            ]
        })

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_path = os.path.join(OUTPUT_DIR, f"{DATASET_NAME}_sharegpt.json")

    print(f"Saving to {output_path}")
    save_dataset(output_path, sharegpt_data, 'sharegpt')

if __name__ == "__main__":
    convert()
