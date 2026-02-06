import ast
import subprocess
import os
import logging
import json
import yaml
from dotenv import load_dotenv
from src.utils import query_llm, Prompt

load_dotenv()

DATA_PATH = os.path.join(os.getcwd(), "cruxeval/data/cruxeval.jsonl")
PROMPT_PATH = os.path.join(os.getcwd(),"prompts/cruxeval/output_prediction_few_shot_none.yaml")
GENERATIONS_PATH = "generations.json"
NEW_GENERATIONS_PATH = "new_generations.json"
SCORED_RESULTS_PATH = "scored_results.json"

def run_crux_eval(generations_path, scored_results_path, mode):
    cwd = os.getcwd()
    evaluation_dir = os.path.join(cwd, "cruxeval", "evaluation")
    
    command = [
        "python", "evaluate_generations.py",
        "--generations_path", os.path.abspath(generations_path),
        "--scored_results_path", os.path.abspath(scored_results_path),
        "--mode", mode
    ]
    
    logging.info(f"Running command: {' '.join(command)} in {evaluation_dir}")
    
    result = subprocess.run(command, cwd=evaluation_dir, capture_output=True, text=True)
    
    if result.returncode != 0:
        logging.error(f"Error running cruxeval: {result.stderr}")
    else:
        logging.info(f"Cruxeval finished successfully: {result.stdout}")
        logging.info(result.stdout)
    
    return result

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    with open(PROMPT_PATH, "r") as f:
        prompt_config = yaml.safe_load(f)
    
    system_prompt = prompt_config["system"]
    user_prompt_template = prompt_config["user"]
    
    generations = {}

    if not os.path.exists(GENERATIONS_PATH):
        logging.info(f"Generating generations to {GENERATIONS_PATH}")

        with open(DATA_PATH, "r") as f:
            for i, line in enumerate(f):
                sample = json.loads(line)
                sample_id = sample["id"]
                code = sample["code"]
                sample_input = sample["input"]

                user_prompt = user_prompt_template.replace("{code}", code).replace("{input}", sample_input)

                prompt = Prompt()
                prompt.system = system_prompt
                prompt.user = user_prompt

                logging.info(f"Querying LLM for {sample_id}...")
                response = query_llm(prompt)

                if response:
                    generations[sample_id] = [response]
                else:
                    logging.warning(f"Failed to get response for {sample_id}")
                    generations[sample_id] = [""]

        with open(GENERATIONS_PATH, "w") as f:
            json.dump(generations, f, indent=4)
        
    logging.info(f"Saved generations to {GENERATIONS_PATH}")
    
    run_crux_eval(GENERATIONS_PATH, SCORED_RESULTS_PATH, "output")

