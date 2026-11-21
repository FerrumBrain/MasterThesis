from utils.gen_prompts import get_prompt
from utils.genutils import gpt_generation
from configs.config import model_names, evaluator_types, base_results_save_dirs
import os
from tqdm import tqdm
from together import Together
from execution.evaluators.humanevalplus import HumanEvalPlusEvaluator
from execution.evaluators.mbpp import MBPPEvaluator
from dotenv import load_dotenv

load_dotenv()


def generate_one(el, client, model_name, eval_type):
    prompt = get_prompt(el, eval_type)
    answer = gpt_generation(client, prompt, model_name)
    return answer


def generate_all(client, model_name, evaluator, eval_type):
    model_name_str = model_name.replace('/', '_')
    save_dir = base_results_save_dirs[eval_type]
    save_dir = f"{save_dir}/{model_name_str}"
    if not os.path.exists(f"{save_dir}"):
        os.makedirs(f"{save_dir}")
    
    dataset = evaluator.get_problem_descriptions()
    for el_idx, el in tqdm(dataset.items(), total=len(dataset), 
                             position=0, leave=True, 
                             desc=f"Generation for model {model_name} and task {eval_type}"):
        el_idx = str(el_idx).replace('/', '_')
        generate_res = generate_one(el, client, model_name, eval_type)

        with open(f"{save_dir}/{el_idx}.py", 'w') as f:
            f.write(generate_res)


if __name__ == '__main__':
    api_key = os.getenv("TOGETHER_API_KEY")
    client = Together(api_key=api_key)

    for eval_type, evaluator_class in evaluator_types.items():
        evaluator = evaluator_class()
        for model_name in model_names:
            generate_all(client, model_name, evaluator, eval_type) 