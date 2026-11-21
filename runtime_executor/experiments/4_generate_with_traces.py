import os
import re
from tqdm.auto import tqdm
from together import Together
from utils.genutils import gpt_generation
from configs.config import model_names, evaluator_types, base_results_save_dirs, trace_results_path, traces_path
from dotenv import load_dotenv

load_dotenv()

def remove_think_blocks(text):
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)


def generate_one(el, client, model_name, code, trace, eval_type):
    trace = trace[:3 * 3000]
    if eval_type == "he":
        starter_code = el['starter_code']
        prompt = f'I want solve the following problem:\n\nProblem:{starter_code}\n\n'
    else:
        problem_description = el['problem_description']
        prompt = f'I want write a Python function to solve the following problem:\n\nProblem:{problem_description}\n\n'
    
    prompt += f'I wrote following code (maybe correct or not correct):\n{code}\n\nHere is execution trace of the code on a simple test (single assert test):\n\nTrace:\n{trace}\n\n'
    prompt += f'Given a problem, code and its runtime data, write correct code (fix errors if there are any errors) to solve the problem. As answer return only function code wrapped into ```python and ```.'
    
    answer = gpt_generation(client, prompt, model_name)
    return answer


def generate_all(client, model_name, evaluator, eval_type):
    model_name_str = model_name.replace('/', '_')
    save_dir = trace_results_path[eval_type]
    save_dir = f"{save_dir}/{model_name_str}"
    if not os.path.exists(f"{save_dir}"):
        os.makedirs(f"{save_dir}")
    
    trace_dir = traces_path[eval_type]
    trace_dir = f"{trace_dir}/{model_name_str}"
    result_dir = base_results_save_dirs[eval_type]
    result_dir = f"{result_dir}/{model_name_str}"
    
    dataset = evaluator.get_problem_descriptions()
    for el_idx, el in tqdm(dataset.items(), total=len(dataset), 
                             position=0, leave=True, 
                             desc=f"Generation {model_name_str}"):
        el_idx = str(el_idx).replace('/', '_')
        for trace_name in os.listdir(trace_dir):
            with open(f"{trace_dir}/{trace_name}/{el_idx}.txt", "r") as f:
                trace = f.read()

            with open(f"{result_dir}/{el_idx}.py", "r") as f:
                code = f.read()
                code = remove_think_blocks(code)
                code = code.replace("```python", "").replace("```", "").strip()

            generate_res = generate_one(el, client, model_name, code, trace, eval_type)

            os.makedirs(f"{save_dir}/{trace_name}", exist_ok=True)
            with open(f"{save_dir}/{trace_name}/{el_idx}.py", 'w') as f:
                f.write(generate_res)


if __name__ == '__main__':
    api_key = os.getenv("TOGETHER_API_KEY")
    client = Together(api_key=api_key)

    for eval_type, evaluator_class in evaluator_types.items():
        evaluator = evaluator_class()
        for model_name in model_names:
            generate_all(client, model_name, evaluator, eval_type) 