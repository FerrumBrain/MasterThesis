import os
os.environ["CUDA_VISIBLE_DEVICES"] = "4,5"
from tqdm.auto import tqdm
from datasets import load_dataset, Dataset
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer
from execution.evaluators.humanevalplus import HumanEvalPlusEvaluator
from execution.evaluators.mbpp import MBPPEvaluator
from configs.config import model_names, evaluator_types, finetune_baseline_results_path, finetune_base_model_results_path
from configs.config import finetune_baseline_traces_path, finetune_base_model_traces_path
from configs.config import finetune_baseline_regen_results_path, finetune_base_model_regen_results_path
from configs.config import finetune_baseline_runtime_results_path, finetune_base_model_runtime_results_path
from configs.config import finetune_baseline_runtime_results_path_base, finetune_base_model_runtime_results_path_base
from utils.gen_prompts import get_prompt

def remove_think_blocks(text):
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)

# Initialize vLLM for chat completion
runtime_type = "all_no_context"
model_name =  "meta-llama/Llama-3.1-8B-Instruct" # "meta-llama/Llama-3.1-8B-Instruct"
llm = LLM(
    model="/home/shapkin/code-modeling-core/AntonShapkin/runtime/python/experiments/kotlin_core/data/checkpoints/ynb9h4m4/ynb9h4m4-332", #'Qwen/Qwen2.5-32B-Instruct',
    trust_remote_code=True,
    dtype="bfloat16",
    gpu_memory_utilization=0.9,
    max_model_len=8096,
    tensor_parallel_size=2,
)

def generate_prompt(el, eval_type, code, trace):
    trace = trace[:3 * 3000]
    if eval_type == "he":
        starter_code = el['starter_code']
        prompt = f'I want solve the following problem:\n\nProblem:{starter_code}\n\n'
    else:
        problem_description = el['problem_description']
        starter_code = el['starter_code']
        prompt = f'I want write a Python function to solve the following problem:\n\nProblem:{problem_description}\n\n'
    
    prompt += f'I wrote following code (maybe correct or not correct):\n{code}\n\nHere is execution trace of the code on a simple test (single assert test):\n\nTrace:\n{trace}\n\n'
    prompt += f'Given a problem, code and its runtime data, write correct code (fix errors if there are any errors) to solve the problem. As answer return only function code wrapped into ```python and ```.'
    prompt += f'Your code should start with:\n{starter_code}'
    return [{"role": "user", "content": prompt}]

# Chat completion function
def generate_chat(
    messages: list,
    max_tokens: int = 1000,
    temperature: float = 0.0,
    top_p: float = 1.0,
    stop: list[str] = None
) -> str:    
    # Set sampling parameters
    params = SamplingParams(
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        stop=stop
    )
    # Generate chat completion
    outputs = llm.chat(messages, params)
    out = [output.outputs[0].text for output in outputs]
    return out


# Generate tests and save results
def generate_and_save():
    for base_path, save_path, trace_path in zip([finetune_baseline_results_path, finetune_base_model_results_path],
                                    [finetune_baseline_runtime_results_path, finetune_base_model_runtime_results_path],
                                    [finetune_baseline_traces_path, finetune_base_model_traces_path]): 
        for eval_type, evaluator_class in evaluator_types.items():
            evaluator = evaluator_class()

            model_name_str = model_name.replace('/', '_')
            save_dir = save_path[eval_type]
            save_dir = f"{save_dir}/{model_name_str}"
            if not os.path.exists(f"{save_dir}"):
                os.makedirs(f"{save_dir}")
            result_dir = base_path[eval_type]
            result_dir = f"{result_dir}/{model_name_str}"
            trace_dir = trace_path[eval_type]
            trace_dir = f"{trace_dir}/{model_name_str}"

            prompts = []
            dataset = evaluator.get_problem_descriptions()
            
            for el_idx, el in tqdm(dataset.items(), total=len(dataset), 
                                    position=0, leave=True, 
                                    desc=f"Preparing prompts {model_name_str}"):
                el_idx_str = str(el_idx).replace('/', '_')
                with open(f"{result_dir}/{el_idx_str}.py", 'r') as f:
                    code = f.read()
                if '```python' in code:
                    code = code.split("```python")[1].split("```")[0].strip()
                else:
                    code = code.replace("```python", "").replace("```", "").strip()
                
                with open(f"{trace_dir}/{runtime_type}/{el_idx_str}.txt", 'r') as f:
                    trace = f.read()
                prompt = generate_prompt(el, eval_type, code, trace)
                prompts.append(prompt)

            generated_answers = generate_chat(prompts)
            for (el_idx, el), generated_answer in tqdm(zip(dataset.items(), generated_answers), total=len(dataset), 
                                    position=0, leave=True, 
                                    desc=f"Saving results {eval_type} {model_name_str}"):
                row_idx_str = str(el_idx).replace('/', '_')
                with open(f"{save_dir}/{row_idx_str}.py", 'w') as f:
                    f.write(generated_answer)

if __name__ == "__main__":
    generate_and_save()