import re
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "2"
from tqdm.auto import tqdm
from datasets import load_dataset, Dataset
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer
from execution.evaluators.humanevalplus import HumanEvalPlusEvaluator
from execution.evaluators.mbpp import MBPPEvaluator
from configs.config import model_names, evaluator_types, finetune_baseline_results_path, finetune_base_model_results_path
from utils.gen_prompts import get_prompt2

def remove_think_blocks(text):
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)

# Initialize vLLM for chat completion
model_name = 'meta-llama/Llama-3.1-8B-Instruct' # "deepseek-ai/deepseek-coder-6.7b-instruct"
llm = LLM(
    model="meta-llama/Llama-3.1-8B-Instruct", #'Qwen/Qwen2.5-32B-Instruct',
    trust_remote_code=True,
    dtype="bfloat16",
    gpu_memory_utilization=0.9,
    max_model_len=8096,
)

def generate_prompt(el, eval_type):
    prompt = get_prompt2(el, eval_type)
    return [{"role": "user", "content": prompt}]

# Chat completion function
def generate_chat(
    messages: list,
    max_tokens: int = 2000,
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
    for eval_type, evaluator_class in evaluator_types.items():
        evaluator = evaluator_class()

        model_name_str = model_name.replace('/', '_')
        save_dir = finetune_base_model_results_path[eval_type]
        save_dir = f"{save_dir}/{model_name_str}"
        if not os.path.exists(f"{save_dir}"):
            os.makedirs(f"{save_dir}")

        prompts = []
        dataset = evaluator.get_problem_descriptions()
        for el_idx, el in tqdm(dataset.items(), total=len(dataset), 
                                position=0, leave=True, 
                                desc=f"Preparing prompts {model_name_str}"):
            prompt = generate_prompt(el, eval_type)
            prompts.append(prompt)

        generated_answers = generate_chat(prompts)
        for (el_idx, el), generated_answer in tqdm(zip(dataset.items(), generated_answers), total=len(dataset), 
                                position=0, leave=True, 
                                desc=f"Saving results {model_name_str}"):
            row_idx_str = str(el_idx).replace('/', '_')
            with open(f"{save_dir}/{row_idx_str}.py", 'w') as f:
                f.write(generated_answer)

if __name__ == "__main__":
    generate_and_save()