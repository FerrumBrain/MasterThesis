import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"
import re
from datasets import load_dataset, Dataset
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer

def remove_think_blocks(text):
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)

# Initialize vLLM for chat completion
llm = LLM(
    model='Qwen/Qwen2.5-32B-Instruct',
    trust_remote_code=True,
    dtype="bfloat16",
    gpu_memory_utilization=0.9,
    max_model_len=4096,
    tensor_parallel_size=4,
)

def generate_prompt(code: str) -> str:
    prompt = f"""Write one (1) test for the following code function:\n\n"""
    prompt += f"""Code:\n{code}\n\n"""
    prompt += f"""As answer return only test as assert function code wrapped into ```python and ```."""
    prompt += f"""For example:\n```python\nassert FUNCTION_NAME(input) == output\n```"""
    return [{"role": "user", "content": prompt}]

# Chat completion function
# Chat completion function
def generate_chat(
    messages: list,
    max_tokens: int = 1024,
    temperature: float = 0.0,
    top_p: float = 0.95,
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

# Load dataset
dataset = Dataset.from_json("generated_solutions_iter2.json")

def clean_code(code):
    code = remove_think_blocks(code)
    if "```python" in code:
        code = code.split("```python")[1]
    else:
        code = None
    if code is not None and "```" in code:
        code = code.split("```")[0]
        code = code.strip()
    else:
        code = None
    return code

# Generate tests and save results
def generate_and_save_tests(dataset):
    problems = dataset["problem"]
    solutions = dataset["generated_solution"]
    true_solutions = dataset["solution"]
    full_codes = [f"{clean_code(solution)}" for solution in solutions]

    problems_clean, solutions_clean, true_solutions_clean, full_codes_clean = [], [], [], []
    for problem, solution, true_solution, full_code in zip(problems, solutions, true_solutions, full_codes):
        if full_code is not None:
            problems_clean.append(problem)
            solutions_clean.append(solution)
            true_solutions_clean.append(true_solution)
            full_codes_clean.append(full_code)

    test_prompts = [generate_prompt(code) for code in full_codes_clean]
    tests = generate_chat(test_prompts)
    new_dataset = Dataset.from_dict({
        "problem": problems_clean,
        "solution": true_solutions_clean,
        "full_code": full_codes_clean,
        "test": tests,
        "generated_solution": solutions_clean
    })
    new_dataset.to_json("generated_tests_iter2.json")

if __name__ == "__main__":
    generate_and_save_tests(dataset) 