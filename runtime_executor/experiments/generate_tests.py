import os
from datasets import load_dataset, Dataset
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer

# Initialize vLLM for chat completion
llm = LLM(
    model='Qwen/Qwen2.5-32B-Instruct',
    trust_remote_code=True,
    dtype="bfloat16",
    gpu_memory_utilization=0.9,
    max_model_len=2048,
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
dataset = load_dataset("jinaai/code_exercises")['train']

# Generate tests and save results
def generate_and_save_tests(dataset):
    problems = dataset["problem"]
    solutions = dataset["solution"]
    full_codes = [f"{problem}\n{solution}" for problem, solution in zip(problems, solutions)]
    test_prompts = [generate_prompt(code) for code in full_codes]
    tests = generate_chat(test_prompts)
    new_dataset = Dataset.from_dict({
        "problem": problems,
        "solution": solutions,
        "full_code": full_codes,
        "test": tests
    })
    new_dataset.to_json("generated_tests.json")

if __name__ == "__main__":
    generate_and_save_tests(dataset.select(range(100000))) 