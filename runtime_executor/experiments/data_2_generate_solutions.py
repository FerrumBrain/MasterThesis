import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
from datasets import load_dataset, Dataset
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer

# Initialize vLLM for chat completion
llm = LLM(
    model='meta-llama/Llama-3.1-8B-Instruct', #'Qwen/Qwen2.5-32B-Instruct', #"/home/shapkin/code-modeling-core/AntonShapkin/runtime/python/experiments/kotlin_core/data/checkpoints/ejo9rhgi/ejo9rhgi-175", #'Qwen/Qwen2.5-32B-Instruct',
    trust_remote_code=True,
    dtype="bfloat16",
    gpu_memory_utilization=0.9,
    max_model_len=8096,
)

def generate_prompt(starter_code: str) -> str:
    prompt = f"Write a Python function to solve the following problem:\n\nStart of the code:\n{starter_code}"
    prompt += f"\n\nAs answer return only function code wrapped into ```python and ```."
    return [{"role": "user", "content": prompt}]

# Chat completion function
# Chat completion function
def generate_chat(
    messages: list,
    max_tokens: int = 1024,
    temperature: float = 0.5,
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
#dataset = Dataset.from_json("regenerated_solutions.json")
dataset = Dataset.from_json("reparsed_dataset.json")

# Generate tests and save results
def generate_and_save_tests(dataset):
    problems = dataset["problem"]
    solutions = dataset["solution"]
    full_codes = [f"{problem}\n{solution}" for problem, solution in zip(problems, solutions)]
    test_prompts = [generate_prompt(problem) for problem in problems]
    generated_solutions = generate_chat(test_prompts)
    new_dataset = Dataset.from_dict({
        "problem": problems,
        "solution": solutions,
        "full_code": full_codes,
        "generated_solution": generated_solutions
    })
    new_dataset.to_json("generated_solutions_iter2.json")

if __name__ == "__main__":
    generate_and_save_tests(dataset.select(range(190_000))) 