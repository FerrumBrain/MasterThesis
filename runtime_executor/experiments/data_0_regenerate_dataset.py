import os
os.environ["CUDA_VISIBLE_DEVICES"] = "2,3"
from datasets import load_dataset, Dataset
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer

# Initialize vLLM for chat completion
llm = LLM(
    model='Qwen/Qwen2.5-72B-Instruct', # Qwen/Qwen2.5-72B-Instruct #"/home/shapkin/code-modeling-core/AntonShapkin/runtime/python/experiments/kotlin_core/data/checkpoints/ejo9rhgi/ejo9rhgi-175", #'Qwen/Qwen2.5-32B-Instruct',
    trust_remote_code=True,
    dtype="bfloat16",
    gpu_memory_utilization=0.9,
    max_model_len=2048,
    tensor_parallel_size=2,
)

def generate_prompt(starter_code: str) -> str:
    prompt = f"I have a code task (task in function description and its solution in code):\n\n{starter_code}\n\nThe problem is that task is not hard enough. Let's analyze task step-by-step, rewrite task making it much harder (to do that let's first discuss how we can make it harder) and write the solution for that hard task."
    prompt += f"Put the the new task (and solution) as code wrapped into ```python and ```. Comment only hard blocks of code (do not comment every line). Do not change the function name. Do not write example usage of the function. In code block return only new function itself."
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
    test_prompts = [generate_prompt(problem) for problem in full_codes]
    generated_solutions = generate_chat(test_prompts)
    new_dataset = Dataset.from_dict({
        "problem": problems,
        "solution": solutions,
        "full_code": full_codes,
        "new_task": generated_solutions
    })
    new_dataset.to_json("regenerated_solutions.json")

if __name__ == "__main__":
    generate_and_save_tests(dataset.select(range(200_000))) 