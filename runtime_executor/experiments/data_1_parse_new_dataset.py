import os
from datasets import load_dataset, Dataset
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer
import re



# Load dataset
dataset = Dataset.from_json("regenerated_solutions.json")

def parse_problem(problem):
    code = parse_code(problem)
    if code is None:
        return None
    find_idx_1 = [m.start() for m in re.finditer(f"'''", code)]
    find_idx_2 = [m.start() for m in re.finditer(f'"""', code)]
    if len(find_idx_1) >= 2:
        start_idx = find_idx_1[1]
    elif len(find_idx_2) >= 2:
        start_idx = find_idx_2[1]
    else:
        start_idx = None
        print(f"No start idx found for {code}")
    if start_idx is None:
        return None
    return code[:start_idx+3]

def parse_solution(solution):
    code = parse_code(solution)
    if code is None:
        return None
    find_idx_1 = [m.start() for m in re.finditer(f"'''", code)]
    find_idx_2 = [m.start() for m in re.finditer(f'"""', code)]
    if len(find_idx_1) >= 2:
        start_idx = find_idx_1[1]
    elif len(find_idx_2) >= 2:
        start_idx = find_idx_2[1]
    else:
        start_idx = None
        print(f"No start idx found for {code}")
    if start_idx is None:
        return None
    return code[start_idx+3:]

def parse_code(problem):
    if "```python" in problem:
        return problem.split("```python")[1].split("```")[0].strip()
    else:
        return None

# Generate tests and save results
def generate_and_save_tests(dataset):
    new_tasks = dataset["new_task"]
    problems = [parse_problem(problem) for problem in new_tasks]
    solutions = [parse_solution(solution) for solution in new_tasks]
    full_codes = [parse_code(task) for task in new_tasks]

    problems_new, solutions_new, full_codes_new, new_tasks_new = [], [], [], []
    for problem, solution, full_code, new_task in zip(problems, solutions, full_codes, new_tasks):
        if problem is not None and solution is not None and full_code is not None:
            problems_new.append(problem)
            solutions_new.append(solution)
            full_codes_new.append(full_code)
            new_tasks_new.append(new_task)
    new_dataset = Dataset.from_dict({
        "problem": problems_new,
        "solution": solutions_new,
        "full_code": full_codes_new,
        "new_task": new_tasks_new
    })
    new_dataset.to_json("reparsed_dataset.json")

if __name__ == "__main__":
    generate_and_save_tests(dataset) 