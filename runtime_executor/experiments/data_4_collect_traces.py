import os
import re
import subprocess
from tqdm import tqdm
from together import Together
from execution.evaluators.humanevalplus import HumanEvalPlusEvaluator
from execution.evaluators.mbpp import MBPPEvaluator
from utils.genutils import gpt_generation
from utils.trace_prompts import (ALL_TRACING, FUNCTION_CALLS_TRACING, EXCEPTIONS_TRACING, 
                                 TRACE_LINES_TRACING, TRACE_LINES_W_CONTEXT_TRACING, ALL_TRACING_NO_CONTEXT)
from configs.config import evaluator_types, base_results_save_dirs, traces_path
from dotenv import load_dotenv
from datasets import load_dataset, Dataset

load_dotenv()

def remove_think_blocks(text):
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)


def run_and_runtime_data(code, trace_prompt, test_code):
    code = f"{code}\n\n{test_code}"
    
    os.chdir('..')
    with open("code.py", "w") as f:
        f.write(trace_prompt + code)

    try:
        subprocess.run(["python", "code.py"], timeout=15, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except subprocess.TimeoutExpired as e:
        trace_data = str(e)
    else:
        if os.path.exists("trace.txt"):
            with open("trace.txt", "r") as f:
                trace_data = f.read()
        else:
            trace_data = ""

    os.remove("code.py")
    if os.path.exists("trace.txt"):
        os.remove("trace.txt")
    os.chdir('experiments')
    return trace_data



if __name__ == "__main__":
    # Load the generated tests dataset
    original_dataset = Dataset.from_json("generated_tests_iter2.json")

    # Collect traces and save them as a new column in the dataset
    traces = []
    for example in tqdm(original_dataset, total=len(original_dataset), desc="Collecting traces",
                        leave=True, position=0):
        code = example['full_code']
        code = remove_think_blocks(code)
        code = code.replace("```python", "").replace("```", "")

        test_code = example['test']
        test_code = remove_think_blocks(test_code)
        test_code = test_code.replace("```python", "").replace("```", "")

        trace_data = run_and_runtime_data(code, ALL_TRACING_NO_CONTEXT, test_code)
        traces.append(trace_data)

    # Add traces to the dataset
    original_dataset = original_dataset.add_column("trace", traces)

    # Save the updated dataset
    original_dataset.to_json("generated_tests_with_traces_iter2.json")  
