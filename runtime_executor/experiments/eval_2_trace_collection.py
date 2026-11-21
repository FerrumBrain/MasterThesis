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
from configs.config import evaluator_types, finetune_baseline_results_path, finetune_base_model_results_path
from configs.config import finetune_baseline_traces_path, finetune_base_model_traces_path
from dotenv import load_dotenv

load_dotenv()

def remove_think_blocks(text):
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)


def run_and_runtime_data(code, trace_dir, trace_prompt, task_id, test_code):
    code = f"{code}\n\n{test_code}"

    os.makedirs(f"{trace_dir}", exist_ok=True)
    
    os.chdir('..')
    with open("code.py", "w") as f:
        f.write(trace_prompt + code)

    try:
        subprocess.run(["python", "code.py"], timeout=15, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except subprocess.TimeoutExpired as e:
        with open(f"experiments/{trace_dir}/{task_id}.txt", "w") as f_out:
            f_out.write(str(e))

    
    if os.path.exists("trace.txt"):
        with open("trace.txt", "r") as f:
            with open(f"experiments/{trace_dir}/{task_id}.txt", "w") as f_out:
                f_out.write(f.read())
    else:
        with open(f"experiments/{trace_dir}/{task_id}.txt", "w") as f_out:
                f_out.write("")
    
    os.remove("code.py")
    if os.path.exists("trace.txt"):
        os.remove("trace.txt")
    os.chdir('experiments')


def analyze_reports(eval_type):
    for baseline_path, traces_path in zip([finetune_baseline_results_path, finetune_base_model_results_path], 
                             [finetune_baseline_traces_path, finetune_base_model_traces_path]):
        save_dir = baseline_path[eval_type]
        evaluator_class = evaluator_types[eval_type]
        evaluator = evaluator_class()
        
        if eval_type == "he":
            client = Together(api_key=os.getenv("TOGETHER_API_KEY"))
            generate_test = lambda code: gpt_generation(
                client, 
                f'Write one (1) test for the following code function:\n\nCode:\n{code}\n\nAs answer return only test as assert function code wrapped into ```python and ```. For example:\n```python\nassert FUNCTION_NAME(input) == output\n```', 
                "Qwen/Qwen2.5-72B-Instruct-Turbo"
            )
        else:
            test_cases = evaluator._prepare_one_test_case()
            generate_test = lambda code, file_name: f"{test_cases[int(file_name)]['test_setup_code']}\n{test_cases[int(file_name)]['test_list']}"

        traces = [ALL_TRACING_NO_CONTEXT] #[ALL_TRACING, FUNCTION_CALLS_TRACING, EXCEPTIONS_TRACING, 
                #TRACE_LINES_TRACING, TRACE_LINES_W_CONTEXT_TRACING, ALL_TRACING_NO_CONTEXT]
        trace_names = ["all_no_context"] #["all", "function_calls", "exceptions", 
                    #"lines", "lines_w_context", "all_no_context"]

        for model_dir in os.listdir(save_dir):
            model_dir_str = model_dir.replace('/', '_')
            for trace, trace_name in zip(traces, trace_names):
                for file in tqdm(os.listdir(f"{save_dir}/{model_dir_str}"), 
                                total=len(os.listdir(f"{save_dir}/{model_dir_str}")),
                                desc=f"Processing {model_dir_str}", position=0, leave=True):
                    if '.py' in file:
                        with open(f"{save_dir}/{model_dir_str}/{file}", "r") as f:
                            code = f.read()
                            clean_code = remove_think_blocks(code)
                            if '```python' in clean_code:
                                clean_code = clean_code.split("```python")[1].split("```")[0].strip()
                            else:
                                clean_code = clean_code.replace("```python", "").replace("```", "").strip()

                            file_name = file.replace('.py', '')
                        trace_base_path = traces_path[eval_type]
                        trace_path = f"{trace_base_path}/{model_dir_str}/{trace_name}"

                        if eval_type == "he":
                            test_code = generate_test(clean_code)
                        else:
                            test_code = generate_test(clean_code, file_name)

                        test_code = remove_think_blocks(test_code)
                        if '```python' in test_code:
                            test_code = test_code.split("```python")[1].split("```")[0].strip()
                        else:
                            test_code = test_code.replace("```python", "").replace("```", "").strip()

                        run_and_runtime_data(
                            clean_code, trace_path, trace, file_name, test_code
                        )


if __name__ == "__main__":
    for eval_type in evaluator_types.keys():
        analyze_reports(eval_type) 