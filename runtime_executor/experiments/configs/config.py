from execution.evaluators.humanevalplus import HumanEvalPlusEvaluator
from execution.evaluators.mbpp import MBPPEvaluator

model_names = [
    "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo",
    "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
    "Qwen/Qwen2.5-7B-Instruct-Turbo",
    "Qwen/Qwen2.5-72B-Instruct-Turbo"
]

evaluator_types = {
    "he": HumanEvalPlusEvaluator,
    "mbpp": MBPPEvaluator
}

base_results_save_dirs = {
    "he": "results_HE",
    "mbpp": "results_mbpp"
} 

traces_path = {
    "he": "traces_HE",
    "mbpp": "traces_mbpp"
} 

trace_results_path = {
    "he": "results_HE/traces",
    "mbpp": "results_mbpp/traces"
} 

regenerate_base_results_path = {
    "he": "results_HE/regenerate_base",
    "mbpp": "results_mbpp/regenerate_base"
}
