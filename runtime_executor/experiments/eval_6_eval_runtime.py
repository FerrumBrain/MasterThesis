import os
import re
from tqdm import tqdm
from execution.evaluators.humanevalplus import HumanEvalPlusEvaluator
from execution.evaluators.mbpp import MBPPEvaluator
from configs.config import model_names, evaluator_types, base_results_save_dirs, finetune_baseline_results_path, finetune_base_model_results_path
from configs.config import finetune_baseline_runtime_results_path, finetune_base_model_runtime_results_path
from configs.config import finetune_baseline_runtime_results_path_base, finetune_base_model_runtime_results_path_base

def remove_think_blocks(text):
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)


def eval_model(model_name, dataset, evaluator, eval_type):  
    model_name_str = model_name.replace('/', '_')
    for result_path in [finetune_baseline_runtime_results_path, finetune_base_model_runtime_results_path]:
        save_dir = result_path[eval_type]
        save_dir = f"{save_dir}/{model_name_str}"
        os.makedirs(save_dir, exist_ok=True)

        code_array = {}
        for row_idx, row in tqdm(dataset.items(), total=len(dataset), desc=f"Evaluating {model_name_str}"):
            row_idx_str = str(row_idx).replace('/', '_')
            code_path = f"{save_dir}/{row_idx_str}.py"
            if not os.path.exists(code_path):
                continue

            with open(code_path, 'r') as f:
                raw_code = f.read()

            raw_code = remove_think_blocks(raw_code)
            if '```python' in raw_code:
                raw_code = raw_code.split("```python")[1].split("```")[0].strip()
            else:
                raw_code = raw_code.replace("```python", "").replace("```", "").strip()
            code_array[row_idx] = raw_code
        
        results = evaluator.evaluate_predictions(code_array)
        # Print summary
        print("\n=== Evaluation Summary ===")
        print(f"Total Tasks: {results['summary']['total_tasks']}")
        print(f"Passed Tasks: {results['summary']['passed_tasks']}")
        print(f"Failed Tasks: {results['summary']['failed_tasks']}")
        print(f"Pass Rate: {results['summary']['pass_rate']:.2%}")
        
        print("\nError Distribution:")
        for error_type, count in results['summary']['error_distribution'].items():
            print(f"- {error_type}: {count}")
        
        # Save detailed report
        report_filename = f"{save_dir}/{eval_type}_evaluation_report.json"
        evaluator.save_report(results, report_filename)
        print(f"\nDetailed report saved to {report_filename}")


if __name__ == "__main__":
    for eval_type, evaluator_class in evaluator_types.items():
        evaluator = evaluator_class()
        dataset = evaluator.get_problem_descriptions()

        eval_model("meta-llama/Llama-3.1-8B-Instruct", dataset, evaluator, eval_type) # "deepseek-ai/deepseek-coder-6.7b-instruct" "meta-llama/Llama-3.1-8B-Instruct",