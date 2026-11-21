import os
import json
import logging
from tqdm import tqdm

from src.utils import save_dataset, load_dataset
from src.context_providers.runtime_provider import RuntimeContextProvider
from configs.runtime_config.runtime_config import RuntimeConfig

OUTPUT_DIR = "data/codeforces/processed/"
NAMES = [
    "self_repair_merged_successful_train+ast+cast",
    "self_repair_successful_test+ast+cast",
]
runtime_config_path = "configs/runtime_config/runtime_config.yaml"
runtime_vars_config_path = "configs/runtime_config/runtime_vars_config.yaml"
base_dataset_path = "data/codeforces/processed/"

runtime_data_name = "runtime_data"
runtime_status_name = "runtime_status"
runtime_vars_data_name = "runtime_vars_data"
runtime_vars_status_name = "runtime_vars_status"

config = RuntimeConfig(runtime_config_path)
runtime_provider = RuntimeContextProvider(config)

vars_config = RuntimeConfig(runtime_vars_config_path)
vars_runtime_provider = RuntimeContextProvider(vars_config)


def get_first_test_input(sample):
    """Extract the first test case input from a sample to use as stdin."""
    examples = sample['examples']
    if isinstance(examples, str):
        examples = json.loads(examples)
    return examples[0].get('input', '')


def get_shortest_test_input(sample):
    """
    Pick the example with the smallest input (by character count) to minimise
    trace length.  Shorter inputs → fewer loop iterations → shorter trace.
    Falls back to the first example when the list is empty.
    """
    examples = sample['examples']
    if isinstance(examples, str):
        examples = json.loads(examples)
    if not examples:
        return ''
    return min(examples, key=lambda ex: len(ex.get('input', ''))).get('input', '')



def add_runtime_info(dataset, provider, data_name, status_name, input_selector=None):
    """
    input_selector: callable(sample) -> str  — how to pick the stdin string.
    Defaults to get_shortest_test_input (shortest example = shorter trace).
    Pass get_first_test_input to restore the old behaviour.
    """
    if input_selector is None:
        input_selector = get_shortest_test_input

    runtime_data_list = []
    runtime_status_list = []

    for sample in tqdm(dataset, desc=f"Collecting runtime traces ({data_name})"):
        code = sample["source"]
        stdin_input = input_selector(sample)

        (trace_data, execution_status) = provider.extract_runtime_from_code(code, stdin_input)
        runtime_data_list.append(trace_data)
        runtime_status_list.append(json.dumps(execution_status))

    dataset = dataset.add_column(data_name, runtime_data_list)
    dataset = dataset.add_column(status_name, runtime_status_list)

    return dataset


def process_runtime_datasets(name):
    dataset_path = os.path.join(base_dataset_path, name)

    logging.info(f"Processing dataset from {dataset_path}")
    dataset = load_dataset(dataset_path, 'hf')

    dataset_with_runtime = add_runtime_info(dataset, runtime_provider, runtime_data_name, runtime_status_name)
    dataset_with_both = add_runtime_info(dataset_with_runtime, vars_runtime_provider, runtime_vars_data_name, runtime_vars_status_name)

    output_path = os.path.join(OUTPUT_DIR, f"{name}+runtime")

    logging.info(f"Saving dataset to {output_path}")
    save_dataset(output_path, dataset_with_both, 'hf')

    logging.info("Processing complete!")

    return output_path


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    for name in NAMES:
        process_runtime_datasets(name)
        logging.info("Dataset expanded successfully")
