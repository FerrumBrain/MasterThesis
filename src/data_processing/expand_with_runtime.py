import os
import json
import logging
from tqdm import tqdm

from src.utils import save_dataset, load_dataset
from src.context_providers.runtime_provider import RuntimeContextProvider
from configs.runtime_config.runtime_config import RuntimeConfig

OUTPUT_DIR = "data/codeforces/processed/"
NAMES = [
    "1_tested__limit_symbols_top_level_val_rating_based_renorm+ast+cast",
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



def add_runtime_info(dataset, provider, data_name, status_name):
    runtime_data_list = []
    runtime_status_list = []

    for sample in tqdm(dataset, desc=f"Collecting runtime traces ({data_name})"):
        code = sample["source"]
        stdin_input = get_first_test_input(sample)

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
