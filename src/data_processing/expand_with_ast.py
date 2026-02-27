import os
import logging
from tqdm import tqdm

from src.utils import save_dataset, load_dataset
from src.context_providers.ast_provider import ASTContextProvider
from configs.ast_config.ast_config import ASTConfig

OUTPUT_DIR = "data/codeforces/processed/"
NAMES = [
    "3_nochecker_tested__limit_symbols_full",
    "3_nochecker_tested__limit_symbols_train_rating_based",
    "3_nochecker_tested__limit_symbols_val_rating_based",
]
ast_config_path = "configs/ast_config/ast_config.yaml"
compressed_ast_config_path = "configs/ast_config/compressed_ast_config.yaml"
base_dataset_path = "data/codeforces/raw/"
base_config_path = "configs/config.yaml"
ast_data_name = "ast_data"
ast_stats_name = "ast_stats"
compressed_ast_data_name = "compressed_ast_data"
compressed_ast_stats_name = "compressed_ast_stats"

config = ASTConfig(base_config_path, ast_config_path)
ast_provider = ASTContextProvider(config)

compressed_config = ASTConfig(base_config_path, compressed_ast_config_path)
compressed_ast_provider = ASTContextProvider(compressed_config)

def remove_common_indent(code):
    if not code:
        return code

    lines = code.splitlines()

    min_indent = float('inf')
    for line in lines:
        stripped = line.lstrip()
        if stripped:
            indent = len(line) - len(stripped)
            min_indent = min(min_indent, indent)

    if min_indent == float('inf') or len(lines) <= 1:
        return code

    dedented_lines = []
    for line in lines:
        if line.strip():
            dedented_lines.append(line[min_indent:])
        else:
            dedented_lines.append(line)

    return '\n'.join(dedented_lines)


def add_ast_info(dataset, provider, data_name, stats_name):
    ast_data_list = []
    ast_stats_list = []

    for sample in tqdm(dataset, desc="Processing samples"):
        (ast_data_json, ast_stats_json) = provider.extract_ast_from_code(sample["source"])
        ast_data_list.append(ast_data_json)
        ast_stats_list.append(ast_stats_json)

    dataset = dataset.add_column(data_name, ast_data_list)
    dataset = dataset.add_column(stats_name, ast_stats_list)

    return dataset


def process_ast_datasets(name):
    dataset_path = os.path.join(base_dataset_path, name)

    logging.info(f"Processing dataset from {dataset_path}")
    dataset = load_dataset(dataset_path, 'hf')

    dataset_with_ast = add_ast_info(dataset, ast_provider, ast_data_name, ast_stats_name)
    dataset_with_ast_with_cast = add_ast_info(dataset_with_ast, compressed_ast_provider, compressed_ast_data_name, compressed_ast_stats_name)

    output_path = os.path.join(OUTPUT_DIR, f"{name}+ast+cast")

    logging.info(f"Saving dataset to {output_path}")
    save_dataset(output_path, dataset_with_ast_with_cast, 'hf')

    logging.info("Processing complete!")

    return output_path


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    for name in NAMES:
        process_ast_datasets(name)
        logging.info("Dataset expanded successfully")
