import os

import datasets
import logging

from tqdm import tqdm

from src.context_providers.ast_provider import ASTContextProvider
from configs.ast_config.ast_config import ASTConfig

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

def add_ast_info(dataset, ast_provider, ast_data_name, ast_stats_name):
    ast_data_list = []
    ast_stats_list = []

    for sample in tqdm(dataset, desc="Processing samples"):
        (ast_data_json, ast_stats_json) = ast_provider.extract_ast_from_code(sample["source"])
        ast_data_list.append(ast_data_json)
        ast_stats_list.append(ast_stats_json)

    dataset = dataset.add_column(ast_data_name, ast_data_list)
    dataset = dataset.add_column(ast_stats_name, ast_stats_list)

    return dataset

def process_ast_datasets(output_dir, name, dataset_path, ast_provider, ast_data_name, ast_stats_name):
    logging.info(f"Processing dataset from {dataset_path}")
    dataset = datasets.load_from_disk(dataset_path)

    dataset_with_ast = add_ast_info(dataset, ast_provider, ast_data_name, ast_stats_name)

    output_path = os.path.join(output_dir, name)

    logging.info(f"Saving dataset to {output_path}")
    dataset_with_ast.save_to_disk(output_path)

    logging.info("Processing complete!")

    return output_path

if __name__ == "__main__":
    OUTPUT_DIR = "data/codeforces/processed/"
    ast_config_path = "configs/ast_config/ast_config.yaml"
    base_dataset_path = "data/codeforces/processed/full+ast/"
    base_config_path = "configs/config.yaml"
    ast_data_name = "compressed_ast_data"
    ast_stats_name = "compressed_ast_stats"

    logging.basicConfig(level=logging.INFO)

    logging.info("Starting AST expansion process")

    logging.info(f"Loading configuration from {ast_config_path}")
    config = ASTConfig(base_config_path, ast_config_path)

    ast_provider = ASTContextProvider(config)

    logging.info("Starting dataset processing")
    process_ast_datasets(OUTPUT_DIR, "full+ast+cast", base_dataset_path, ast_provider, ast_data_name, ast_stats_name)
    logging.info("Dataset expanded successfully")
