import os
import ast
import re

import pandas as pd
from tqdm import tqdm
from datasets import load_dataset, load_from_disk, concatenate_datasets

def main():
    # 1. Paths to local datasets
    train_path = "data/codeforces/raw/10_tested__limit_symbols_top_level_train_rating_based_renorm_cleared"
    val_path = "data/codeforces/raw/1_tested__limit_symbols_top_level_val_rating_based_renorm"

    # Verify paths
    if not os.path.exists(train_path) or not os.path.exists(val_path):
        # Fallback to absolute paths if relative fail (based on notebook)
        train_path = "/Users/Timur.Kudashev/PycharmProjects/MasterThesis/" + train_path
        val_path = "/Users/Timur.Kudashev/PycharmProjects/MasterThesis/" + val_path
    
    print(f"Loading local datasets...")

    ds_train = load_from_disk(train_path)
    ds_val = load_from_disk(val_path)

    print(f"Loaded train: {len(ds_train)} samples")
    print(f"Loaded val: {len(ds_val)} samples")
    
    # Concatenate
    ds_combined = concatenate_datasets([ds_train, ds_val])
    print(f"Combined dataset: {len(ds_combined)} samples")

    sub_ids = set(ds_combined['submission_id'])

    # Determine join key and source column
    # Based on notebook: join_key is 'submission_id' or 'id'
    # source_col is 'source' or 'solution'
    
    local_cols = ds_combined.column_names

    # 3. Iterate and check for backslash-only lines
    print("Checking for lines consisting only of a backslash (after stripping)...")
    fail_count = 0
    for i, sample in enumerate(ds_combined):
        source_code = sample['source']
        if not source_code:
            continue
            
        orig_has_backslash_only_line = False
        lines = source_code.splitlines()
        for line in lines:
            if line.strip() == "\\":
                orig_has_backslash_only_line = True
                break

        if orig_has_backslash_only_line:
            sub_id = sample['submission_id']
            prob_id = sample['problem_id']
            orig_source = sample['original_source']

            orig_has_backslash_only_line = False
            orig_lines = orig_source.splitlines()
            for line in orig_lines:
                if line.strip() == "\\":
                    orig_has_backslash_only_line = True
                    break

            if orig_has_backslash_only_line:
                print(f"Submission ID: {sub_id}")
                print("\n--- LOCAL SOURCE ---")
                print(source_code)
                print("\n--- ORIGINAL SOURCE ---")
                print(orig_source)
                print("-" * 80)
                continue

            fail_count += 1

            # print("-" * 80)
            # print(f"FOUND BACKSLASH-ONLY LINE (Sample {i})")
            # print(f"Problem ID: {prob_id}")
            # print(f"Submission ID: {sub_id}")
            # print("\n--- LOCAL SOURCE ---")
            # print(source_code)
            # print("\n--- ORIGINAL SOURCE ---")
            # print(orig_source)
            # print("-" * 80)
            # print("\n")

    print(f"Finished checking. Total matches: {fail_count}")

if __name__ == "__main__":
    main()
