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
    
    if not os.path.exists(train_path) or not os.path.exists(val_path):
        print(f"Error: Dataset paths do not exist.\nTrain: {train_path}\nVal: {val_path}")
        return

    print(f"Loading local datasets...")

    ds_train = load_from_disk(train_path)
    ds_val = load_from_disk(val_path)

    print(f"Loaded train: {len(ds_train)} samples")
    print(f"Loaded val: {len(ds_val)} samples")
    
    # 3. Iterate and check for triple quotes
    print("Filtering rows without triple quotes (''' or \"\"\") in original_source...")
    
    def has_no_triple_quotes(sample):
        source_code = sample.get('original_source')
        if not source_code:
            return True # Or False? If it's missing, maybe we keep it or skip it. Let's keep it.
        return "'''" not in source_code and '"""' not in source_code

    ds_train_filtered = ds_train.filter(has_no_triple_quotes)
    ds_val_filtered = ds_val.filter(has_no_triple_quotes)
    
    print(f"Filtered train: {len(ds_train_filtered)} samples (removed {len(ds_train) - len(ds_train_filtered)})")
    print(f"Filtered val: {len(ds_val_filtered)} samples (removed {len(ds_val) - len(ds_val_filtered)})")

    # 4. Save the filtered datasets
    output_train_path = "data/codeforces/raw/no_triple_quotes_train"
    output_val_path = "data/codeforces/raw/no_triple_quotes_val"
    os.makedirs(os.path.dirname(output_train_path), exist_ok=True)

    print(f"Saving filtered train dataset to {output_train_path}...")
    ds_train_filtered.save_to_disk(output_train_path)
    print(f"Saving filtered val dataset to {output_val_path}...")
    ds_val_filtered.save_to_disk(output_val_path)
    print("Done.")

if __name__ == "__main__":
    main()
