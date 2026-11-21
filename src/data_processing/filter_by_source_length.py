
import os
import json
import shutil
import pyarrow as pa
from datasets import Dataset, load_from_disk

# Constants
MIN_LEN = 250
MAX_LEN = 5000
INPUT_DIR = "data/codeforces/raw"
OUTPUT_DIR = "data/codeforces/raw"
DATASETS_TO_FILTER = ["no_triple_quotes_train", "no_triple_quotes_val"]

def filter_dataset(name, min_len, max_len, input_dir, output_root):
    input_path = os.path.join(input_dir, name)
    if not os.path.exists(input_path):
        print(f"Dataset {name} not found at {input_path}")
        return

    print(f"Loading {name}...")
    ds = load_from_disk(input_path)
    print(f"Original {name} size: {len(ds)}")

    # 3. Filter by 'source' length
    filtered_ds = ds.filter(lambda x: min_len <= len(x['source']) <= max_len)
    print(f"Filtered {name} size: {len(filtered_ds)}")

    # 4. Save to new location
    output_name = f"{name}_{min_len}_{max_len}"
    output_path = os.path.join(output_root, output_name)
    
    if os.path.exists(output_path):
        print(f"Removing existing directory {output_path}")
        shutil.rmtree(output_path)
        
    os.makedirs(output_root, exist_ok=True)
    filtered_ds.save_to_disk(output_path)
    print(f"Saved {name} to {output_path}")

def main():
    for name in DATASETS_TO_FILTER:
        filter_dataset(name, MIN_LEN, MAX_LEN, INPUT_DIR, OUTPUT_DIR)

if __name__ == "__main__":
    main()
