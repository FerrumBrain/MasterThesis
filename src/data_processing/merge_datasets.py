"""
Merge two HuggingFace datasets (saved with save_to_disk) into one and save to disk.
"""

from datasets import load_from_disk, concatenate_datasets

INPUT_PATHS = [
    "/Users/Timur.Kudashev/PycharmProjects/MasterThesis/src/data_processing/data/codeforces/self_repair/train",
    "/Users/Timur.Kudashev/PycharmProjects/MasterThesis/src/data_processing/data/codeforces/self_repair/val"
]
OUTPUT_PATH = "data/codeforces/raw/merged_train"

if __name__ == "__main__":
    datasets = []
    for path in INPUT_PATHS:
        ds = load_from_disk(path)
        print(f"Loaded {len(ds):,} samples from {path}  columns: {ds.column_names}")
        datasets.append(ds)

    merged = concatenate_datasets(datasets)
    print(f"\nMerged: {len(merged):,} samples")

    merged.save_to_disk(OUTPUT_PATH)
    print(f"Saved → {OUTPUT_PATH}")
