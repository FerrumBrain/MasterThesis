"""
Load train and val datasets produced by codeforces_preprocessing.ipynb,
concatenate them, remove all problems present in the "test" split of
open-r1/codeforces, and save the filtered dataset as train.
"""

from datasets import load_dataset, load_from_disk, concatenate_datasets

from src.utils import save_dataset


DATA_ROOT = "/Users/Timur.Kudashev/PycharmProjects/MasterThesis/data/codeforces/raw"
PREFIX = "10_tested__limit_symbols_top_level"
TRAIN_PATH = f"{DATA_ROOT}/{PREFIX}_train_rating_based_renorm"
VAL_PATH = f"{DATA_ROOT}/{PREFIX}_val_rating_based_renorm"


def main():
    # 1. Load and concatenate
    print("Loading train dataset …")
    train_ds = load_from_disk(TRAIN_PATH)
    print(f"  → {len(train_ds)} rows")

    print("Loading val dataset …")
    val_ds = load_from_disk(VAL_PATH)
    print(f"  → {len(val_ds)} rows")

    combined = val_ds # concatenate_datasets([train_ds, val_ds])
    print(f"Combined: {len(combined)} rows")

    # 2. Load test problem IDs from open-r1/codeforces
    print("Loading open-r1/codeforces test split …")
    cf_test = load_dataset("open-r1/codeforces", "verifiable", split="test")
    test_problem_ids = set(map(str, cf_test["id"]))
    test_problem_aliases = set()
    for row in cf_test:
        if row.get("aliases"):
            for a in row["aliases"]:
                test_problem_aliases.add(str(a))
    excluded_ids = test_problem_ids | test_problem_aliases
    print(f"Excluding {len(excluded_ids)} test problem IDs/aliases")

    # 3. Split into train (not in test) and test (in test)
    train_filtered = combined.filter(lambda x: x["problem_id"] not in excluded_ids)
    test_filtered = combined.filter(lambda x: x["problem_id"] in excluded_ids)
    print(f"Train: {len(train_filtered)} rows, Test: {len(test_filtered)} rows")

    # 4. Save both splits
    train_out = f"{TRAIN_PATH}_cleared"
    # test_out = f"{DATA_ROOT}/{PREFIX}_val"
    # save_dataset(train_out, train_filtered, "hf")
    print(f"Saved train → {train_out}")
    # save_dataset(test_out, test_filtered, "hf")
    # print(f"Saved test  → {test_out}")


if __name__ == "__main__":
    main()
