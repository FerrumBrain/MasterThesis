"""
Given train and val datasets produced by codeforces_preprocessing,
produce subsets with at most N solutions per problem.
"""

from datasets import load_from_disk

from src.utils import save_dataset


DATA_ROOT = "/Users/Timur.Kudashev/PycharmProjects/MasterThesis/data/codeforces/raw"
TRAIN_PATH = f"{DATA_ROOT}/10_tested__limit_symbols_top_level_train_rating_based_renorm_cleared"

N = 5

TRAIN_OUT = f"{DATA_ROOT}/{N}_tested__limit_symbols_top_level_train_rating_based_renorm_cleared"
FORMAT = "hf"


def limit_solutions(dataset, max_solutions_per_problem):
    """Keep at most `max_solutions_per_problem` solutions for each problem_id."""
    counts = {}
    keep_indices = []
    for idx, problem_id in enumerate(dataset["problem_id"]):
        counts[problem_id] = counts.get(problem_id, 0) + 1
        if counts[problem_id] <= max_solutions_per_problem:
            keep_indices.append(idx)
    return dataset.select(keep_indices)


def main():
    print(f"Loading train dataset from {TRAIN_PATH} …")
    train_ds = load_from_disk(TRAIN_PATH)
    print(f"  → {len(train_ds)} rows")

    print(f"Filtering to at most {N} solutions per problem …")
    train_filtered = limit_solutions(train_ds, N)
    print(f"Train: {len(train_ds)} → {len(train_filtered)} rows")

    save_dataset(TRAIN_OUT, train_filtered, FORMAT)
    print(f"Saved train → {TRAIN_OUT}")


if __name__ == "__main__":
    main()
