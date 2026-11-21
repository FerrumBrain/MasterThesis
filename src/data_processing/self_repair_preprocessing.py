"""
Convert data/codeforces/self_repair/trajectories.jsonl into a single HuggingFace dataset.

Joins each trajectory with open-r1/codeforces verifiable train to recover full
problem metadata. Schema matches cots_py_decontaminated_train_tested, with three
extra columns: turns, num_turns, final_passed.

`source` is set to the Python code extracted from the last turn's assistant response.

Quality filters (applied per turn's extracted code):
  - No triple-quoted strings (''' or \"\"\")
  - Syntactically valid Python (ast.parse)

Output (data/codeforces/raw/):
  self_repair_successful/
"""

import ast
import json
import os

from datasets import Dataset, load_dataset, load_from_disk
from tqdm import tqdm

from src.utils import extract_last_python_code_block

# ── Config ────────────────────────────────────────────────────────────────────

INPUT_JSONL = "data/codeforces/self_repair_merged/trajectories.jsonl"
OUTPUT_BASE = "data/codeforces/raw"
SPLIT = "train"
ONLY_SUCCESSFUL = True   # keep only trajectories where final_passed=True

RATING_BUCKETS = [
    ("800-999",   800,  999),
    ("1000-1199", 1000, 1199),
    ("1200-1399", 1200, 1399),
    ("1400-1599", 1400, 1599),
    ("1600-1799", 1600, 1799),
    ("1800-1999", 1800, 1999),
    ("2000-2199", 2000, 2199),
    ("2200-2399", 2200, 2399),
    ("2400-2599", 2400, 2599),
    ("2600-2799", 2600, 2799),
    ("2800-2999", 2800, 2999),
    ("3000-3199", 3000, 3199),
    ("3200-3399", 3200, 3399),
]


# ── Helpers ───────────────────────────────────────────────────────────────────

def _rating_bucket(rating):
    if rating is None:
        return "unrated"
    if rating >= 3400:
        return "3400+"
    for label, low, high in RATING_BUCKETS:
        if low <= rating <= high:
            return label
    return "<800" if rating < 800 else "other"


def passes_quality_filters(trajectory: dict) -> bool:
    """Return False if any turn's extracted code fails quality checks."""
    turn = trajectory["turns"][-1]
    code = extract_last_python_code_block(turn["assistant"])
    if code is None:
        return False
    if "'''" in code or '"""' in code:
        return False
    try:
        ast.parse(code)
    except SyntaxError:
        return False
    return True


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    # Load verifiable metadata
    print("Loading open-r1/codeforces verifiable train...")
    verifiable = load_dataset("open-r1/codeforces", "verifiable", split=SPLIT)
    print(f"Loaded {len(verifiable)} verifiable problems")

    # Build lookup: problem_id -> problem row
    verifiable_index: dict[str, dict] = {}
    for row in verifiable:
        pid = str(row["id"])
        verifiable_index[pid] = row
        for alias in (row.get("aliases") or []):
            verifiable_index[str(alias)] = row

    # Load trajectories
    print(f"\nLoading {INPUT_JSONL}...")
    trajectories = []
    with open(INPUT_JSONL) as f:
        for line in f:
            trajectories.append(json.loads(line))
    print(f"Loaded {len(trajectories)} trajectories")

    if ONLY_SUCCESSFUL:
        trajectories = [t for t in trajectories if t["final_passed"]]
        print(f"After keeping only successful: {len(trajectories)}")

    # Quality filter
    filtered = [t for t in tqdm(trajectories, desc="Quality filtering") if passes_quality_filters(t)]
    print(f"After quality filters: {len(filtered)}  (dropped {len(trajectories) - len(filtered)})")

    # Drop trajectories with no verifiable metadata
    no_meta = sum(1 for t in filtered if t["problem_id"] not in verifiable_index)
    filtered = [t for t in filtered if t["problem_id"] in verifiable_index]
    print(f"After verifiable join: {len(filtered)}  (dropped {no_meta} with no metadata)")

    rows = []
    for t in filtered:
        problem = verifiable_index[t["problem_id"]]
        rating = problem.get("rating")

        last_response = t["turns"][-1]["assistant"]
        source = extract_last_python_code_block(last_response) or ""

        rows.append({
            # ── verifiable problem fields ──────────────────────────────
            "id":                  problem.get("id"),
            "aliases":             problem.get("aliases") or [],
            "contest_id":          problem.get("contest_id"),
            "contest_name":        problem.get("contest_name"),
            "contest_type":        problem.get("contest_type"),
            "contest_start":       problem.get("contest_start"),
            "contest_start_year":  problem.get("contest_start_year"),
            "index":               problem.get("index"),
            "time_limit":          problem.get("time_limit"),
            "memory_limit":        problem.get("memory_limit"),
            "title":               problem.get("title"),
            "description":         problem.get("description"),
            "input_format":        problem.get("input_format"),
            "output_format":       problem.get("output_format"),
            "interaction_format":  problem.get("interaction_format"),
            "note":                problem.get("note"),
            "examples":            problem.get("examples") or [],
            "editorial":           problem.get("editorial"),
            "tags":                problem.get("tags") or [],
            "official_tests":      problem.get("official_tests") or [],
            "generated_checker":   problem.get("generated_checker"),
            "generated_tests":     problem.get("generated_tests"),
            "testset_size":        problem.get("testset_size"),
            "input_mode":          problem.get("input_mode"),
            # ── derived ───────────────────────────────────────────────
            "source":              source,
            "original_source":     source,
            "problem_id":          t["problem_id"],
            "rating":              rating,
            "rating_bucket":       _rating_bucket(rating),
            "local_memory_limit":  max(300.0, float(problem.get("memory_limit") or 256)),
            "submission_id":       None,
            "programmingLanguage": "Python 3",
            "verdict":             "OK",
            # ── self-repair specific ───────────────────────────────────
            "final_passed":        t["final_passed"],
            "num_turns":           len(t["turns"]),
            "turns":               t["turns"],
        })

    ds = Dataset.from_list(rows)
    print(f"\nDataset size: {len(ds)}")

    suffix = "successful" if ONLY_SUCCESSFUL else "all"
    out_path = os.path.join(OUTPUT_BASE, f"self_repair_merged_{suffix}_{SPLIT}")

    ds.save_to_disk(out_path)
    print(f"Saved → {out_path}")
    print(f"Schema:\n{ds}")


if __name__ == "__main__":
    main()
