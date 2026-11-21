"""
Collect successful rollout solutions → HuggingFace dataset.

One solution per problem is kept (shortest successful model_completion that
passes quality filters). Problem metadata is merged from open-r1/codeforces
verifiable train:
  - primary   : dataset_index (0-based row index into verifiable train)
  - fallback  : problem title extracted from the HumanMessage block

Output schema matches data/codeforces/raw/self_repair_merged_successful_train.
"""

import ast
import json
import os
import re

from datasets import Dataset, load_dataset
from tqdm import tqdm

from src.utils import remove_comments

# ── Config ────────────────────────────────────────────────────────────────────

INPUT_JSONL = "codeforces_rollouts_qwen3_8b_temp0.6_rollouts.jsonl"
OUTPUT_PATH = "data/codeforces/raw/rollout_successful_train"

# ── Helpers ───────────────────────────────────────────────────────────────────

_HUMAN_RE = re.compile(r"HumanMessage:\s*(.*?)(?=\nAIMessage:|\Z)", re.DOTALL)
_TITLE_RE = re.compile(r"#\s*Problem:\s*\n\s*(.+)", re.IGNORECASE)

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


def _rating_bucket(rating):
    if rating is None:
        return "unrated"
    if rating >= 3400:
        return "3400+"
    for label, low, high in RATING_BUCKETS:
        if low <= rating <= high:
            return label
    return "<800" if rating < 800 else "other"


def extract_user_prompt(full_prompt: str) -> str:
    m = _HUMAN_RE.search(full_prompt)
    return m.group(1).strip() if m else full_prompt.strip()


def extract_title_from_prompt(user_prompt: str) -> str:
    """Return the problem title line from the HumanMessage block."""
    m = _TITLE_RE.search(user_prompt)
    return m.group(1).strip() if m else ""


def passes_quality_filters(code: str) -> bool:
    if "'''" in code or '"""' in code:
        return False
    try:
        ast.parse(code)
    except SyntaxError:
        return False
    return True


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("Loading open-r1/codeforces verifiable train...")
    verifiable = load_dataset("open-r1/codeforces", "verifiable", split="train")
    print(f"Loaded {len(verifiable)} verifiable problems")

    # Index 1: direct position (dataset_index is 0-based)
    idx_by_pos: dict[int, dict] = {i: row for i, row in enumerate(verifiable)}

    # Index 2: normalised title → row (fallback)
    idx_by_title: dict[str, dict] = {}
    for row in verifiable:
        title = (row.get("title") or "").strip().lower()
        if title:
            idx_by_title[title] = row

    print(f"\nReading {INPUT_JSONL} ...")
    total = 0
    skipped_unsolved = 0
    skipped_quality  = 0
    best_per_problem: dict[int, dict] = {}  # dataset_index -> best rollout row

    with open(INPUT_JSONL) as f:
        for line in f:
            row = json.loads(line)
            total += 1

            if str(row.get("problem_solved", "")) != "True":
                skipped_unsolved += 1
                continue

            code = remove_comments(row["model_completion"].strip())
            if not passes_quality_filters(code):
                skipped_quality += 1
                continue

            idx = int(row["dataset_index"])
            # keep the shortest valid solution per problem (compare after comment removal)
            prev = best_per_problem.get(idx)
            if prev is None or len(code) < len(prev["_clean_code"]):
                best_per_problem[idx] = {**row, "_clean_code": code}

    print(f"Total rows        : {total:,}")
    print(f"  Unsolved        : {skipped_unsolved:,}")
    print(f"  Quality-filtered: {skipped_quality:,}")
    print(f"Unique problems   : {len(best_per_problem):,}")

    rows = []
    no_meta = 0
    fallback_used = 0

    for idx, row in tqdm(best_per_problem.items(), desc="Merging metadata"):
        # Primary lookup: direct positional index
        problem = idx_by_pos.get(idx)

        # Fallback: match on title extracted from the HumanMessage
        if problem is None:
            user_p = extract_user_prompt(row["full_prompt"])
            title  = extract_title_from_prompt(user_p).lower()
            problem = idx_by_title.get(title)
            if problem is not None:
                fallback_used += 1

        if problem is None:
            no_meta += 1
            continue

        code   = row["_clean_code"]
        rating = problem.get("rating")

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
            "source":              code,
            "original_source":     code,
            "problem_id":          str(problem.get("id") or ""),
            "rating":              rating,
            "rating_bucket":       _rating_bucket(rating),
            "local_memory_limit":  max(300.0, float(problem.get("memory_limit") or 256)),
            "submission_id":       None,
            "programmingLanguage": "Python 3",
            "verdict":             "OK",
            "final_passed":        True,
            "num_turns":           1,
            "turns":               [],
        })

    print(f"\nWith metadata   : {len(rows):,}")
    print(f"  Fallback used : {fallback_used:,}")
    print(f"  No match      : {no_meta:,}")

    ds = Dataset.from_list(rows)
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    ds.save_to_disk(OUTPUT_PATH)
    print(f"\nSaved → {OUTPUT_PATH}")
    print(f"Schema:\n{ds}")


if __name__ == "__main__":
    main()
