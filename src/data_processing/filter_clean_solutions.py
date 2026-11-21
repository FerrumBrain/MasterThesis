"""
Filters Codeforces solution datasets to remove:
  - sys.stdin usage (non-standard I/O)
  - open(0) / __import__ / exec (unusual patterns)
  - Obfuscated/golfed code (semicolons as statement separators,
    operator-heavy code detected via alphabetic character ratio,
    suspiciously long lines)
Then keeps only the shortest solution per problem_id.

Outputs named <input_name>_clean saved to the same raw directory.
"""
import re
import os
import shutil

import pandas as pd
from datasets import Dataset, load_from_disk

# ── Config ──────────────────────────────────────────────────────────────────
INPUT_DIR = "data/codeforces/raw"
OUTPUT_DIR = "data/codeforces/raw"
DATASETS = [
    "no_triple_quotes_train",
    "no_triple_quotes_val",
]

# Obfuscation thresholds (tuned on actual data — see comments)
ALPHA_RATIO_MIN = 0.52   # fraction of non-whitespace chars that are alphabetic;
                          # readable code sits around 0.60-0.80, golfed ~0.49
MAX_LINE_LENGTH = 200     # lines longer than this are usually compressed literals


# ── Filters ─────────────────────────────────────────────────────────────────

def _has_semicolons(source: str) -> bool:
    """True if any non-comment, non-empty line contains a semicolon.
    Semicolons are used as statement separators in golfed code (a=1;b=2;c=3).
    Simple string-literal removal avoids false positives on e.g. SQL strings.
    """
    for line in source.split("\n"):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        cleaned = re.sub(r'(["\']).*?\1', "", stripped)
        if ";" in cleaned:
            return True
    return False


def _alpha_ratio(source: str) -> float:
    """Fraction of non-whitespace characters that are alphabetic.
    Golfed code packs many operators/punctuation into each line, pushing
    this ratio below ~0.52. Normal competitive-programming code sits ≥0.60.
    """
    non_ws = sum(1 for c in source if not c.isspace())
    if non_ws == 0:
        return 1.0
    alpha = sum(1 for c in source if c.isalpha())
    return alpha / non_ws


def _max_line_length(source: str) -> int:
    lines = source.split("\n")
    return max((len(l) for l in lines), default=0)


def is_clean(source: str) -> tuple[bool, str | None]:
    """Returns (True, None) if the solution passes all filters,
    or (False, reason) if it should be removed."""
    # Non-standard / unusual I/O
    if "sys.stdin" in source:
        return False, "sys.stdin"
    if "open(0)" in source:
        return False, "open(0)"
    if "__import__(" in source:
        return False, "__import__"
    if "exec(" in source:
        return False, "exec"

    # Golfed / obfuscated patterns
    if _has_semicolons(source):
        return False, "semicolons"
    if _alpha_ratio(source) < ALPHA_RATIO_MIN:
        return False, "alpha_ratio"
    if _max_line_length(source) > MAX_LINE_LENGTH:
        return False, "long_line"

    return True, None


# ── Pipeline ─────────────────────────────────────────────────────────────────

def process(name: str) -> None:
    input_path = os.path.join(INPUT_DIR, name)
    output_path = os.path.join(OUTPUT_DIR, f"{name}_clean")

    print(f"\n{'='*60}")
    print(f"Processing: {name}")
    print(f"{'='*60}")

    ds = load_from_disk(input_path)
    print(f"Loaded {len(ds):,} samples")

    # ── Step 1: filter bad solutions ─────────────────────────────────────────
    reasons: dict[str, int] = {}
    keep_mask: list[bool] = []

    for source in ds["source"]:
        ok, reason = is_clean(source)
        keep_mask.append(ok)
        if not ok:
            reasons[reason] = reasons.get(reason, 0) + 1

    ds_clean = ds.select([i for i, keep in enumerate(keep_mask) if keep])

    removed = len(ds) - len(ds_clean)
    print(f"\nAfter quality filter: {len(ds_clean):,} remain  ({removed:,} removed, {100*removed/len(ds):.1f}%)")
    print("Removed by criterion:")
    for reason, count in sorted(reasons.items(), key=lambda x: -x[1]):
        print(f"  {reason:20s}: {count:5,}")

    # ── Step 2: keep shortest solution per problem_id ─────────────────────────
    df = ds_clean.to_pandas()
    df["_source_len"] = df["source"].str.len()
    df_sorted = df.sort_values(["problem_id", "_source_len"])
    df_dedup = df_sorted.drop_duplicates(subset="problem_id", keep="first")
    df_dedup = df_dedup.drop(columns=["_source_len"])

    n_problems = df_dedup["problem_id"].nunique()
    print(f"\nAfter dedup (shortest per problem): {len(df_dedup):,} samples ({n_problems:,} unique problems)")

    # ── Step 3: save ─────────────────────────────────────────────────────────
    if os.path.exists(output_path):
        print(f"Removing existing {output_path}")
        shutil.rmtree(output_path)

    final_ds = Dataset.from_pandas(df_dedup, preserve_index=False)
    final_ds.save_to_disk(output_path)
    print(f"Saved to {output_path}")


if __name__ == "__main__":
    for name in DATASETS:
        process(name)
