"""
Filter a processed HF dataset (with runtime_data / runtime_vars_data columns) by
token length of the runtime trace.

Samples where the runtime trace exceeds MAX_TOKENS are dropped.

Usage: set NAMES and MAX_TOKENS below, then run from the repo root:
    python src/data_processing/filter_by_runtime_length.py
"""

import os
import shutil
import json
import logging
import numpy as np
import tiktoken

from datasets import load_from_disk

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
INPUT_DIR = "data/codeforces/processed"
OUTPUT_DIR = "data/codeforces/processed"

NAMES = [
    "self_repair_merged_successful_train+ast+cast+runtime",
    "self_repair_successful_test+ast+cast+runtime",
]

# Column to filter on. Options:
#   "runtime_data"      – full line-by-line trace (longest, most informative)
#   "runtime_vars_data" – function-boundary variable summary (much shorter)
FILTER_COLUMN = "runtime_data"

# Samples whose trace exceeds this many tokens are dropped.
MAX_TOKENS = 25_000

# Tokeniser: cl100k_base (GPT-4 / tiktoken) is a good approximation for
# Qwen2.5's tokeniser; swap to "o200k_base" for an even closer match.
_ENC = tiktoken.get_encoding("cl100k_base")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def count_tokens(text: str) -> int:
    """Count BPE tokens in text using tiktoken."""
    return len(_ENC.encode(text))


def print_stats(name: str, token_counts: list[int]) -> None:
    arr = np.array(token_counts)
    pcts = [50, 75, 90, 95, 99]
    pct_vals = np.percentile(arr, pcts)
    print(f"\n  {name}:")
    print(f"    n={len(arr)}, mean={arr.mean():.0f}, "
          f"min={arr.min()}, max={arr.max()}")
    for p, v in zip(pcts, pct_vals):
        print(f"    p{p:2d} = {v:,.0f} tokens")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def filter_dataset(name: str) -> None:
    input_path = os.path.join(INPUT_DIR, name)
    if not os.path.exists(input_path):
        logging.error(f"Dataset not found: {input_path}")
        return

    logging.info(f"Loading {name} …")
    ds = load_from_disk(input_path)
    n_before = len(ds)
    logging.info(f"  {n_before} samples")

    if FILTER_COLUMN not in ds.column_names:
        logging.error(f"Column '{FILTER_COLUMN}' not in dataset. "
                      f"Available: {ds.column_names}")
        return

    # ---- compute token counts ----
    logging.info(f"  Computing token counts for '{FILTER_COLUMN}' …")
    token_counts = [count_tokens(row[FILTER_COLUMN] or "") for row in ds]

    print_stats("Before filtering", token_counts)

    # ---- filter ----
    keep_mask = [c <= MAX_TOKENS for c in token_counts]
    n_keep = sum(keep_mask)
    n_drop = n_before - n_keep
    logging.info(f"  Keeping {n_keep}/{n_before} samples "
                 f"(dropped {n_drop} = {100*n_drop/n_before:.1f}% "
                 f"with >{MAX_TOKENS} tokens)")

    ds_filtered = ds.filter(lambda _, idx: keep_mask[idx], with_indices=True)

    kept_counts = [c for c, k in zip(token_counts, keep_mask) if k]
    print_stats("After filtering", kept_counts)

    # ---- also print runtime_vars stats if present ----
    if "runtime_vars_data" in ds.column_names and FILTER_COLUMN != "runtime_vars_data":
        vars_counts = [count_tokens(row["runtime_vars_data"] or "") for row in ds]
        print_stats("runtime_vars (unfiltered, for reference)", vars_counts)

    # ---- save ----
    suffix = f"_rt_max{MAX_TOKENS // 1000}k"
    output_name = name + suffix
    output_path = os.path.join(OUTPUT_DIR, output_name)

    if os.path.exists(output_path):
        logging.info(f"  Removing existing {output_path}")
        shutil.rmtree(output_path)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    ds_filtered.save_to_disk(output_path)
    logging.info(f"  Saved to {output_path}")

    # ---- write a small JSON summary ----
    summary = {
        "source_dataset": name,
        "filter_column": FILTER_COLUMN,
        "max_tokens": MAX_TOKENS,
        "n_before": n_before,
        "n_after": n_keep,
        "n_dropped": n_drop,
        "drop_pct": round(100 * n_drop / n_before, 2),
        "token_percentiles_before": {
            f"p{p}": int(np.percentile(token_counts, p))
            for p in [50, 75, 90, 95, 99]
        },
        "token_percentiles_after": {
            f"p{p}": int(np.percentile(kept_counts, p))
            for p in [50, 75, 90, 95, 99]
        },
    }
    summary_path = output_path + "_filter_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    logging.info(f"  Summary written to {summary_path}")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    for name in NAMES:
        filter_dataset(name)
