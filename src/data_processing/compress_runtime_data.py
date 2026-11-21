"""
Apply runtime trace compression strategies to an existing processed HF dataset
(one that already has ``runtime_data`` and ``runtime_vars_data`` columns).

For each strategy a new column is added to the dataset:
    runtime_data_truncated        – step-boundary truncation at MAX_TOKENS
    runtime_data_loops            – loop compression (show 2 first + 2 last iters)
    runtime_data_saturated        – line-saturation truncation (min_seen=2)
    runtime_data_combined         – loops first, then truncation fallback

Statistics are printed so you can compare strategy effectiveness.

Usage: set NAMES and MAX_TOKENS below, run from repo root:
    python src/data_processing/compress_runtime_data.py
"""

from __future__ import annotations

import json
import logging
import os
import shutil
from collections import defaultdict

import numpy as np
from tqdm import tqdm

from src.utils import load_dataset, save_dataset
from src.context_providers.runtime_compressor import (
    truncate_at_step_boundary,
    compress_loops,
    truncate_at_line_saturation,
    compress,
    token_count,
)

# ─── Configuration ────────────────────────────────────────────────────────────
INPUT_DIR = "data/codeforces/processed"
OUTPUT_DIR = "data/codeforces/processed"

NAMES = [
    "self_repair_merged_successful_train+ast+cast+runtime",
    "self_repair_successful_test+ast+cast+runtime",
]

# Token budget for truncation-based strategies.
# Rough breakdown of a 16K-token training sample:
#   problem statement  ~1 500 tokens
#   solution code      ~1 500 tokens
#   system prompt      ~  300 tokens
#   ─────────────────────────────
#   runtime budget     ~12 000 tokens   (use 8 000 to be safe)
MAX_TOKENS = 8_000

SOURCE_COLUMN = "runtime_data"

STRATEGIES: dict[str, callable] = {
    "runtime_data_truncated": lambda t: truncate_at_step_boundary(t, MAX_TOKENS),
    "runtime_data_loops":     lambda t: compress_loops(t, show_first=2, show_last=2),
    "runtime_data_saturated": lambda t: truncate_at_line_saturation(t, min_seen=2),
    "runtime_data_combined":  lambda t: compress(t, max_tokens=MAX_TOKENS),
}


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _pct_stats(counts: list[int]) -> dict:
    arr = np.array(counts)
    return {
        "mean": int(arr.mean()),
        "p50": int(np.percentile(arr, 50)),
        "p75": int(np.percentile(arr, 75)),
        "p90": int(np.percentile(arr, 90)),
        "p95": int(np.percentile(arr, 95)),
        "p99": int(np.percentile(arr, 99)),
        "max": int(arr.max()),
        "n_over_budget": int((arr > MAX_TOKENS).sum()),
        "pct_over_budget": round(100 * (arr > MAX_TOKENS).mean(), 2),
    }


def _print_stats(label: str, stats: dict, n_total: int) -> None:
    print(f"\n  {label}  (n={n_total})")
    print(f"    mean={stats['mean']:,}  p50={stats['p50']:,}  p75={stats['p75']:,}"
          f"  p90={stats['p90']:,}  p95={stats['p95']:,}  p99={stats['p99']:,}"
          f"  max={stats['max']:,}")
    print(f"    over {MAX_TOKENS:,}-token budget: "
          f"{stats['n_over_budget']} ({stats['pct_over_budget']}%)")


# ─── Main ─────────────────────────────────────────────────────────────────────

def compress_dataset(name: str) -> None:
    input_path = os.path.join(INPUT_DIR, name)
    if not os.path.exists(input_path):
        logging.error(f"Dataset not found: {input_path}")
        return

    logging.info(f"Loading {name} …")
    ds = load_dataset(input_path, "hf")
    n = len(ds)
    logging.info(f"  {n} samples")

    if SOURCE_COLUMN not in ds.column_names:
        logging.error(
            f"Column '{SOURCE_COLUMN}' not in dataset. "
            f"Available: {ds.column_names}"
        )
        return

    # ── Baseline stats ────────────────────────────────────────────────────────
    logging.info("  Computing baseline token counts …")
    baseline_counts = [token_count(row[SOURCE_COLUMN] or "") for row in ds]
    baseline_stats = _pct_stats(baseline_counts)
    _print_stats(f"{SOURCE_COLUMN} (original)", baseline_stats, n)

    # ── Apply each strategy ───────────────────────────────────────────────────
    all_stats: dict[str, dict] = {"original": baseline_stats}
    new_columns: dict[str, list[str]] = {}

    for col_name, fn in STRATEGIES.items():
        logging.info(f"  Applying strategy '{col_name}' …")
        compressed = [fn(row[SOURCE_COLUMN] or "") for row in tqdm(ds, desc=col_name)]
        counts = [token_count(c) for c in compressed]
        stats = _pct_stats(counts)
        _print_stats(col_name, stats, n)
        all_stats[col_name] = stats
        new_columns[col_name] = compressed

    # ── Add columns to dataset ────────────────────────────────────────────────
    for col_name, values in new_columns.items():
        if col_name in ds.column_names:
            ds = ds.remove_columns([col_name])
        ds = ds.add_column(col_name, values)

    # ── Save ──────────────────────────────────────────────────────────────────
    output_name = name + "+compressed"
    output_path = os.path.join(OUTPUT_DIR, output_name)
    if os.path.exists(output_path):
        logging.info(f"  Removing existing {output_path}")
        shutil.rmtree(output_path)

    save_dataset(output_path, ds, "hf")
    logging.info(f"  Saved to {output_path}")

    # ── Write summary JSON ────────────────────────────────────────────────────
    summary = {
        "source_dataset": name,
        "source_column": SOURCE_COLUMN,
        "max_tokens_budget": MAX_TOKENS,
        "n_samples": n,
        "strategies": all_stats,
    }
    summary_path = output_path + "_compression_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    logging.info(f"  Summary written to {summary_path}")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    for name in NAMES:
        compress_dataset(name)
