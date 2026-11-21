#!/usr/bin/env python3
"""
Analyse GEPA-optimised CRUXEval results broken down by the three data splits
used during prompt optimisation:

  train  (sample_0   – sample_399)  : 400 examples used as GEPA fitness corpus
  val    (sample_400 – sample_499)  : 100 examples used for GEPA candidate selection
  holdout(sample_500 – sample_799)  : 300 examples never seen during optimisation

The scored_results.json files are already computed for the full 800 examples;
this script just filters them per split and reports accuracy.
"""

import json
import os

# ── Paths ──────────────────────────────────────────────────────────────────────

SCORED = {
    "input": os.path.join(
        "cruxeval_results",
        "input_few_shot_gepa_optimised_raw",
        "think", "raw", "llama31-raw", "gepa_cruxeval_input",
        "scored_results.json",
    ),
    "output": os.path.join(
        "cruxeval_results",
        "output_few_shot_gepa_optimised_raw",
        "think", "raw", "llama31-raw", "gepa_cruxeval_output",
        "scored_results.json",
    ),
}

TRAIN_SIZE = 400
VAL_SIZE   = 100   # indices 400-499
# holdout    = 500-799  (300 examples)

SPLITS = {
    "train   (0–399,   n=400)": range(0,   TRAIN_SIZE),
    "val     (400–499, n=100)": range(TRAIN_SIZE, TRAIN_SIZE + VAL_SIZE),
    "holdout (500–799, n=300)": range(TRAIN_SIZE + VAL_SIZE, 800),
    "full    (0–799,   n=800)": range(0, 800),
}


# ── Helpers ────────────────────────────────────────────────────────────────────

def accuracy(scored_gen: dict, ids: set[str]) -> tuple[int, int, float]:
    relevant = {k: v for k, v in scored_gen.items() if k in ids}
    total   = len(relevant)
    correct = sum(1 for v in relevant.values() if v and v[0])
    pct     = correct / total * 100 if total else float("nan")
    return correct, total, pct


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    print(f"\n{'':=<72}")
    print("  GEPA CRUXEval — per-split accuracy")
    print(f"{'':=<72}\n")

    for task in ("input", "output"):
        path = SCORED[task]
        if not os.path.exists(path):
            print(f"[{task}] scored_results.json not found: {path}\n")
            continue

        with open(path) as f:
            data = json.load(f)

        raw_scored = data.get("raw_scored_generations", {})
        print(f"  Task: {task}_free  ({len(raw_scored)} samples loaded)\n")
        print(f"  {'Split':<35}  {'Correct':>7}  {'Total':>5}  {'%':>7}")
        print(f"  {'-'*35}  {'-'*7}  {'-'*5}  {'-'*7}")

        for label, idx_range in SPLITS.items():
            ids = {f"sample_{i}" for i in idx_range}
            correct, total, pct = accuracy(raw_scored, ids)
            marker = "  ← holdout (unbiased)" if "holdout" in label else ""
            print(f"  {label:<35}  {correct:>7}  {total:>5}  {pct:>6.2f}%{marker}")

        print()

    print(f"{'':=<72}")
    print(
        "\nInterpretation:\n"
        "  train / val accuracy may be inflated because the GEPA prompt was\n"
        "  selected to maximise accuracy on those exact examples.\n"
        "  The holdout split (500–799) was never seen during optimisation\n"
        "  and gives an unbiased estimate of prompt generalisation.\n"
    )


if __name__ == "__main__":
    main()
