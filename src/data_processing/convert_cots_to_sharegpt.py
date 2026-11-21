"""
Convert open-r1/codeforces-cots (cots_py_decontaminated_train_tested) to ShareGPT format.

Uses the dataset's own `prompt` field as the user message and `generation` as
the assistant answer — no prompt templates involved.

Output files:
  data/codeforces/sharegpt_v2/cots_train_sharegpt.json
  data/codeforces/sharegpt_v2/cots_val_sharegpt.json
"""

import os
import json

from datasets import load_dataset
from tqdm import tqdm

# ── Config ────────────────────────────────────────────────────────────────────

HF_DATASET   = "open-r1/codeforces-cots"
HF_CONFIG    = "solutions_py_decontaminated"
HF_SPLIT     = "train"
OUTPUT_DIR   = "data/codeforces/sharegpt_v2/"

VAL_RATIO  = 0.1   # fraction of data held out for validation
SEED       = 42


# ── Helpers ───────────────────────────────────────────────────────────────────

def to_sharegpt(sample: dict) -> dict:
    """Convert one cots row to a ShareGPT record."""
    # `messages` already contains [{role: user, content: prompt}, ...]
    # but we use prompt/generation directly so no system prompt is needed.
    messages = sample.get("messages") or []
    system_content = next(
        (m["content"] for m in messages if m.get("role") == "system"), None
    )

    return {
        "system": system_content or "",
        "conversations": [
            {"from": "user",      "value": sample["prompt"]},
            {"from": "assistant", "value": sample["generation"]},
        ],
    }


def save_json(records: list[dict], path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)
    print(f"Saved {len(records):,} records → {path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print(f"Loading {HF_DATASET} ({HF_CONFIG}) ...")
    ds = load_dataset(HF_DATASET, HF_CONFIG, split=HF_SPLIT)
    print(f"Loaded {len(ds):,} samples")
    print(f"Columns: {ds.column_names}")

    # Split into train / val
    split = ds.train_test_split(test_size=VAL_RATIO, seed=SEED)
    train_ds = split["train"]
    val_ds   = split["test"]
    print(f"Train: {len(train_ds):,}  Val: {len(val_ds):,}")

    train_records = [to_sharegpt(s) for s in tqdm(train_ds, desc="train")]
    val_records   = [to_sharegpt(s) for s in tqdm(val_ds,   desc="val")]

    save_json(train_records, os.path.join(OUTPUT_DIR, "cots_train_sharegpt.json"))
    save_json(val_records,   os.path.join(OUTPUT_DIR, "cots_val_sharegpt.json"))


if __name__ == "__main__":
    main()
