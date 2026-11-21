"""
Filter final ShareGPT JSON files to samples where the total token count
(system + user + assistant) is < MAX_TOKENS using the Qwen2.5-Coder-7B-Instruct tokenizer.

Output: data/codeforces/filtered/

Usage (from repo root):
    uv run python -m src.data_processing.filter_by_token_length
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from tqdm import tqdm
from transformers import AutoTokenizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
log = logging.getLogger(__name__)

FINAL_DIR = Path("data/codeforces/final")
FILTERED_DIR = Path("data/codeforces/filtered")
MAX_TOKENS = 30_000
TOKENIZER_NAME = "Qwen/Qwen2.5-Coder-7B-Instruct"


def filter_file(tokenizer: AutoTokenizer, src_path: Path, dst_path: Path) -> tuple[int, int]:
    with open(src_path) as f:
        data = json.load(f)

    filtered = []
    for sample in data:
        system = sample.get("system", "")
        convs = sample.get("conversations", [])
        user = convs[0].get("value", "") if convs else ""
        assistant = convs[1].get("value", "") if len(convs) > 1 else ""

        # Concatenate all three parts; add_special_tokens=False to avoid double-counting
        combined = system + "\n" + user + "\n" + assistant
        n_tokens = len(tokenizer.encode(combined, add_special_tokens=False))

        if n_tokens < MAX_TOKENS:
            filtered.append(sample)

    with open(dst_path, "w", encoding="ascii") as f:
        json.dump(filtered, f, indent=2, ensure_ascii=True)

    return len(data), len(filtered)


def main() -> None:
    log.info(f"Loading tokenizer: {TOKENIZER_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)

    FILTERED_DIR.mkdir(parents=True, exist_ok=True)

    json_files = sorted(FINAL_DIR.glob("*.json"))
    log.info(f"Found {len(json_files)} files in {FINAL_DIR}")

    total_before = total_after = 0

    for src_path in tqdm(json_files, desc="Filtering files"):
        dst_path = FILTERED_DIR / src_path.name
        before, after = filter_file(tokenizer, src_path, dst_path)
        removed = before - after
        pct = 100 * removed / before if before else 0
        log.info(f"  {src_path.name}: {before} → {after}  (-{removed}, {pct:.1f}% removed)")
        total_before += before
        total_after += after

    log.info(
        f"\nDone. Total: {total_before} → {total_after} samples "
        f"({total_before - total_after} removed, "
        f"{100 * (total_before - total_after) / total_before:.1f}% filtered)"
    )
    log.info(f"Filtered files written to {FILTERED_DIR}/")


if __name__ == "__main__":
    main()
