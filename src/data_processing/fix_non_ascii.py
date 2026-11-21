"""
Process all ShareGPT JSON files in a directory to replace non-ASCII characters.

For each *.json file in INPUT_DIR:
  - Replaces known non-ASCII characters with ASCII equivalents in every
    conversation field (system + all turns); any unmapped chars are stripped.
  - Writes <filename>_ascii.json into OUTPUT_DIR
    (INPUT_DIR with an "_ascii" suffix appended to the directory name).

Usage (from repo root):
    uv run python -m src.data_processing.fix_non_ascii
"""

import json
import logging
from pathlib import Path

from src.utils import replace_non_ascii

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
log = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────────────────────

INPUT_DIR = Path("data/codeforces/sharegpt")


# ── Helpers ───────────────────────────────────────────────────────────────────

def _clean_sample(sample: dict) -> tuple[dict, bool]:
    """Return (cleaned_sample, was_changed)."""
    changed = False
    new = dict(sample)

    if "system" in new and isinstance(new["system"], str):
        cleaned = replace_non_ascii(new["system"])
        if cleaned != new["system"]:
            new["system"] = cleaned
            changed = True

    new_convs = []
    for turn in new.get("conversations", []):
        t = dict(turn)
        if "value" in t and isinstance(t["value"], str):
            cleaned = replace_non_ascii(t["value"])
            if cleaned != t["value"]:
                t["value"] = cleaned
                changed = True
        new_convs.append(t)
    new["conversations"] = new_convs

    return new, changed


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    output_dir = INPUT_DIR.parent / (INPUT_DIR.name + "_ascii")
    output_dir.mkdir(parents=True, exist_ok=True)

    json_files = sorted(INPUT_DIR.glob("*.json"))
    if not json_files:
        log.warning(f"No JSON files found in {INPUT_DIR}")
        return

    log.info(f"Input:  {INPUT_DIR}  ({len(json_files)} files)")
    log.info(f"Output: {output_dir}")

    for src in json_files:
        dst = output_dir / (src.stem + "_ascii" + src.suffix)

        with open(src) as f:
            data = json.load(f)

        cleaned_data = []
        n_changed = 0
        for sample in data:
            cleaned, changed = _clean_sample(sample)
            cleaned_data.append(cleaned)
            if changed:
                n_changed += 1

        with open(dst, "w", encoding="ascii") as f:
            json.dump(cleaned_data, f, indent=2, ensure_ascii=True)

        log.info(f"  {src.name} → {dst.name}  ({n_changed}/{len(data)} samples modified)")

    log.info("Done.")


if __name__ == "__main__":
    main()
