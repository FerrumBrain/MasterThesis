"""
Merge original self-repair trajectories with hint-augmented re-runs.

Strategy:
  - Solved problems from the original are kept as-is.
  - Unsolved problems are replaced by the hint trajectory (solved or not).
  - Problems missing from the hint file stay as their original trajectory.

Output: data/codeforces/self_repair_merged/trajectories.jsonl
"""

import json
import logging
import os

ORIGINAL_JSONL = os.path.join(os.getcwd(), "data", "codeforces", "self_repair", "trajectories.jsonl")
HINT_JSONL     = os.path.join(os.getcwd(), "data", "codeforces", "self_repair_hint", "trajectories.jsonl")
OUTPUT_DIR     = os.path.join(os.getcwd(), "data", "codeforces", "self_repair_merged")
OUTPUT_JSONL   = os.path.join(OUTPUT_DIR, "trajectories.jsonl")


def load_jsonl(path: str) -> list[dict]:
    entries = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError:
                logging.warning("Skipping malformed line in %s", path)
    return entries


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    logging.info("Loading original trajectories from %s", ORIGINAL_JSONL)
    original = load_jsonl(ORIGINAL_JSONL)

    logging.info("Loading hint trajectories from %s", HINT_JSONL)
    hint_by_pid = {e["problem_id"]: e for e in load_jsonl(HINT_JSONL)}

    logging.info("Original: %d  |  Hint: %d", len(original), len(hint_by_pid))

    merged = []
    replaced = solved_by_hint = 0

    for entry in original:
        pid = entry["problem_id"]
        if entry["final_passed"]:
            merged.append(entry)
        elif pid in hint_by_pid:
            merged.append(hint_by_pid[pid])
            replaced += 1
            if hint_by_pid[pid]["final_passed"]:
                solved_by_hint += 1
        else:
            merged.append(entry)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(OUTPUT_JSONL, "w") as f:
        for entry in merged:
            f.write(json.dumps(entry) + "\n")

    total_solved = sum(1 for e in merged if e["final_passed"])
    logging.info(
        "Merged %d trajectories → %s",
        len(merged), OUTPUT_JSONL,
    )
    logging.info(
        "Replaced %d unsolved with hint trajectories (%d newly solved by hint)",
        replaced, solved_by_hint,
    )
    logging.info(
        "Total solved: %d / %d (%.1f%%)",
        total_solved, len(merged), 100 * total_solved / len(merged) if merged else 0,
    )


if __name__ == "__main__":
    main()
