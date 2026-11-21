"""
Prepend "<think>\n\n</think>\n\n" to every assistant message in a ShareGPT JSON dataset.
Produces a new file with the same name suffixed with "_qwen3".
"""

import json
import os
import sys

THINK_PREFIX = "<think>\n\n</think>\n\n"

INPUT_PATHS = [
    "data/codeforces/sharegpt_v2/self_repair_successful_test_sharegpt_v3_none_nothink.json",
    "data/codeforces/sharegpt_v2/self_repair_merged_successful_train+ast+cast_ascii_sharegpt_v3_cast_nothink.json",
    "data/codeforces/sharegpt_v2/self_repair_merged_successful_train+ast+cast+runtime_ascii_sharegpt_v3_runtime_nothink.json",
    "data/codeforces/sharegpt_v2/self_repair_merged_successful_train+ast+cast+runtime_ascii_sharegpt_v3_runtime_vars_nothink.json",
]


def convert(path: str) -> str:
    with open(path) as f:
        data = json.load(f)

    for sample in data:
        for msg in sample.get("conversations", []):
            if msg.get("from") == "assistant":
                msg["value"] = THINK_PREFIX + msg["value"]

    stem, ext = os.path.splitext(path)
    out_path = stem + "_qwen3" + ext
    with open(out_path, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    return out_path


if __name__ == "__main__":
    paths = sys.argv[1:] or INPUT_PATHS
    for p in paths:
        out = convert(p)
        print(f"{p}\n  → {out}")
