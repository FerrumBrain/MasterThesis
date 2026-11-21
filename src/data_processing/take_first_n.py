"""
Take the first N samples from a ShareGPT JSON file and save to a new file.
"""

import json

INPUT_PATH  = "data/codeforces/sharegpt_v2/self_repair_successful_train_ascii_sharegpt_v3_none_nothink.json"
OUTPUT_PATH = "data/codeforces/sharegpt_v2/self_repair_successful_train_ascii_sharegpt_v3_none_nothink_16.json"
N           = 16

if __name__ == "__main__":
    with open(INPUT_PATH) as f:
        data = json.load(f)

    subset = data[:N]

    with open(OUTPUT_PATH, "w") as f:
        json.dump(subset, f, indent=2, ensure_ascii=False)

    print(f"Saved {len(subset)} / {len(data)} samples → {OUTPUT_PATH}")
