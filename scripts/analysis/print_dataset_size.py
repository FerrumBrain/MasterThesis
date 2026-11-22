import json

PATH = "data/codeforces/sharegpt/self_repair_merged_successful_train+ast+cast+clean_sharegpt_v3_none_nothink_ascii.json"

with open(PATH) as f:
    data = json.load(f)

print(f"{len(data)} samples  —  {PATH}")
