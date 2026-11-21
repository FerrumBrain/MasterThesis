import json

PATH = "/Users/Timur.Kudashev/PycharmProjects/LLaMA-Factory/data/codeforces/supposedly_final_v1/self_repair_merged_successful_train+ast+cast+clean_sharegpt_v3_none_nothink_ascii.json"

with open(PATH) as f:
    data = json.load(f)

print(f"{len(data)} samples  —  {PATH}")
