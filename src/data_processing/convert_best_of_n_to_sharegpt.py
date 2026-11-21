"""
Convert data/codeforces/best_of_n/results.jsonl to ShareGPT JSON.

Keeps only passed=True rows. One sample per problem (first passing entry,
since generate_best_of_n_data.py already keeps only the first winner).
Writes both a plain version and a qwen3 version (with <think>\n\n</think>\n\n prefix).
"""

import json
import os

from src.utils import replace_non_ascii

INPUT_JSONL  = "src/data_processing/data/codeforces/best_of_n/results.jsonl"
OUTPUT_DIR   = "data/codeforces/sharegpt_v2"
OUTPUT_STEM  = "best_of_n_successful_train_sharegpt_none_nothink"

ADD_NO_THINK  = True
THINK_PREFIX  = "<think>\n\n</think>\n\n"

# Copied from generate_best_of_n_data.py
SYSTEM_PROMPT = """\
You are an expert competitive programmer. You will be given a problem statement, \
test case constraints and example test inputs and outputs. Please provide a complete \
implementation in Python 3 that respects memory and time limits.

Your solution must read all input exclusively using the built-in input() function and write all \
output exclusively using the built-in print() function. Do not use sys.stdin, sys.stdout, file I/O, \
or any other I/O method.
Do not include any debug prints or additional output.
Do not include any comments in the code.

You may reason about the problem before writing the solution. \
Your response must always end with a single code block containing the final solution:
```python
<your code here>
```"""


def has_non_ascii(text: str) -> bool:
    return any(ord(c) > 127 for c in text)


def main():
    print(f"Reading {INPUT_JSONL} ...")
    seen_problems: set[str] = set()
    records = []

    with open(INPUT_JSONL) as f:
        for line in f:
            row = json.loads(line)
            if not row.get("passed"):
                continue
            pid = row["problem_id"]
            if pid in seen_problems:
                continue
            seen_problems.add(pid)

            user_prompt = row["user_prompt"].strip()
            if ADD_NO_THINK:
                user_prompt += " /no_think"
            if has_non_ascii(user_prompt):
                user_prompt = replace_non_ascii(user_prompt)

            assistant = f"```python\n{row['winning_source'].strip()}\n```"

            records.append({
                "system": SYSTEM_PROMPT,
                "conversations": [
                    {"from": "user",      "value": user_prompt},
                    {"from": "assistant", "value": assistant},
                ],
            })

    print(f"Unique solved problems: {len(records):,}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    plain_path = os.path.join(OUTPUT_DIR, f"{OUTPUT_STEM}.json")
    with open(plain_path, "w") as f:
        json.dump(records, f, indent=2, ensure_ascii=True)
    print(f"Saved → {plain_path}")

    qwen3_records = [
        {**r, "conversations": [
            r["conversations"][0],
            {**r["conversations"][1], "value": THINK_PREFIX + r["conversations"][1]["value"]},
        ]}
        for r in records
    ]
    qwen3_path = os.path.join(OUTPUT_DIR, f"{OUTPUT_STEM}_qwen3.json")
    with open(qwen3_path, "w") as f:
        json.dump(qwen3_records, f, indent=2, ensure_ascii=True)
    print(f"Saved → {qwen3_path}")


if __name__ == "__main__":
    main()
