"""
Count Python solutions in the open-r1/codeforces-submissions selected_accepted subset.
"""

import pandas as pd
from collections import Counter

URL = "hf://datasets/open-r1/codeforces-submissions/selected_accepted/train-00000-of-00001.parquet"

print(f"Loading {URL} …")
df = pd.read_parquet(URL)
print(f"Total selected_accepted solutions: {len(df):,}")

lang_counts = Counter(df["programmingLanguage"])
print("\nAll language counts:")
for lang, cnt in lang_counts.most_common():
    print(f"  {lang:<40} {cnt:>8,}")

def is_python(lang: str) -> bool:
    lang = (lang or "").lower()
    return "py" in lang and "3" in lang

python_mask = df["programmingLanguage"].apply(is_python)
python_total = python_mask.sum()

print(f"\nPython (any Py3 variant): {python_total:,} / {len(df):,}  "
      f"({python_total / len(df) * 100:.2f}%)")
