"""
Re-normalize the `source` column of a preprocessed Codeforces dataset.

Steps:
  1. Load the preprocessed dataset (result of codeforces_preprocessing).
  2. Load original submissions from open-r1/codeforces-submissions.
  3. Join on submission_id to recover the original source code.
  4. Re-apply comment removal + blank-line collapsing.
  5. Re-apply code-format normalization (if requested).
  6. Store the original source as `original_source` column.
  7. Save the updated dataset.

Usage:
    python -m src.data_processing.renormalize_source
"""

import ast
import io
import tokenize

from datasets import load_dataset, load_from_disk

from src.data_processing.normalize_code_format import CodeFormat, normalize_code

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

INPUT_PATH = "/Users/Timur.Kudashev/PycharmProjects/MasterThesis/data/codeforces/raw/10_tested__limit_symbols_top_level_train_rating_based"
OUTPUT_PATH = "/Users/Timur.Kudashev/PycharmProjects/MasterThesis/data/codeforces/raw/10_tested__limit_symbols_top_level_train_rating_based_renorm"
NORMALIZE_FORMAT = None  # Set to None to skip format normalization
SUBMISSIONS_DATASET = "open-r1/codeforces-submissions"


# ---------------------------------------------------------------------------
# Comment / docstring removal  (same logic as codeforces_preprocessing.ipynb)
# ---------------------------------------------------------------------------

def remove_comments_and_normalize(source: str) -> str:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return source

    docstring_ranges = []

    def collect_docstring(node):
        if not hasattr(node, "body") or not node.body:
            return
        for i in range(len(node.body)):
            first = node.body[i]
            if (
                isinstance(first, ast.Expr)
                and isinstance(first.value, ast.Constant)
                and isinstance(first.value.value, str)
            ):
                docstring_ranges.append(
                    (
                        first.lineno,
                        first.col_offset,
                        first.end_lineno,
                        first.end_col_offset,
                    )
                )
            else:
                break

    collect_docstring(tree)

    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            collect_docstring(n)

    def is_docstring(tok):
        for sl, sc, el, ec in docstring_ranges:
            if tok.start >= (sl, sc) and tok.end <= (el, ec):
                return True
        return False

    tokens = []
    reader = io.StringIO(source).readline

    for tok in tokenize.generate_tokens(reader):
        if tok.type == tokenize.COMMENT:
            continue
        if tok.type == tokenize.STRING and is_docstring(tok):
            continue
        tokens.append(tok)

    out = tokenize.untokenize(tokens)

    # Normalize blank lines: collapse multiple → one
    lines = out.splitlines()
    result = []
    blank = False

    for line in lines:
        line = line.rstrip().rstrip(";")
        if line.strip() == "":
            if not blank:
                result.append("")
                blank = True
        else:
            result.append(line)
            blank = False

    return "\n".join(result).strip()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def renormalize_dataset():
    print(f"Loading preprocessed dataset from {INPUT_PATH} …")
    ds = load_from_disk(INPUT_PATH)

    print(f"Loading original submissions from {SUBMISSIONS_DATASET} …")
    submissions = load_dataset(SUBMISSIONS_DATASET, "default", split="train")

    # Build lookup: submission_id → original source
    print("Building submission_id → original source lookup …")
    # Only keep submission_ids present in our dataset for memory efficiency
    needed_ids = set(ds["submission_id"])
    original_source_map = {}
    for row in submissions:
        sid = row["submission_id"]
        if sid in needed_ids:
            original_source_map[sid] = row["source"]
            if len(original_source_map) == len(needed_ids):
                break

    print(f"Matched {len(original_source_map)}/{len(needed_ids)} submissions")

    # Add original_source column, re-apply normalization
    target_format = CodeFormat(NORMALIZE_FORMAT) if NORMALIZE_FORMAT else None

    def process(example):
        orig = original_source_map.get(example["submission_id"], example["source"])
        example["original_source"] = orig
        normalized = remove_comments_and_normalize(orig)
        if target_format is not None:
            normalized = normalize_code(normalized, target_format)
        example["source"] = normalized
        return example

    print("Re-normalizing …")
    ds = ds.map(process)

    print(f"Saving to {OUTPUT_PATH} …")
    ds.save_to_disk(OUTPUT_PATH)
    print("Done.")


if __name__ == "__main__":
    renormalize_dataset()
