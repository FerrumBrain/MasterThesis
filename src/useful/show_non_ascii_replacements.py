"""
For each symbol in _NON_ASCII_REPLACEMENTS, find a real example from the dataset
and print a short context window showing the symbol and its replacement.
"""

from datasets import load_dataset

from src.utils import _NON_ASCII_REPLACEMENTS, replace_non_ascii

CONTEXT_CHARS = 60   # chars to show on each side of the symbol

# Fields that contain problem text
TEXT_FIELDS = ["description", "input_format", "output_format", "note"]


def find_example(char: str, rows) -> str | None:
    """Return a short context string containing char, or None if not found."""
    for row in rows:
        text = " ".join(str(row.get(f) or "") for f in TEXT_FIELDS)
        idx = text.find(char)
        if idx != -1:
            start = max(0, idx - CONTEXT_CHARS)
            end   = min(len(text), idx + len(char) + CONTEXT_CHARS)
            return text[start:end].replace("\n", " ")
    return None


def main():
    print("Loading open-r1/codeforces verifiable train...")
    ds = load_dataset("open-r1/codeforces", "verifiable", split="train")
    rows = list(ds)
    print(f"Loaded {len(rows)} problems\n")
    print(f"{'char':>6}  {'U+':>6}  {'replacement':12}  context")
    print("-" * 110)

    for char, replacement in _NON_ASCII_REPLACEMENTS.items():
        snippet = find_example(char, rows)
        if snippet is None:
            context_before = "(not found in dataset)"
            context_after  = ""
        else:
            idx = snippet.find(char)
            context_before = repr(snippet[:idx] + char + snippet[idx + len(char):])
            replaced       = replace_non_ascii(snippet)
            context_after  = repr(replaced)

        display = repr(char) if char.strip() else f"U+{ord(char):04X}"
        print(f"{display:>8}  U+{ord(char):04X}  {repr(replacement):12}")
        if snippet:
            print(f"  before: {context_before}")
            print(f"  after:  {context_after}")
        else:
            print(f"  (not found in dataset)")
        print()


if __name__ == "__main__":
    main()
