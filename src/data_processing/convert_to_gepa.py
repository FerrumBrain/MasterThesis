"""Convert non-GEPA ShareGPT JSON files to GEPA format.

For each file in data/codeforces/sharegpt/non_gepa/:
  - Extracts the problem statement from the existing user turn
    (strips the trailing modality instruction starting with "\\n\\nNow ")
  - Applies the GEPA system prompt + user prompt for the corresponding modality
  - Preserves the assistant answer unchanged
  - Writes the result to data/codeforces/sharegpt/gepa/

Run from repo root:
    python -m src.data_processing.convert_to_gepa
"""

import json
import re
from pathlib import Path

import yaml

NON_GEPA_DIR = Path("data/codeforces/sharegpt/non_gepa")
OUT_DIR = Path("data/codeforces/sharegpt/gepa")
PROMPTS_DIR = Path("prompts/codeforces/codeforces")

# Map from filename modality tag → GEPA prompt YAML filename suffix
# Keys are substrings that appear in the non_gepa filename modality part.
# Order matters: more specific patterns first.
MODALITY_MAP = [
    # runtime compressed variants (must come before plain "runtime")
    ("runtime_combined",        "RUNTIME_COMBINED"),
    ("runtime_loops",           "RUNTIME_LOOPS"),
    ("runtime_saturated",       "RUNTIME_SATURATED"),
    ("runtime_truncated",       "RUNTIME_TRUNCATED"),
    ("runtime_vars",            "RUNTIME_VARS"),
    ("runtime",                 "RUNTIME"),
    # CFG multi-step variants (most specific first)
    ("cfg_levels_struct_full",  "CFG_LEVELS_STRUCT_FULL"),
    ("cfg_struct_full",         "CFG_STRUCT_FULL"),
    ("cfg_levels_struct",       "CFG_LEVELS_STRUCT_FULL"),   # alias
    ("cfg_struct",              "CFG_STRUCT"),
    ("cfg_levels",              "CFG_LEVELS"),
    ("cfg",                     "CFG"),
    # AST / CAST
    ("cast_toon",               "CAST"),  # toon variant uses same answer format
    ("ast_toon",                "AST"),
    ("cast",                    "CAST"),
    ("ast",                     "AST"),
    # no context
    ("none",                    "NONE"),
]


def detect_modality(filename: str) -> str | None:
    """Return the GEPA modality key for a given non_gepa filename."""
    name = filename.lower()
    # Strip dataset prefix and file extension; keep the modality portion
    # filename pattern: ..._sharegpt_v3_<modality_tag>_<think|nothink|two_step|...>_ascii.json
    match = re.search(r"_sharegpt_v3_(.+?)_(think|nothink|two_step|three_step|ascii)", name)
    if match:
        tag = match.group(1)
    else:
        tag = name  # fallback: search in full name

    for key, modality in MODALITY_MAP:
        if key in tag:
            return modality
    return None


def strip_modality_instruction(user_value: str) -> str:
    """Remove the trailing modality instruction from the user turn.

    The user turn ends with '\\n\\nNow solve ...' — we strip that suffix
    so the returned string is the bare problem statement.
    """
    # Split on the first "\n\nNow " occurrence from the right
    idx = user_value.rfind("\n\nNow ")
    if idx != -1:
        return user_value[:idx]
    return user_value


def load_gepa_prompt(modality: str) -> dict:
    path = PROMPTS_DIR / f"prompt_GEPA_{modality}_reasoning.yaml"
    with open(path) as f:
        return yaml.safe_load(f)


def convert_entry(entry: dict, prompt: dict) -> dict:
    """Convert a single non-GEPA ShareGPT entry to GEPA format.

    Only the first user turn is replaced with the GEPA-formatted prompt.
    All subsequent turns (assistant reply, intermediate user/assistant turns
    for two-step and three-step formats) are preserved unchanged.
    """
    convs = entry["conversations"]
    user_value = convs[0]["value"]

    problem_statement = strip_modality_instruction(user_value)
    new_user = prompt["user_prompt"].format(problem_statement=problem_statement)

    new_convs = [{**convs[0], "value": new_user}] + list(convs[1:])

    return {
        "system": prompt["system_prompt"].rstrip("\n"),
        "conversations": new_convs,
    }


def convert_file(src: Path, dst: Path, modality: str) -> int:
    """Convert one non_gepa file. Returns number of entries converted."""
    prompt = load_gepa_prompt(modality)

    with open(src) as f:
        data = json.load(f)

    converted = [convert_entry(entry, prompt) for entry in data]

    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "w") as f:
        json.dump(converted, f, ensure_ascii=False, indent=2)

    return len(converted)


def main() -> None:
    files = sorted(NON_GEPA_DIR.glob("*.json"))
    if not files:
        print(f"No JSON files found in {NON_GEPA_DIR}")
        return

    total = 0
    skipped = 0
    for src in files:
        modality = detect_modality(src.name)
        if modality is None:
            print(f"  SKIP (unknown modality): {src.name}")
            skipped += 1
            continue

        # Build output filename: replace non_gepa path with gepa path,
        # insert "gepa_" before the modality tag in the filename
        dst_name = src.name.replace("_sharegpt_v3_", "_sharegpt_v3_gepa_", 1)
        dst = OUT_DIR / dst_name

        if dst.exists():
            print(f"  EXISTS (skipping): {dst.name}")
            continue

        n = convert_file(src, dst, modality)
        total += n
        print(f"  {src.name}  →  {dst.name}  [{n} entries, modality={modality}]")

    print(f"\nDone — converted {total} entries across {len(files) - skipped} files "
          f"({skipped} skipped).")


if __name__ == "__main__":
    main()
