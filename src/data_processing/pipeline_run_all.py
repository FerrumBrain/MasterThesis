"""
Full dataset pipeline:

  1. raw → expand_with_ast  → *+ast+cast
  2. *+ast+cast → expand_with_runtime → *+ast+cast+runtime
  3. *+ast+cast+runtime → compress_runtime_data → *+ast+cast+runtime+compressed
  4. each +* dataset → convert_to_sharegpt_v3 (all 10 reasoning types) → sharegpt/*.json
  5. replace non-ASCII in all conversation fields → final/*.json

Usage (from repo root):
    uv run python src/data_processing/pipeline_run_all.py
"""

from __future__ import annotations

import json
import logging
import os
import shutil

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
)
log = logging.getLogger(__name__)

# ── Constants ────────────────────────────────────────────────────────────────

BASE_NAMES = [
    "self_repair_merged_successful_train",
    "self_repair_successful_test",
]

SHAREGPT_DIR = "data/codeforces/sharegpt"
FINAL_DIR = "data/codeforces/final"

# (suffix of the source dataset, list of reasoning types to produce from it)
REASONING_GROUPS: list[tuple[str, list[str]]] = [
    ("+ast+cast",                  ["NONE", "NL", "AST", "CAST"]),
    ("+ast+cast+runtime",          ["RUNTIME", "RUNTIME_VARS"]),
    ("+ast+cast+runtime+compressed", ["RUNTIME_TRUNCATED", "RUNTIME_LOOPS",
                                      "RUNTIME_SATURATED", "RUNTIME_COMBINED"]),
]

ADD_NO_THINK = True   # append /no_think to every user prompt


# ── Step helpers ─────────────────────────────────────────────────────────────

def step_ast(base_names: list[str]) -> None:
    log.info("=" * 60)
    log.info("STEP 1 — Expand with AST + CAST")
    log.info("=" * 60)
    from src.data_processing.expand_with_ast import process_ast_datasets
    for name in base_names:
        out = f"data/codeforces/processed/{name}+ast+cast"
        if os.path.exists(out):
            log.info(f"  {out}  already exists — skipping")
            continue
        log.info(f"  Processing {name} …")
        process_ast_datasets(name)


def step_runtime(base_names: list[str]) -> None:
    log.info("=" * 60)
    log.info("STEP 2 — Expand with Runtime traces")
    log.info("=" * 60)
    from src.data_processing.expand_with_runtime import process_runtime_datasets
    for name in base_names:
        src_name = f"{name}+ast+cast"
        out = f"data/codeforces/processed/{src_name}+runtime"
        if os.path.exists(out):
            log.info(f"  {out}  already exists — skipping")
            continue
        log.info(f"  Processing {src_name} …")
        process_runtime_datasets(src_name)


def step_compress(base_names: list[str]) -> None:
    log.info("=" * 60)
    log.info("STEP 3 — Compress runtime data")
    log.info("=" * 60)
    from src.data_processing.compress_runtime_data import compress_dataset
    for name in base_names:
        src_name = f"{name}+ast+cast+runtime"
        out = f"data/codeforces/processed/{src_name}+compressed"
        if os.path.exists(out):
            log.info(f"  {out}  already exists — skipping")
            continue
        log.info(f"  Compressing {src_name} …")
        compress_dataset(src_name)


def step_sharegpt(base_names: list[str]) -> None:
    log.info("=" * 60)
    log.info("STEP 4 — Convert to ShareGPT (all reasoning types)")
    log.info("=" * 60)
    import src.data_processing.convert_to_sharegpt_v3 as conv_mod

    os.makedirs(SHAREGPT_DIR, exist_ok=True)

    for suffix, reasoning_types in REASONING_GROUPS:
        for base_name in base_names:
            src_name = base_name + suffix
            for rtype in reasoning_types:
                think_suffix = "no" if ADD_NO_THINK else ""
                out_file = os.path.join(
                    SHAREGPT_DIR,
                    f"{src_name}_sharegpt_v3_{rtype.lower()}_{think_suffix}think.json",
                )
                if os.path.exists(out_file):
                    log.info(f"  {out_file}  already exists — skipping")
                    continue

                log.info(f"  {src_name}  ×  {rtype} …")

                # Patch module globals so convert() picks up the right settings
                conv_mod.REASONING_TYPE = rtype
                conv_mod.ADD_NO_THINK = ADD_NO_THINK
                conv_mod.PROMPT_PATH = (
                    f"prompts/codeforces/codeforces/prompt_{rtype}_reasoning.yaml"
                )
                conv_mod.DATASET_DIR = "data/codeforces/processed/"
                conv_mod.OUTPUT_DIR = SHAREGPT_DIR

                conv_mod.convert(src_name)


def _replace_non_ascii_in_sample(sample: dict) -> dict:
    """Apply replace_non_ascii to every conversation value in a ShareGPT sample."""
    from src.utils import replace_non_ascii

    new_conversations = []
    for turn in sample.get("conversations", []):
        new_turn = dict(turn)
        if "value" in new_turn and isinstance(new_turn["value"], str):
            new_turn["value"] = replace_non_ascii(new_turn["value"])
        new_conversations.append(new_turn)

    new_sample = dict(sample)
    if "system" in new_sample and isinstance(new_sample["system"], str):
        new_sample["system"] = replace_non_ascii(new_sample["system"])
    new_sample["conversations"] = new_conversations
    return new_sample


def step_ascii(base_names: list[str]) -> None:
    log.info("=" * 60)
    log.info("STEP 5 — Remove non-ASCII characters")
    log.info("=" * 60)
    os.makedirs(FINAL_DIR, exist_ok=True)

    for suffix, reasoning_types in REASONING_GROUPS:
        for base_name in base_names:
            src_name = base_name + suffix
            for rtype in reasoning_types:
                think_suffix = "no" if ADD_NO_THINK else ""
                src_file = os.path.join(
                    SHAREGPT_DIR,
                    f"{src_name}_sharegpt_v3_{rtype.lower()}_{think_suffix}think.json",
                )
                out_file = os.path.join(
                    FINAL_DIR,
                    f"{src_name}_sharegpt_v3_{rtype.lower()}_{think_suffix}think.json",
                )

                if not os.path.exists(src_file):
                    log.warning(f"  Source file not found: {src_file}")
                    continue
                if os.path.exists(out_file):
                    log.info(f"  {out_file}  already exists — skipping")
                    continue

                log.info(f"  {os.path.basename(src_file)} …")
                with open(src_file) as f:
                    data = json.load(f)

                cleaned = [_replace_non_ascii_in_sample(s) for s in data]

                with open(out_file, "w", encoding="ascii") as f:
                    json.dump(cleaned, f, indent=2, ensure_ascii=True)

                log.info(f"    {len(cleaned)} samples → {out_file}")


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    step_ast(BASE_NAMES)
    step_runtime(BASE_NAMES)
    step_compress(BASE_NAMES)
    step_sharegpt(BASE_NAMES)
    step_ascii(BASE_NAMES)
    log.info("Pipeline complete.")
