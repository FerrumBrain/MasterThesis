"""Runner: generate all two-step ShareGPT datasets for all modalities."""
import sys
sys.path.insert(0, ".")

import src.data_processing.convert_to_sharegpt_two_step as m

AST_CAST_NAMES = [
    "self_repair_merged_successful_train+ast+cast+clean",
    "self_repair_successful_test+ast+cast+clean",
]
RUNTIME_NAMES = [
    "self_repair_merged_successful_train+ast+cast+runtime+compressed+clean",
    "self_repair_successful_test+ast+cast+runtime+compressed+clean",
]

runs = [
    ("AST",               AST_CAST_NAMES),
    ("CAST",              AST_CAST_NAMES),
    ("RUNTIME",           RUNTIME_NAMES),
    ("RUNTIME_VARS",      RUNTIME_NAMES),
    ("RUNTIME_TRUNCATED", RUNTIME_NAMES),
    ("RUNTIME_LOOPS",     RUNTIME_NAMES),
    ("RUNTIME_SATURATED", RUNTIME_NAMES),
    ("RUNTIME_COMBINED",  RUNTIME_NAMES),
]

for reasoning_type, names in runs:
    print(f"\n{'='*60}")
    print(f"=== {reasoning_type} ===")
    print(f"{'='*60}")
    m.REASONING_TYPE = reasoning_type
    m.NAMES = names
    for name in names:
        m.convert(name)
