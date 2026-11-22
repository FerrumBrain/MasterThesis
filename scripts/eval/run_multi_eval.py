#!/usr/bin/env python3
"""
Multi-run Codeforces evaluation (5 independent runs per checkpoint).

Deploys each model, runs run_codeforces_eval.py N_RUNS times with separate
output dirs (run_1 … run_N), then tears down the deployment.  Existing
completed runs are automatically skipped (resume-safe).

After all runs finish, prints mean ± std solve rate for each model.

Usage:
    uv run python run_multi_eval.py              # evaluate all MODELS
    uv run python run_multi_eval.py --raw-only   # raw LLaMA baseline only
    uv run python run_multi_eval.py --lora-only  # LoRA checkpoints only
    uv run python run_multi_eval.py <model> ...  # specific LoRA paths
"""

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed  # noqa: F401
from dataclasses import dataclass, field
from dotenv import load_dotenv

MODEL_PREFIX = os.getenv("THESIS_MODEL_PREFIX", "")

load_dotenv()
ENV = os.environ.copy()

# ── Global config ──────────────────────────────────────────────────────────────
N_RUNS          = 5
MAX_CONCURRENT  = 4       # simultaneous model deployments
POLL_INTERVAL   = 30      # seconds between litellm readiness checks
MAX_WAIT_MINUTES = 600
S3_PREFIX = os.getenv("THESIS_S3_PREFIX", "")
NAMESPACE = "mtl"
# ──────────────────────────────────────────────────────────────────────────────


# ── Reasoning-type / abbreviation map (longer keys first) ─────────────────────
_REASONING_MAP = [
    ("runtime_combined",       "RUNTIME_COMBINED",       "rc"),
    ("runtime_saturated",      "RUNTIME_SATURATED",      "rs"),
    ("runtime_truncated",      "RUNTIME_TRUNCATED",      "rtr"),
    ("runtime_loops",          "RUNTIME_LOOPS",          "rl"),
    ("runtime_vars",           "RUNTIME_VARS",           "rv"),
    ("runtime",                "RUNTIME",                "rt"),
    ("cfg_levels_struct_full", "CFG_LEVELS_STRUCT_FULL", "clsf"),
    ("cfg_struct_full",        "CFG_STRUCT_FULL",        "csf"),
    ("cfg_levels",             "CFG_LEVELS",             "cl"),
    ("cfg_struct",             "CFG_STRUCT",             "cs"),
    ("cfg",                    "CFG",                    "cfg"),
    ("cast",                   "CAST",                   "cast"),
    ("ast",                    "AST",                    "ast"),
    ("none",                   "NONE",                   "n"),
    ("nl",                     "NL",                     "nl"),
]


# ── Raw model config ───────────────────────────────────────────────────────────
@dataclass
class RawConfig:
    """One evaluation variant of the raw (untuned) LLaMA model."""
    label: str                    # human-readable tag
    model_dir_base: str           # base --model-dir; run index appended as /run_N
    reasoning_type: str
    prompt_path: str | None = None
    add_no_think: bool = False

RAW_HF_PATH     = "meta-llama/Llama-3.1-8B-Instruct"
RAW_SERVED_NAME = f"{MODEL_PREFIX}llama31-raw"

RAW_CONFIGS: list[RawConfig] = [
    RawConfig("raw_none",      "raw/llama31-raw/none",      "NONE"),
    RawConfig("raw_nl",        "raw/llama31-raw/nl",         "NL"),
    RawConfig("raw_gepa_nl",   "raw/llama31-raw/gepa_nl_seed",
              "NL", prompt_path="outputs/gepa_codeforces_llama31-raw_nl_seed.yaml"),
    RawConfig("raw_gepa_none", "raw/llama31-raw/gepa_none_seed",
              "NL", prompt_path="outputs/gepa_codeforces_llama31-raw_none_seed.yaml"),
]


# ── LoRA model list ────────────────────────────────────────────────────────────
# Full hyperparameter sweep from codeforces_analysis.md §2 tables.
# Covers every (modality, epoch, mh) combination that was evaluated.
# Checkpoint numbers per epoch family:
#   AST/CAST:           ep2→454,  ep5→1135, ep7→1589, ep10→2270
#   RUNTIME variants:   ep2→434,  ep5→1085, ep7→1519, ep10→2170
#   CFG variants:       ep2→452,  ep5→1130, ep7→1582, ep10→2260
#   Non-synthetic NONE: ep2→254,  ep3→381
_S = "llama31-8b-lora_sonnet_synthetic_v1_train_ascii"
_N = "llama31-8b-lora"
_E = "llama31-8b-lora_expanded_merged_synthetic_successful_train_ascii_none_nothink_lora"
LORA_MODELS: list[str] = [
    # ── NONE fine-tuned — full hyperparameter sweep ───────────────────────────
    # Rank 16 / alpha 16
    f"{_E}_16_16_lr_1e-5_bs_32_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-456",
    f"{_E}_16_16_lr_1e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1140",
    # Rank 16 / alpha 32
    f"{_E}_16_32_lr_1e-5_bs_32_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-456",
    f"{_E}_16_32_lr_1e-5_bs_32_ep_3_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-684",
    f"{_E}_16_32_lr_1e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1140",
    f"{_E}_16_32_lr_3e-5_bs_32_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-456",
    f"{_E}_16_32_lr_3e-6_bs_32_ep_3_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-684",
    f"{_E}_16_32_lr_3e-6_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1140",
    # Rank 32 / alpha 32
    f"{_E}_32_32_lr_1e-5_bs_32_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-456",
    f"{_E}_32_32_lr_1e-5_bs_32_ep_3_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-684",
    f"{_E}_32_32_lr_1e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1140",
    f"{_E}_32_32_lr_3e-5_bs_32_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-456",   # 22/422  5.21%  ★ best
    f"{_E}_32_32_lr_3e-6_bs_32_ep_3_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-684",
    f"{_E}_32_32_lr_3e-6_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1140",
    # Rank 32 / alpha 64
    f"{_E}_32_64_lr_1e-5_bs_32_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-456",
    f"{_E}_32_64_lr_1e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1140",
    # Rank 64 / alpha 64
    f"{_E}_64_64_lr_1e-5_bs_32_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-456",
    f"{_E}_64_64_lr_1e-5_bs_32_ep_3_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-684",
    f"{_E}_64_64_lr_1e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1140",
    # Rank 64 / alpha 128
    f"{_E}_64_128_lr_1e-5_bs_32_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-456",
    f"{_E}_64_128_lr_1e-5_bs_32_ep_3_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-684",
    f"{_E}_64_128_lr_1e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1140",

    # ── AST think ─────────────────────────────────────────────────────────────
    f"{_S}_ast_think_lora_32_32_lr_3e-5_bs_32_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-454",   # 10/422  2.37%
    f"{_S}_ast_think_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1135",  # 11/422  2.61%
    f"{_S}_ast_think_lora_32_32_lr_3e-5_bs_32_ep_7_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1589",  # 13/422  3.08%  ★
    f"{_S}_ast_think_lora_32_32_lr_3e-5_bs_32_ep_10_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-2270", # 10/422  2.37%

    # ── AST two-step ──────────────────────────────────────────────────────────
    f"{_S}_ast_two_step_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1135",        # 10/422  2.37%
    f"{_S}_ast_two_step_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98_mh/checkpoint-1135",     #  6/422  1.42%
    f"{_S}_ast_two_step_lora_32_32_lr_3e-5_bs_32_ep_7_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1589",        # 12/422  2.84%  ★
    f"{_S}_ast_two_step_lora_32_32_lr_3e-5_bs_32_ep_10_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-2270",       #  9/422  2.13%

    # ── CAST think ────────────────────────────────────────────────────────────
    f"{_S}_cast_think_lora_32_32_lr_3e-5_bs_32_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-454",   # 10/422  2.37%
    f"{_S}_cast_think_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1135",  # 13/422  3.08%  ★
    f"{_S}_cast_think_lora_32_32_lr_3e-5_bs_32_ep_7_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1589",  #  9/422  2.13%
    f"{_S}_cast_think_lora_32_32_lr_3e-5_bs_32_ep_10_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-2270", # 10/422  2.37%

    # ── CAST two-step ─────────────────────────────────────────────────────────
    f"{_S}_cast_two_step_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1135",       # 15/422  3.55%  ★
    f"{_S}_cast_two_step_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98_mh/checkpoint-1135",    # 11/422  2.61%
    f"{_S}_cast_two_step_lora_32_32_lr_3e-5_bs_32_ep_7_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1589",       # 11/422  2.61%
    f"{_S}_cast_two_step_lora_32_32_lr_3e-5_bs_32_ep_7_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98_mh/checkpoint-1589",    #  7/422  1.66%
    f"{_S}_cast_two_step_lora_32_32_lr_3e-5_bs_32_ep_10_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-2270",      #  8/422  1.90%

    # ── RUNTIME think ─────────────────────────────────────────────────────────
    f"{_S}_runtime_think_lora_32_32_lr_3e-5_bs_32_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-434",   # 13/422  3.08%
    f"{_S}_runtime_think_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1085",  # 16/422  3.79%
    f"{_S}_runtime_think_lora_32_32_lr_3e-5_bs_32_ep_7_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1519",  # 18/422  4.27%  ★
    f"{_S}_runtime_think_lora_32_32_lr_3e-5_bs_32_ep_10_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-2170", # 12/422  2.84%

    # ── RUNTIME_TRUNCATED think ───────────────────────────────────────────────
    f"{_S}_runtime_truncated_think_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1085",  # 16/422  3.79%
    f"{_S}_runtime_truncated_think_lora_32_32_lr_3e-5_bs_32_ep_7_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1519",  # 19/422  4.50%  ★
    f"{_S}_runtime_truncated_think_lora_32_32_lr_3e-5_bs_32_ep_10_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-2170", # 17/422  4.03%

    # ── RUNTIME_TRUNCATED two-step ────────────────────────────────────────────
    f"{_S}_runtime_truncated_two_step_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1085",       # 18/422  4.27%  ★
    f"{_S}_runtime_truncated_two_step_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98_mh/checkpoint-1085",    # 16/422  3.79%
    f"{_S}_runtime_truncated_two_step_lora_32_32_lr_3e-5_bs_32_ep_7_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1519",       # 15/422  3.55%
    f"{_S}_runtime_truncated_two_step_lora_32_32_lr_3e-5_bs_32_ep_10_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-2170",      # 13/422  3.08%

    # ── RUNTIME_SATURATED think ───────────────────────────────────────────────
    f"{_S}_runtime_saturated_think_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1085",  # 17/422  4.03%
    f"{_S}_runtime_saturated_think_lora_32_32_lr_3e-5_bs_32_ep_7_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1519",  # 13/422  3.08%
    f"{_S}_runtime_saturated_think_lora_32_32_lr_3e-5_bs_32_ep_10_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-2170", # 18/422  4.27%  ★

    # ── RUNTIME_SATURATED two-step ────────────────────────────────────────────
    f"{_S}_runtime_saturated_two_step_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1085",       # 21/422  4.98%  ★
    f"{_S}_runtime_saturated_two_step_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98_mh/checkpoint-1085",    # 13/422  3.08%
    f"{_S}_runtime_saturated_two_step_lora_32_32_lr_3e-5_bs_32_ep_7_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1519",       # 18/422  4.27%
    f"{_S}_runtime_saturated_two_step_lora_32_32_lr_3e-5_bs_32_ep_10_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-2170",      # 17/422  4.03%

    # ── RUNTIME_LOOPS think ───────────────────────────────────────────────────
    f"{_S}_runtime_loops_think_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1085",  # 17/422  4.03%  ★
    f"{_S}_runtime_loops_think_lora_32_32_lr_3e-5_bs_32_ep_7_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1519",  # 17/422  4.03%  ★
    f"{_S}_runtime_loops_think_lora_32_32_lr_3e-5_bs_32_ep_10_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-2170", # 11/422  2.61%

    # ── RUNTIME_LOOPS two-step ────────────────────────────────────────────────
    f"{_S}_runtime_loops_two_step_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1085",       # 18/422  4.27%  ★
    f"{_S}_runtime_loops_two_step_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98_mh/checkpoint-1085",    # 18/422  4.27%  ★
    f"{_S}_runtime_loops_two_step_lora_32_32_lr_3e-5_bs_32_ep_7_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1519",       # 16/422  3.79%
    f"{_S}_runtime_loops_two_step_lora_32_32_lr_3e-5_bs_32_ep_10_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-2170",      # 13/422  3.08%

    # ── RUNTIME_VARS think ────────────────────────────────────────────────────
    f"{_S}_runtime_vars_think_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1085",  # 12/422  2.84%  ★
    f"{_S}_runtime_vars_think_lora_32_32_lr_3e-5_bs_32_ep_7_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1519",  #  9/422  2.13%
    f"{_S}_runtime_vars_think_lora_32_32_lr_3e-5_bs_32_ep_10_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-2170", # 10/422  2.37%

    # ── RUNTIME_VARS two-step ─────────────────────────────────────────────────
    f"{_S}_runtime_vars_two_step_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1085",       # 12/422  2.84%
    f"{_S}_runtime_vars_two_step_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98_mh/checkpoint-1085",    # 15/422  3.55%  ★
    f"{_S}_runtime_vars_two_step_lora_32_32_lr_3e-5_bs_32_ep_7_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1519",       #  8/422  1.90%
    f"{_S}_runtime_vars_two_step_lora_32_32_lr_3e-5_bs_32_ep_10_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-2170",      #  8/422  1.90%

    # ── RUNTIME_COMBINED think ────────────────────────────────────────────────
    f"{_S}_runtime_combined_think_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1085",  # 17/422  4.03%  ★
    f"{_S}_runtime_combined_think_lora_32_32_lr_3e-5_bs_32_ep_7_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1519",  # 17/422  4.03%  ★
    f"{_S}_runtime_combined_think_lora_32_32_lr_3e-5_bs_32_ep_10_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-2170", # 11/422  2.61%

    # ── RUNTIME_COMBINED two-step ─────────────────────────────────────────────
    f"{_S}_runtime_combined_two_step_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1085",  # 17/422  4.03%
    f"{_S}_runtime_combined_two_step_lora_32_32_lr_3e-5_bs_32_ep_7_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1519",  # 18/422  4.27%  ★
    f"{_S}_runtime_combined_two_step_lora_32_32_lr_3e-5_bs_32_ep_10_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-2170", # 13/422  3.08%

    # ── CFG think ─────────────────────────────────────────────────────────────
    f"{_S}_cfg_think_lora_32_32_lr_3e-5_bs_32_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-452",   #  9/422  2.13%
    f"{_S}_cfg_think_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1130",  # 14/422  3.32%  ★

    # ── CFG two-step ──────────────────────────────────────────────────────────
    f"{_S}_cfg_two_step_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1130",       #  9/422  2.13%  ★
    f"{_S}_cfg_two_step_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98_mh/checkpoint-1130",    #  8/422  1.90%
    f"{_S}_cfg_two_step_lora_32_32_lr_3e-5_bs_32_ep_7_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1582",       #  7/422  1.66%
    f"{_S}_cfg_two_step_lora_32_32_lr_3e-5_bs_32_ep_10_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-2260",      #  9/422  2.13%

    # ── CFG_STRUCT think ──────────────────────────────────────────────────────
    f"{_S}_cfg_struct_think_lora_32_32_lr_3e-5_bs_32_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-452",   # 16/422  3.79%  ★
    f"{_S}_cfg_struct_think_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1130",  # 14/422  3.32%

    # ── CFG_STRUCT two-step ───────────────────────────────────────────────────
    f"{_S}_cfg_struct_two_step_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1130",       # 12/422  2.84%
    f"{_S}_cfg_struct_two_step_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98_mh/checkpoint-1130",    # 15/422  3.55%  ★
    f"{_S}_cfg_struct_two_step_lora_32_32_lr_3e-5_bs_32_ep_7_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1582",       # 14/422  3.32%
    f"{_S}_cfg_struct_two_step_lora_32_32_lr_3e-5_bs_32_ep_10_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-2260",      # 13/422  3.08%

    # ── CFG_LEVELS think ──────────────────────────────────────────────────────
    f"{_S}_cfg_levels_think_lora_32_32_lr_3e-5_bs_32_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-452",   # 10/422  2.37%
    f"{_S}_cfg_levels_think_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1130",  # 10/422  2.37%

    # ── CFG_LEVELS two-step ───────────────────────────────────────────────────
    f"{_S}_cfg_levels_two_step_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1130",       # 12/422  2.84%
    f"{_S}_cfg_levels_two_step_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98_mh/checkpoint-1130",    #  9/422  2.13%
    f"{_S}_cfg_levels_two_step_lora_32_32_lr_3e-5_bs_32_ep_7_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1582",       # 13/422  3.08%  ★
    f"{_S}_cfg_levels_two_step_lora_32_32_lr_3e-5_bs_32_ep_10_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-2260",      # 12/422  2.84%

    # ── CFG_STRUCT_FULL think ─────────────────────────────────────────────────
    f"{_S}_cfg_struct_full_think_lora_32_32_lr_3e-5_bs_32_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-452",   # 11/422  2.61%  ★
    f"{_S}_cfg_struct_full_think_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1130",  # 10/422  2.37%

    # ── CFG_STRUCT_FULL two-step ──────────────────────────────────────────────
    f"{_S}_cfg_struct_full_two_step_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1130",       # 12/422  2.84%
    f"{_S}_cfg_struct_full_two_step_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98_mh/checkpoint-1130",    # 14/422  3.32%  ★
    f"{_S}_cfg_struct_full_two_step_lora_32_32_lr_3e-5_bs_32_ep_7_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1582",       #  8/422  1.90%
    f"{_S}_cfg_struct_full_two_step_lora_32_32_lr_3e-5_bs_32_ep_10_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-2260",      # 10/422  2.37%

    # ── CFG_STRUCT_FULL three-step ────────────────────────────────────────────
    f"{_S}_cfg_struct_full_three_step_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1130",       #  9/422  2.13%
    f"{_S}_cfg_struct_full_three_step_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98_mh/checkpoint-1130",    # 11/422  2.61%  ★
    f"{_S}_cfg_struct_full_three_step_lora_32_32_lr_3e-5_bs_32_ep_7_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1582",       #  8/422  1.90%
    f"{_S}_cfg_struct_full_three_step_lora_32_32_lr_3e-5_bs_32_ep_10_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-2260",      #  8/422  1.90%

    # ── CFG_LEVELS_STRUCT_FULL think ──────────────────────────────────────────
    f"{_S}_cfg_levels_struct_full_think_lora_32_32_lr_3e-5_bs_32_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-452",   #  9/422  2.13%  ★
    f"{_S}_cfg_levels_struct_full_think_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1130",  #  9/422  2.13%

    # ── CFG_LEVELS_STRUCT_FULL two-step ───────────────────────────────────────
    f"{_S}_cfg_levels_struct_full_two_step_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1130",       # 10/422  2.37%
    f"{_S}_cfg_levels_struct_full_two_step_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98_mh/checkpoint-1130",    # 12/422  2.84%  ★
    f"{_S}_cfg_levels_struct_full_two_step_lora_32_32_lr_3e-5_bs_32_ep_7_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1582",       # 11/422  2.61%
    f"{_S}_cfg_levels_struct_full_two_step_lora_32_32_lr_3e-5_bs_32_ep_10_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-2260",      #  8/422  1.90%

    # ── CFG_LEVELS_STRUCT_FULL three-step ─────────────────────────────────────
    f"{_S}_cfg_levels_struct_full_three_step_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1130",  # 10/422  2.37%
    f"{_S}_cfg_levels_struct_full_three_step_lora_32_32_lr_3e-5_bs_32_ep_7_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-1582",  # 10/422  2.37%
    f"{_S}_cfg_levels_struct_full_three_step_lora_32_32_lr_3e-5_bs_32_ep_10_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-2260", # 11/422  2.61%  ★

    # ── Non-synthetic NONE (raw Codeforces submissions, hyperparameter sweep) ─
    f"{_N}_codeforces_nonsynthetic_train_none_nothink_lora_32_32_lr_3e-5_bs_32_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-254",  # 17/422
    f"{_N}_codeforces_nonsynthetic_train_none_nothink_lora_32_32_lr_3e-5_bs_32_ep_3_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-381",  # 15/422
    f"{_N}_codeforces_nonsynthetic_train_none_nothink_lora_32_32_lr_1e-5_bs_32_ep_3_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-381",  # 17/422
    f"{_N}_codeforces_nonsynthetic_train_none_nothink_lora_16_32_lr_1e-5_bs_32_ep_3_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/checkpoint-381",  # 17/422
]
# ──────────────────────────────────────────────────────────────────────────────


# ── Utilities (same as run_batch_eval.py) ─────────────────────────────────────

def parse_model_name(full_name: str) -> dict:
    parts = full_name.rsplit("/", 1)
    name_part  = parts[0]
    checkpoint = parts[1] if len(parts) == 2 else ""

    reasoning_key = reasoning_type = abbrev = None
    add_no_think  = False
    for key, rt, ab in _REASONING_MAP:
        if f"_{key}_no_think_" in name_part or f"_{key}_nothink_" in name_part:
            reasoning_key, reasoning_type, abbrev = key, rt, ab
            add_no_think = True
            break
        if f"_{key}_think_" in name_part:
            reasoning_key, reasoning_type, abbrev = key, rt, ab
            break
        if f"_{key}_two_step_" in name_part or f"_{key}_three_step_" in name_part:
            reasoning_key, reasoning_type, abbrev = key, rt, ab

    if reasoning_type is None:
        raise ValueError(f"Cannot determine reasoning type from: {name_part!r}")

    base_model_m = re.match(r"^([\w\-\.]+)-lora_", name_part)
    base_model = base_model_m.group(1) if base_model_m else name_part.split("_")[0]

    lora_m = re.search(r"_lora_(\d+)_(\d+)_", name_part)
    rank  = lora_m.group(1) if lora_m else "?"
    alpha = lora_m.group(2) if lora_m else "?"

    lr_m = re.search(r"_lr_([^_]+)_", name_part)
    lr = lr_m.group(1) if lr_m else "?"

    ep_m = re.search(r"_ep_(\d+)", name_part)
    ep = ep_m.group(1) if ep_m else "?"

    two_step     = "_two_step_"   in name_part
    three_step   = "_three_step_" in name_part
    mask_history = "_mh" in name_part or bool(re.search(r"_mh_", name_part))

    return dict(
        name_part=name_part, checkpoint=checkpoint,
        reasoning_key=reasoning_key, reasoning_type=reasoning_type, abbrev=abbrev,
        add_no_think=add_no_think, rank=rank, alpha=alpha, lr=lr, ep=ep,
        two_step=two_step, three_step=three_step, mask_history=mask_history,
        base_model=base_model,
    )


def build_served_model_name(parsed: dict) -> str:
    name = (
        f"{MODEL_PREFIX}l-{parsed['abbrev']}"
        f"_rank_{parsed['rank']}_a_{parsed['alpha']}"
        f"_lr_{parsed['lr']}_ep_{parsed['ep']}"
    )
    if parsed["three_step"]:
        name += "_3s"
    elif parsed["two_step"]:
        name += "_2s"
    if parsed["mask_history"]:
        name += "_mh"
    return name


def _run(cmd: list[str], **kwargs) -> subprocess.CompletedProcess:
    print(f"  $ {' '.join(cmd)}")
    kwargs.setdefault("env", ENV)
    return subprocess.run(cmd, **kwargs)


def deploy(model_path: str, served_model_name: str) -> None:
    _run([
        "inference-deployment", "create", "--",
        "--config-path", "configs/code_modeling",
        "--config-name", "example-10min",
        f"namespace={NAMESPACE}",
        f"model.served_model_name={served_model_name}",
        f"model.model_path={model_path}",
        "autoscaler.idle_seconds=6000",
    ], check=True)


def wait_for_litellm(served_model_name: str) -> bool:
    deadline = time.time() + MAX_WAIT_MINUTES * 60
    while time.time() < deadline:
        result = _run(
            ["inference-deployment", "list", "-n", NAMESPACE, "--check-litellm"],
            capture_output=True, text=True,
        )
        for line in result.stdout.splitlines():
            if served_model_name in line and "litellm: ok" in line:
                return True
        print(f"    [{served_model_name}] not ready yet, retrying in {POLL_INTERVAL}s…")
        time.sleep(POLL_INTERVAL)
    return False


def delete_deployment(served_model_name: str) -> None:
    proc = subprocess.Popen(
        ["inference-deployment", "delete", "-n", NAMESPACE, f"{served_model_name}/"],
        stdin=subprocess.PIPE, text=True, env=ENV,
    )
    proc.communicate(input="y\n")
    proc.wait()


def _summary_for_run(model_dir_with_run: str, reasoning_type: str,
                     add_no_think: bool, two_step: bool, three_step: bool) -> str:
    think_suffix = "no_think" if add_no_think else "think"
    step_suffix  = "_three_step" if three_step else ("_two_step" if two_step else "")
    tag = f"{reasoning_type.lower()}_{think_suffix}{step_suffix}"
    return os.path.join(
        os.getcwd(), "codeforces_results", tag, model_dir_with_run, "summary.json"
    )


def _run_is_complete(summary_path: str, expected: int = 422) -> bool:
    """True if summary.json exists with the expected number of evaluated samples."""
    try:
        with open(summary_path) as f:
            s = json.load(f)
        return s.get("num_samples", 0) >= expected
    except Exception:
        return False


def _read_solved(summary_path: str) -> int | None:
    try:
        with open(summary_path) as f:
            return json.load(f)["problems_fully_solved"]
    except Exception:
        return None


def _run_single_eval(
    served_model_name: str,
    model_dir_with_run: str,
    reasoning_type: str,
    add_no_think: bool,
    two_step: bool,
    three_step: bool,
    prompt_path: str | None,
) -> int | None:
    """
    Call run_codeforces_eval.py for one run.  Returns problems_fully_solved or None.
    Skips (returns existing value) if the run's summary.json is already complete.
    """
    summary_path = _summary_for_run(
        model_dir_with_run, reasoning_type, add_no_think, two_step, three_step
    )
    if _run_is_complete(summary_path):
        solved = _read_solved(summary_path)
        print(f"    [skip] {model_dir_with_run} — already complete ({solved}/422)")
        return solved

    model_name = served_model_name.removeprefix(MODEL_PREFIX)
    cmd = [
        "uv", "run", "python", "src/eval/run_codeforces_eval.py",
        "--reasoning-type", reasoning_type,
        "--model-name",     model_name,
        "--model-dir",      model_dir_with_run,
        "--namespace",      NAMESPACE,
        "--eval-on-test",
    ]
    if add_no_think:
        cmd.append("--no-think")
    if three_step:
        cmd.append("--three-step")
    elif two_step:
        cmd.append("--two-step")
    if prompt_path:
        cmd += ["--prompt-path", prompt_path]

    _run(cmd, check=True)
    return _read_solved(summary_path)


def _stats(values: list[int | None]) -> str:
    nums = [v for v in values if v is not None]
    if not nums:
        return "no data"
    mean = sum(nums) / len(nums)
    std  = math.sqrt(sum((x - mean) ** 2 for x in nums) / len(nums)) if len(nums) > 1 else 0.0
    return f"{mean:.1f} ± {std:.1f}  ({'/'.join(str(v) for v in nums)})/422"


# ── Model processors ───────────────────────────────────────────────────────────

def process_lora_model(full_name: str, n_runs: int = N_RUNS) -> tuple[str, list[int | None]]:
    tag = full_name.split("/")[-1]
    log = lambda msg: print(f"[{tag}] {msg}", flush=True)

    parsed           = parse_model_name(full_name)
    served_model_name = build_served_model_name(parsed)
    model_path_s3    = f"{S3_PREFIX}/{parsed['name_part']}/{parsed['checkpoint']}"
    base_model_dir   = (
        f"fixed/lora/1-gpu/{parsed['base_model']}/{parsed['reasoning_key']}"
        f"/{parsed['name_part']}/{parsed['checkpoint']}"
    )

    log(f"served_model_name = {served_model_name}")
    log(f"s3_path           = {model_path_s3}")
    log(f"reasoning_type    = {parsed['reasoning_type']}")
    log(f"add_no_think      = {parsed['add_no_think']}")

    # Check which runs are already done before deploying.
    runs_needed = []
    for i in range(1, n_runs + 1):
        model_dir = f"{base_model_dir}/run_{i}"
        summary   = _summary_for_run(
            model_dir, parsed["reasoning_type"],
            parsed["add_no_think"], parsed["two_step"], parsed["three_step"],
        )
        if _run_is_complete(summary):
            log(f"  run_{i}: already complete — skipping")
        else:
            runs_needed.append(i)

    solved_list: list[int | None] = [None] * n_runs

    if not runs_needed:
        log("All runs already complete.")
        for i in range(1, n_runs + 1):
            model_dir = f"{base_model_dir}/run_{i}"
            summary   = _summary_for_run(
                model_dir, parsed["reasoning_type"],
                parsed["add_no_think"], parsed["two_step"], parsed["three_step"],
            )
            solved_list[i - 1] = _read_solved(summary)
        return full_name, solved_list

    log(f"Deploying ({len(runs_needed)} run(s) needed)…")
    deploy(model_path_s3, served_model_name)

    log("Waiting for litellm: ok…")
    if not wait_for_litellm(served_model_name):
        log("ERROR: timed out — cleaning up")
        delete_deployment(served_model_name)
        raise RuntimeError(f"Model {served_model_name} never became ready")

    try:
        for i in range(1, n_runs + 1):
            model_dir = f"{base_model_dir}/run_{i}"
            summary   = _summary_for_run(
                model_dir, parsed["reasoning_type"],
                parsed["add_no_think"], parsed["two_step"], parsed["three_step"],
            )
            log(f"run_{i}…")
            solved = _run_single_eval(
                served_model_name, model_dir,
                parsed["reasoning_type"], parsed["add_no_think"],
                parsed["two_step"], parsed["three_step"],
                prompt_path=None,
            )
            solved_list[i - 1] = solved
            log(f"  run_{i} done: {solved}/422")
    finally:
        log("Deleting deployment…")
        delete_deployment(served_model_name)

    return full_name, solved_list


def process_raw_models(configs: list[RawConfig], n_runs: int = N_RUNS) -> dict[str, list[int | None]]:
    """Deploy the raw model once and evaluate all RawConfigs × n_runs sequentially."""
    log = lambda msg: print(f"[raw] {msg}", flush=True)

    # Check which (config, run) pairs need work.
    needs_work = any(
        not _run_is_complete(
            _summary_for_run(
                f"{cfg.model_dir_base}/run_{i}",
                cfg.reasoning_type, cfg.add_no_think, False, False,
            )
        )
        for cfg in configs
        for i in range(1, n_runs + 1)
    )

    all_solved: dict[str, list[int | None]] = {cfg.label: [None] * n_runs for cfg in configs}

    if not needs_work:
        log("All raw runs already complete — collecting results.")
        for cfg in configs:
            for i in range(1, n_runs + 1):
                s = _summary_for_run(
                    f"{cfg.model_dir_base}/run_{i}",
                    cfg.reasoning_type, cfg.add_no_think, False, False,
                )
                all_solved[cfg.label][i - 1] = _read_solved(s)
        return all_solved

    log(f"Deploying {RAW_SERVED_NAME}…")
    deploy(RAW_HF_PATH, RAW_SERVED_NAME)

    log("Waiting for litellm: ok…")
    if not wait_for_litellm(RAW_SERVED_NAME):
        log("ERROR: timed out — cleaning up")
        delete_deployment(RAW_SERVED_NAME)
        raise RuntimeError(f"{RAW_SERVED_NAME} never became ready")

    try:
        for cfg in configs:
            for i in range(1, n_runs + 1):
                model_dir = f"{cfg.model_dir_base}/run_{i}"
                log(f"{cfg.label} run_{i}…")
                solved = _run_single_eval(
                    RAW_SERVED_NAME, model_dir,
                    cfg.reasoning_type, cfg.add_no_think,
                    two_step=False, three_step=False,
                    prompt_path=cfg.prompt_path,
                )
                all_solved[cfg.label][i - 1] = solved
                log(f"  {cfg.label} run_{i} done: {solved}/422")
    finally:
        log("Deleting deployment…")
        delete_deployment(RAW_SERVED_NAME)

    return all_solved


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", nargs="*", help="LoRA model paths (default: LORA_MODELS list)")
    parser.add_argument("--raw-only",  action="store_true", help="Only run raw LLaMA baselines")
    parser.add_argument("--lora-only", action="store_true", help="Only run LoRA checkpoints (skip raw)")
    parser.add_argument("--n-runs",    type=int, default=N_RUNS, help=f"Number of runs per model (default: {N_RUNS})")
    args = parser.parse_args()

    n_runs     = args.n_runs
    lora_names = args.models or LORA_MODELS
    run_raw    = not args.lora_only
    run_lora   = not args.raw_only

    all_results: dict[str, list[int | None]] = {}

    # Raw models run sequentially under a single deployment — submit as one task.
    # LoRA models run in parallel up to MAX_CONCURRENT.

    futures_map = {}
    with ThreadPoolExecutor(max_workers=MAX_CONCURRENT) as executor:
        if run_raw:
            futures_map[executor.submit(process_raw_models, RAW_CONFIGS, n_runs)] = "__raw__"
        if run_lora:
            for name in lora_names:
                futures_map[executor.submit(process_lora_model, name, n_runs)] = name

        for future in futures_map:
            key = futures_map[future]
            try:
                result = future.result()
                if key == "__raw__":
                    all_results.update(result)           # dict[label → solved_list]
                else:
                    model_key, solved_list = result
                    all_results[model_key] = solved_list
                print(f"\n[DONE] {key}", flush=True)
            except Exception as exc:
                print(f"\n[FAIL] {key}  |  {exc}", flush=True)
                import traceback; traceback.print_exc()

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n" + "=" * 80)
    print(f"MULTI-RUN SUMMARY  ({n_runs} runs per model)")
    print("=" * 80)
    for key, solved_list in all_results.items():
        label = key.split("/")[-1] if "/" in key else key  # shorten LoRA paths
        print(f"  {label}")
        print(f"    {_stats(solved_list)}")
    print("=" * 80)
