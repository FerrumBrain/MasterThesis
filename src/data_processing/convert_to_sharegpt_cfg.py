"""Convert processed Codeforces datasets to ShareGPT format with CFG-based reasoning.

Generates 12 output files per dataset split (train / test):

  One-step (intermediate + code in a single assistant turn):
    cfg_think                   — full CFG
    cfg_levels_think            — level-by-level CFG
    cfg_struct_think            — structural CFG (no code in blocks)
    cfg_struct_full_think       — structural CFG then full CFG (2 JSON blocks)
    cfg_levels_struct_full_think— level-by-level struct CFG then full CFG

  Two-step (intermediate turn → code turn):
    cfg_two_step
    cfg_levels_two_step
    cfg_struct_two_step
    cfg_struct_full_two_step    — [struct + full] in one turn → code
    cfg_levels_struct_full_two_step

  Three-step (only for 2-IR variants):
    cfg_struct_full_three_step      — struct → full → code
    cfg_levels_struct_full_three_step

CFG is computed on-the-fly from sample['source'] using CFGContextProvider.
Samples where py2cfg fails (syntax errors, etc.) are skipped.

Usage (from repo root):
    uv run python -m src.data_processing.convert_to_sharegpt_cfg
"""

from __future__ import annotations

import json
import logging
import os

from datasets import load_from_disk
from tqdm import tqdm

from configs.cfg_config.cfg_config import CFGConfig
from src.context_providers.cfg_provider import CFGContextProvider
from src.utils import format_problem_statement, load_prompt, replace_non_ascii, save_dataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

# ── Configuration ──────────────────────────────────────────────────────────────

NAMES = [
    "self_repair_merged_successful_train+ast+cast+clean",
    "self_repair_successful_test+ast+cast+clean",
]

DATASET_DIR = "data/codeforces/processed/"
OUTPUT_DIR  = "data/codeforces/sharegpt/"

CFG_CONFIG_PATH = "configs/cfg_config/cfg_config.yaml"

# ── Prompt paths ───────────────────────────────────────────────────────────────

_P = "prompts/codeforces/codeforces"

PROMPT_PATHS: dict[str, str] = {
    "cfg_one":                      f"{_P}/prompt_CFG_reasoning.yaml",
    "cfg_two":                      f"{_P}/prompt_CFG_two_step.yaml",
    "cfg_levels_one":               f"{_P}/prompt_CFG_LEVELS_reasoning.yaml",
    "cfg_levels_two":               f"{_P}/prompt_CFG_LEVELS_two_step.yaml",
    "cfg_struct_one":               f"{_P}/prompt_CFG_STRUCT_reasoning.yaml",
    "cfg_struct_two":               f"{_P}/prompt_CFG_STRUCT_two_step.yaml",
    "cfg_struct_full_one":          f"{_P}/prompt_CFG_STRUCT_FULL_reasoning.yaml",
    "cfg_struct_full_two":          f"{_P}/prompt_CFG_STRUCT_FULL_two_step.yaml",
    "cfg_struct_full_three":        f"{_P}/prompt_CFG_STRUCT_FULL_three_step.yaml",
    "cfg_levels_struct_full_one":   f"{_P}/prompt_CFG_LEVELS_STRUCT_FULL_reasoning.yaml",
    "cfg_levels_struct_full_two":   f"{_P}/prompt_CFG_LEVELS_STRUCT_FULL_two_step.yaml",
    "cfg_levels_struct_full_three": f"{_P}/prompt_CFG_LEVELS_STRUCT_FULL_three_step.yaml",
}

# ── CFG derivation helpers ─────────────────────────────────────────────────────


def _strip_stmts_graph(data: dict) -> dict:
    """Return a copy of a flat CFG dict with all stmts cleared."""
    result = dict(data)
    result["nodes"] = [
        {**n, "stmts": []} for n in data.get("nodes", [])
    ]
    if "functions" in data:
        result["functions"] = {
            fname: _strip_stmts_graph(fgraph)
            for fname, fgraph in data["functions"].items()
        }
    return result


def _strip_stmts_levels(levels: list) -> list:
    """Return a copy of a levels list with all stmts cleared."""
    return [
        [{**n, "stmts": []} for n in level]
        for level in levels
    ]


def _derive_all(cfg_json: str, levels_json: str) -> dict[str, str]:
    """Compute all CFG representations needed for all variants."""
    cfg_data    = json.loads(cfg_json)
    levels_data = json.loads(levels_json)

    struct_data        = _strip_stmts_graph(cfg_data)
    levels_struct_data = _strip_stmts_levels(levels_data)

    return {
        "cfg_full":          cfg_json,
        "cfg_levels":        levels_json,
        "cfg_struct":        json.dumps(struct_data),
        "cfg_levels_struct": json.dumps(levels_struct_data),
    }


# ── Problem statement helper ───────────────────────────────────────────────────


def _problem_statement(sample: dict, ps_tmpl: str | None, user_tmpl: str) -> str:
    if ps_tmpl is not None:
        ps = format_problem_statement(sample, ps_tmpl)
        # Use replace() not .format() — user_tmpl may contain literal JSON "{...}"
        # that would be mis-parsed as format specifiers.
        return user_tmpl.replace("{problem_statement}", ps).strip()
    return format_problem_statement(sample, user_tmpl).strip()


# ── Dataset builders ───────────────────────────────────────────────────────────


def _make_one_step(
    samples: list[dict],
    prompt_key: str,
    template_fields: dict[str, str],  # mapping of field name -> repr name in _derive_all
    out_suffix: str,
    name: str,
) -> None:
    cfg = load_prompt(PROMPT_PATHS[prompt_key])
    system = cfg["system_prompt"].strip()
    ps_tmpl = cfg.get("problem_statement")
    user_tmpl = cfg["user_prompt"]
    asst_tmpl = cfg["assistant_answer_template"]

    rows: list[dict] = []
    for s in samples:
        user = _problem_statement(s, ps_tmpl, user_tmpl)
        fields = {k: s["_cfg"][v] for k, v in template_fields.items()}
        fields["solution"] = s["source"]
        asst = asst_tmpl.format(**fields).rstrip()
        rows.append({
            "system": system,
            "conversations": [
                {"from": "user",      "value": replace_non_ascii(user)},
                {"from": "assistant", "value": replace_non_ascii(asst)},
            ],
        })

    _save(name, out_suffix, rows)


def _make_two_step(
    samples: list[dict],
    prompt_key: str,
    step1_fields: dict[str, str],
    out_suffix: str,
    name: str,
) -> None:
    cfg = load_prompt(PROMPT_PATHS[prompt_key])
    system = cfg["system_prompt"].strip()
    ps_tmpl = cfg.get("problem_statement")
    s1u_tmpl = cfg["step1_user_prompt"]
    s1a_tmpl = cfg["step1_assistant_template"]
    s2u      = cfg["step2_user_prompt"].strip()
    s2a_tmpl = cfg["step2_assistant_template"]

    rows: list[dict] = []
    for s in samples:
        step1_user = _problem_statement(s, ps_tmpl, s1u_tmpl)
        f1 = {k: s["_cfg"][v] for k, v in step1_fields.items()}
        step1_asst = s1a_tmpl.format(**f1).rstrip()
        step2_asst = s2a_tmpl.format(solution=s["source"]).rstrip()
        rows.append({
            "system": system,
            "conversations": [
                {"from": "user",      "value": replace_non_ascii(step1_user)},
                {"from": "assistant", "value": replace_non_ascii(step1_asst)},
                {"from": "user",      "value": replace_non_ascii(s2u)},
                {"from": "assistant", "value": replace_non_ascii(step2_asst)},
            ],
        })

    _save(name, out_suffix, rows)


def _make_three_step(
    samples: list[dict],
    prompt_key: str,
    step1_fields: dict[str, str],
    step2_fields: dict[str, str],
    out_suffix: str,
    name: str,
) -> None:
    cfg = load_prompt(PROMPT_PATHS[prompt_key])
    system = cfg["system_prompt"].strip()
    ps_tmpl = cfg.get("problem_statement")
    s1u_tmpl = cfg["step1_user_prompt"]
    s1a_tmpl = cfg["step1_assistant_template"]
    s2u_tmpl = cfg["step2_user_prompt"]
    s2a_tmpl = cfg["step2_assistant_template"]
    s3u      = cfg["step3_user_prompt"].strip()
    s3a_tmpl = cfg["step3_assistant_template"]

    rows: list[dict] = []
    for s in samples:
        step1_user = _problem_statement(s, ps_tmpl, s1u_tmpl)
        f1 = {k: s["_cfg"][v] for k, v in step1_fields.items()}
        f2 = {k: s["_cfg"][v] for k, v in step2_fields.items()}
        step1_asst = s1a_tmpl.format(**f1).rstrip()
        # step2_user has no template slots in current prompts
        step2_user = s2u_tmpl.strip()
        step2_asst = s2a_tmpl.format(**f2).rstrip()
        step3_asst = s3a_tmpl.format(solution=s["source"]).rstrip()
        rows.append({
            "system": system,
            "conversations": [
                {"from": "user",      "value": replace_non_ascii(step1_user)},
                {"from": "assistant", "value": replace_non_ascii(step1_asst)},
                {"from": "user",      "value": replace_non_ascii(step2_user)},
                {"from": "assistant", "value": replace_non_ascii(step2_asst)},
                {"from": "user",      "value": replace_non_ascii(s3u)},
                {"from": "assistant", "value": replace_non_ascii(step3_asst)},
            ],
        })

    _save(name, out_suffix, rows)


def _save(name: str, suffix: str, rows: list[dict]) -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = os.path.join(OUTPUT_DIR, f"{name}_sharegpt_v3_{suffix}_ascii.json")
    log.info(f"  {len(rows):5d} samples → {path}")
    save_dataset(path, rows, "sharegpt")


# ── Main conversion ────────────────────────────────────────────────────────────


def convert(name: str, provider: CFGContextProvider) -> None:
    ds_path = os.path.join(DATASET_DIR, name)
    log.info(f"Loading {ds_path}")
    ds = load_from_disk(ds_path)

    # Build CFG for every sample; skip failures
    samples: list[dict] = []
    skipped = 0

    for raw in tqdm(ds, desc=f"Building CFGs for {name}"):
        cfg_json, levels_json, stats = provider.extract_cfg_from_code(raw["source"])
        if cfg_json is None:
            skipped += 1
            continue
        entry = dict(raw)
        entry["_cfg"] = _derive_all(cfg_json, levels_json)
        samples.append(entry)

    log.info(f"  {len(samples)} ok, {skipped} skipped (CFG failures)")

    # ── 1. Full CFG ────────────────────────────────────────────────────────────
    _make_one_step(samples, "cfg_one",
                   {"cfg": "cfg_full"}, "cfg_think", name)
    _make_two_step(samples, "cfg_two",
                   {"cfg": "cfg_full"}, "cfg_two_step", name)

    # ── 2. Level-by-level CFG ─────────────────────────────────────────────────
    _make_one_step(samples, "cfg_levels_one",
                   {"cfg_levels": "cfg_levels"}, "cfg_levels_think", name)
    _make_two_step(samples, "cfg_levels_two",
                   {"cfg_levels": "cfg_levels"}, "cfg_levels_two_step", name)

    # ── 3. Structural CFG ─────────────────────────────────────────────────────
    _make_one_step(samples, "cfg_struct_one",
                   {"cfg_struct": "cfg_struct"}, "cfg_struct_think", name)
    _make_two_step(samples, "cfg_struct_two",
                   {"cfg_struct": "cfg_struct"}, "cfg_struct_two_step", name)

    # ── 4. Structural → Full CFG ──────────────────────────────────────────────
    _make_one_step(samples, "cfg_struct_full_one",
                   {"cfg_struct": "cfg_struct", "cfg_full": "cfg_full"},
                   "cfg_struct_full_think", name)
    _make_two_step(samples, "cfg_struct_full_two",
                   {"cfg_struct": "cfg_struct", "cfg_full": "cfg_full"},
                   "cfg_struct_full_two_step", name)
    _make_three_step(samples, "cfg_struct_full_three",
                     step1_fields={"cfg_struct": "cfg_struct"},
                     step2_fields={"cfg_full": "cfg_full"},
                     out_suffix="cfg_struct_full_three_step", name=name)

    # ── 5. Level-by-level structural → Full CFG ───────────────────────────────
    _make_one_step(samples, "cfg_levels_struct_full_one",
                   {"cfg_levels_struct": "cfg_levels_struct", "cfg_full": "cfg_full"},
                   "cfg_levels_struct_full_think", name)
    _make_two_step(samples, "cfg_levels_struct_full_two",
                   {"cfg_levels_struct": "cfg_levels_struct", "cfg_full": "cfg_full"},
                   "cfg_levels_struct_full_two_step", name)
    _make_three_step(samples, "cfg_levels_struct_full_three",
                     step1_fields={"cfg_levels_struct": "cfg_levels_struct"},
                     step2_fields={"cfg_full": "cfg_full"},
                     out_suffix="cfg_levels_struct_full_three_step", name=name)


if __name__ == "__main__":
    provider = CFGContextProvider(CFGConfig(CFG_CONFIG_PATH))
    for name in NAMES:
        convert(name, provider)
