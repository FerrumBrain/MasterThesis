"""
Enrich processed Codeforces datasets with CFG columns.

Reads from:  data/codeforces/processed/<name>
Writes to:   data/codeforces/processed/<name>+cfg

Five columns are added per sample:

  cfg_data              — full CFG as a JSON string (graph with nodes / edges
                          and all code statements)
  cfg_levels_data       — full CFG reorganised level-by-level via BFS from
                          entry (back-edges skipped), JSON string
  cfg_struct_data       — structural CFG: same graph as cfg_data but with
                          stmts=[] on every node (topology only)
  cfg_levels_struct_data— structural level-by-level CFG (stmts=[])
  cfg_status            — per-sample outcome metadata (JSON string):
                          {"n_blocks": int, "n_edges": int,
                           "has_loops": bool, "has_try": bool,
                           "error": str|null}

Note: the "full CFG" used in two/three-step prompts ({cfg_full}) is just
cfg_data — no separate column is needed.

Usage (from repo root):
    uv run python -m src.data_processing.expand_with_cfg
"""

import json
import logging
import os

from tqdm import tqdm

from configs.cfg_config.cfg_config import CFGConfig
from src.context_providers.cfg_provider import CFGContextProvider
from src.utils import load_dataset, save_dataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
log = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────────────────────

cfg_config_path = "configs/cfg_config/cfg_config.yaml"

NAMES = [
    "self_repair_merged_successful_train+ast+cast+runtime+compressed+clean",
    "self_repair_successful_test+ast+cast+runtime+compressed+clean",
]

INPUT_DIR = "data/codeforces/processed/"
OUTPUT_SUFFIX = "+cfg"

# ── Struct-variant helpers ────────────────────────────────────────────────────


def _strip_stmts(graph_dict: dict) -> dict:
    """Return a copy of a CFG dict with stmts=[] on every node."""
    nodes = [dict(n, stmts=[]) for n in graph_dict.get("nodes", [])]
    result = dict(graph_dict, nodes=nodes)
    if "functions" in graph_dict:
        result["functions"] = {
            fname: _strip_stmts(fcfg)
            for fname, fcfg in graph_dict["functions"].items()
        }
    return result


def _strip_levels_stmts(levels: list) -> list:
    """Return a copy of a BFS-levels list with stmts=[] on every node."""
    return [[dict(n, stmts=[]) for n in level] for level in levels]


# ── Main enrichment ───────────────────────────────────────────────────────────


def add_cfg_info(dataset, provider: CFGContextProvider):
    cfg_list, levels_list, struct_list, levels_struct_list, status_list = [], [], [], [], []

    for sample in tqdm(dataset, desc="Building CFGs"):
        code = sample["source"]
        cfg_json, levels_json, stats = provider.extract_cfg_from_code(code)

        cfg_list.append(cfg_json)
        levels_list.append(levels_json)
        status_list.append(json.dumps(stats))

        # Structural variants derived in-memory — no extra py2cfg call needed
        if cfg_json:
            graph_dict = json.loads(cfg_json)
            struct_list.append(json.dumps(_strip_stmts(graph_dict)))
        else:
            struct_list.append(None)

        if levels_json:
            levels_list_parsed = json.loads(levels_json)
            levels_struct_list.append(json.dumps(_strip_levels_stmts(levels_list_parsed)))
        else:
            levels_struct_list.append(None)

    dataset = dataset.add_column("cfg_data",               cfg_list)
    dataset = dataset.add_column("cfg_levels_data",         levels_list)
    dataset = dataset.add_column("cfg_struct_data",         struct_list)
    dataset = dataset.add_column("cfg_levels_struct_data",  levels_struct_list)
    dataset = dataset.add_column("cfg_status",              status_list)
    return dataset


def process(name: str, provider: CFGContextProvider) -> str:
    in_path = os.path.join(INPUT_DIR, name)
    out_path = in_path + OUTPUT_SUFFIX

    log.info(f"Loading  {in_path}")
    dataset = load_dataset(in_path, "hf")
    log.info(f"  {len(dataset)} samples")

    dataset = add_cfg_info(dataset, provider)

    n_err = sum(1 for s in dataset["cfg_status"] if json.loads(s).get("error"))
    log.info(f"  CFG errors: {n_err}/{len(dataset)}")

    log.info(f"Saving   {out_path}")
    save_dataset(out_path, dataset, "hf")
    return out_path


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    config = CFGConfig(cfg_config_path)
    provider = CFGContextProvider(config)

    for name in NAMES:
        process(name, provider)
        log.info("Done.")
