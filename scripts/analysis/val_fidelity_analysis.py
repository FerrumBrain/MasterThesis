"""
Step 5: For Analysis section models, count fidelity category fractions in the val subset.

Analysis section models:
- CAST two-step ep=5: cast_think_two_step checkpoint-1135
- CFG two-step ep=2:  cfg_struct_full_think_two_step checkpoint-226
- RUNTIME_TRUNC single-step ep=7: runtime_truncated_think checkpoint-1519
- RUNTIME_SAT two-step ep=5: runtime_saturated_think_two_step checkpoint-1085
"""
import json
import re
import ast
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE))

VAL_PIDS_FILE = BASE / "data" / "val_pids.json"
OUTPUT_DIR = BASE / "analysis_outputs"

with open(VAL_PIDS_FILE) as f:
    val_pids = set(json.load(f))

print(f"Val PIDs: {len(val_pids)}")


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def extract_python_code(text):
    blocks = re.findall(r"```python\s*(.*?)```", text, re.DOTALL)
    return blocks[-1].strip() if blocks else None


def extract_json_from_ir(ir):
    """Extract JSON string from ir_output (may be wrapped in ```json...```)."""
    # Try removing backtick fence
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", ir)
    if m:
        return m.group(1).strip()
    # Raw JSON
    s = ir.strip()
    if s.startswith(("{", "[")):
        return s
    return None


# ─────────────────────────────────────────────────────────────────────────────
# CAST fidelity
# ─────────────────────────────────────────────────────────────────────────────

from configs.ast_config.ast_config import ASTConfig
from src.context_providers.ast_provider import ASTContextProvider

_cast_config = ASTConfig(str(BASE / "configs/ast_config/compressed_ast_config.yaml"))
_cast_provider = ASTContextProvider(_cast_config)


def categorize_cast(entry):
    ir = entry.get("ir_output", "")
    output = entry.get("output", "")

    # Step 1: check code block
    code = extract_python_code(output)
    if code is None:
        return "no_code_block"

    # Step 2: check code parseability
    try:
        ast.parse(code)
    except SyntaxError:
        return "unparseable_code"

    # Step 3: parse CAST from ir_output
    raw_json = extract_json_from_ir(ir)
    if raw_json is None:
        return "invalid_json"
    try:
        model_cast = json.loads(raw_json)
    except json.JSONDecodeError:
        return "invalid_json"

    # Step 4: get provider CAST from model's code
    try:
        provider_cast_json, _ = _cast_provider.extract_ast_from_code(code)
        provider_cast = json.loads(provider_cast_json)
    except Exception:
        return "provider_failed"

    return "exact_match" if model_cast == provider_cast else "mismatch"


def run_cast_fidelity(results_path):
    with open(results_path) as f:
        data = json.load(f)
    categories = {}
    for entry in data:
        pid = str(entry.get("problem_id", ""))
        cat = categorize_cast(entry)
        is_val = pid in val_pids
        is_solved = (
            entry.get("tests_passed") == entry.get("tests_total")
            and entry.get("tests_total", 0) > 0
        )
        if cat not in categories:
            categories[cat] = {"total": 0, "val": 0, "solved": 0, "val_solved": 0}
        categories[cat]["total"] += 1
        categories[cat]["solved"] += int(is_solved)
        if is_val:
            categories[cat]["val"] += 1
            categories[cat]["val_solved"] += int(is_solved)
    return categories


# ─────────────────────────────────────────────────────────────────────────────
# CFG fidelity
# ─────────────────────────────────────────────────────────────────────────────

from src.context_providers.cfg_provider import CFGContextProvider
from configs.cfg_config.cfg_config import CFGConfig

_cfg_config = CFGConfig(str(BASE / "configs/cfg_config/cfg_config.yaml"))
_cfg_provider = CFGContextProvider(_cfg_config)


def get_cfg_topo(cfg_obj):
    """Extract topology: {node_id: (node_type, frozenset(successor_node_ids))}."""
    nodes = cfg_obj.get("nodes", [])
    topo = {}
    for node in nodes:
        nid = node.get("id")
        ntype = node.get("type", "")
        succs = frozenset(s["to"] for s in node.get("succs", []))
        topo[nid] = (ntype, succs)
    # Also handle functions
    for fn_name, fn_cfg in cfg_obj.get("functions", {}).items():
        for node in fn_cfg.get("nodes", []):
            nid = (fn_name, node.get("id"))
            ntype = node.get("type", "")
            succs = frozenset((fn_name, s["to"]) for s in node.get("succs", []))
            topo[nid] = (ntype, succs)
    return topo


def cfg_topos_equal(a, b):
    """Exact topology comparison: same node IDs, types, and successor sets."""
    return a == b


def extract_all_json_blocks(text):
    """
    Extract all ```json...``` blocks from text.
    Returns list of (raw_json_str, is_complete) tuples.
    is_complete=True if the block has a closing ```, False if truncated.
    """
    blocks = []
    remaining = text
    while True:
        m = re.search(r"```(?:json)?\s*", remaining)
        if not m:
            break
        start = m.end()
        rest = remaining[start:]
        # Find closing ```
        close = re.search(r"```", rest)
        if close:
            raw = rest[:close.start()].strip()
            blocks.append((raw, True))
            remaining = rest[close.end():]
        else:
            # Truncated block
            raw = rest.strip()
            blocks.append((raw, False))
            break
    return blocks


def categorize_cfg(entry):
    ir = entry.get("ir_output", "")
    output = entry.get("output", "")

    # CFG_STRUCT_FULL two-step: ir_output has TWO ```json``` blocks
    # Block 1: structural CFG (empty stmts)
    # Block 2: full CFG (with statements) -- this is used for comparison
    json_blocks = extract_all_json_blocks(ir)

    # Check if any JSON block is truncated (never closed)
    if not json_blocks:
        return "cfg_truncated"
    if any(not is_complete for _, is_complete in json_blocks):
        return "cfg_truncated"

    # Both blocks are syntactically closed; try to find the full CFG (last block)
    # The full CFG is the second block (or last if there are more)
    full_cfg_raw = json_blocks[-1][0]

    # Try to parse full CFG JSON
    try:
        model_cfg = json.loads(full_cfg_raw)
    except json.JSONDecodeError:
        return "json_parse_error"

    # Validate it's a real CFG object
    if not isinstance(model_cfg, dict) or "nodes" not in model_cfg:
        return "json_parse_error"

    # Check code block
    code = extract_python_code(output)
    if code is None:
        # Check if code block is truncated
        if "```python" in output:
            return "code_truncated"
        return "no_code_block"

    # Get provider CFG from model's code
    try:
        provider_cfg_json, _, _ = _cfg_provider.extract_cfg_from_code(code)
        if provider_cfg_json is None:
            return "provider_failed"
        provider_cfg = json.loads(provider_cfg_json)
    except Exception:
        return "provider_failed"

    model_topo = get_cfg_topo(model_cfg)
    provider_topo = get_cfg_topo(provider_cfg)

    return "exact_match" if cfg_topos_equal(model_topo, provider_topo) else "mismatch"


def run_cfg_fidelity(results_path):
    with open(results_path) as f:
        data = json.load(f)
    categories = {}
    for entry in data:
        pid = str(entry.get("problem_id", ""))
        cat = categorize_cfg(entry)
        is_val = pid in val_pids
        is_solved = (
            entry.get("tests_passed") == entry.get("tests_total")
            and entry.get("tests_total", 0) > 0
        )
        if cat not in categories:
            categories[cat] = {"total": 0, "val": 0, "solved": 0, "val_solved": 0}
        categories[cat]["total"] += 1
        categories[cat]["solved"] += int(is_solved)
        if is_val:
            categories[cat]["val"] += 1
            categories[cat]["val_solved"] += int(is_solved)
    return categories


# ─────────────────────────────────────────────────────────────────────────────
# RUNTIME fidelity (simplified: only "no code block" is execution-free)
# ─────────────────────────────────────────────────────────────────────────────

def run_runtime_fidelity_simple(results_path):
    with open(results_path) as f:
        data = json.load(f)
    categories = {}
    for entry in data:
        pid = str(entry.get("problem_id", ""))
        output = entry.get("output", "")
        code = extract_python_code(output)
        cat = "no_code_block" if code is None else "has_code_block"
        is_val = pid in val_pids
        is_solved = (
            entry.get("tests_passed") == entry.get("tests_total")
            and entry.get("tests_total", 0) > 0
        )
        if cat not in categories:
            categories[cat] = {"total": 0, "val": 0, "solved": 0, "val_solved": 0}
        categories[cat]["total"] += 1
        categories[cat]["solved"] += int(is_solved)
        if is_val:
            categories[cat]["val"] += 1
            categories[cat]["val_solved"] += int(is_solved)
    return categories


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

MODELS = {
    "CAST_two_step_ep5": {
        "path": BASE / "codeforces_results/cast_think_two_step/fixed/lora/1-gpu/llama31-8b/cast/"
                "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_cast_two_step_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/"
                "checkpoint-1135/results.json",
        "type": "cast",
        "label": "CAST two-step ep=5 (checkpoint-1135)",
    },
    "CFG_struct_full_two_step_ep2": {
        "path": BASE / "codeforces_results/cfg_struct_full_think_two_step/fixed/lora/1-gpu/llama31-8b/cfg_struct_full/"
                "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_cfg_struct_full_two_step_lora_32_32_lr_3e-5_bs_64_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/"
                "checkpoint-226/results.json",
        "type": "cfg",
        "label": "CFG_STRUCT_FULL two-step ep=2 (checkpoint-226)",
    },
    "RUNTIME_TRUNC_ep7": {
        "path": BASE / "codeforces_results/runtime_truncated_think/fixed/lora/1-gpu/llama31-8b/runtime_truncated/"
                "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_runtime_truncated_think_lora_32_32_lr_3e-5_bs_32_ep_7_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/"
                "checkpoint-1519/results.json",
        "type": "runtime",
        "label": "RUNTIME_TRUNC single-step ep=7 (checkpoint-1519)",
    },
    "RUNTIME_SAT_two_step_ep5": {
        "path": BASE / "codeforces_results/runtime_saturated_think_two_step/fixed/lora/1-gpu/llama31-8b/runtime_saturated/"
                "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_runtime_saturated_two_step_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/"
                "checkpoint-1085/results.json",
        "type": "runtime",
        "label": "RUNTIME_SAT two-step ep=5 (checkpoint-1085)",
    },
}

results_all = {}

for model_key, info in MODELS.items():
    path = info["path"]
    mtype = info["type"]
    print(f"\n{'='*60}")
    print(f"Analyzing: {info['label']}")

    if not path.exists():
        print("  ERROR: path not found")
        continue

    if mtype == "cast":
        cats = run_cast_fidelity(path)
    elif mtype == "cfg":
        cats = run_cfg_fidelity(path)
    else:
        cats = run_runtime_fidelity_simple(path)

    results_all[model_key] = {"label": info["label"], "type": mtype, "categories": cats}

    total = sum(v["total"] for v in cats.values())
    val_total = sum(v["val"] for v in cats.values())
    print(f"  {'Category':<30} {'Total':>8} {'Val':>6} {'Val%':>8} {'Solved':>8} {'ValSolv':>8}")
    print(f"  {'-'*73}")
    for cat, counts in sorted(cats.items(), key=lambda x: -x[1]["total"]):
        val_pct = counts["val"] / counts["total"] * 100 if counts["total"] > 0 else 0
        print(
            f"  {cat:<30} {counts['total']:>8} {counts['val']:>6} {val_pct:>7.1f}% "
            f"{counts['solved']:>8} {counts['val_solved']:>8}"
        )
    print(f"  {'TOTAL':<30} {total:>8} {val_total:>6}")


# ─────────────────────────────────────────────────────────────────────────────
# Save and report
# ─────────────────────────────────────────────────────────────────────────────

out_path = OUTPUT_DIR / "fidelity_val_analysis.json"
with open(out_path, "w") as f:
    json.dump(
        {k: {**v, "categories": {ck: cv for ck, cv in v["categories"].items()}}
         for k, v in results_all.items()},
        f, indent=2
    )
print(f"\nDetailed results saved to {out_path}")

BASE_RATE = 281 / 422 * 100  # 66.6%

CAST_DISPLAY = {
    "exact_match": "Exact match",
    "mismatch": "Mismatch",
    "invalid_json": "Invalid JSON",
    "no_code_block": "No code block",
    "unparseable_code": "Unparseable code",
    "provider_failed": "Provider failed",
}
CFG_DISPLAY = {
    "exact_match": "Exact match",
    "mismatch": "Mismatch",
    "cfg_truncated": "CFG truncated",
    "code_truncated": "Code truncated",
    "json_parse_error": "JSON parse error",
    "provider_failed": "Provider failed",
    "no_code_block": "No code block",
    "no_cfg_block": "No CFG block",
}
RUNTIME_DISPLAY = {
    "no_code_block": "No code block",
    "has_code_block": "Has code block",
}

md = [
    "# Fidelity Category Distribution — Validation Subset",
    "",
    "For each Analysis section model, the tables below show how many entries in each",
    "fidelity category fall in the 281-problem **validation subset** vs the full 422-problem test set.",
    "",
    f"**Base rate**: 281/422 = **{BASE_RATE:.1f}%**. Categories with Val% below this base rate",
    "concentrate on problems _not_ solvable by Sonnet (harder), while Val% above it",
    "concentrate on the easier (Sonnet-solvable) problems.",
    "",
]

for model_key, info in results_all.items():
    mtype = info["type"]
    label = info["label"]
    cats = info["categories"]
    display_map = CAST_DISPLAY if mtype == "cast" else (CFG_DISPLAY if mtype == "cfg" else RUNTIME_DISPLAY)

    md.append(f"## {label}")
    md.append("")
    md.append(f"| Category | Total | Val | Val% | Solved | Val solved |")
    md.append(f"|----------|------:|----:|-----:|-------:|----------:|")

    for cat_key in sorted(cats.keys(), key=lambda k: -cats[k]["total"]):
        c = cats[cat_key]
        display = display_map.get(cat_key, cat_key)
        val_pct = c["val"] / c["total"] * 100 if c["total"] > 0 else 0
        flag = " ←" if abs(val_pct - BASE_RATE) > 10 else ""
        md.append(
            f"| {display} | {c['total']} | {c['val']} | {val_pct:.1f}%{flag} "
            f"| {c['solved']} | {c['val_solved']} |"
        )

    total = sum(v["total"] for v in cats.values())
    val_total = sum(v["val"] for v in cats.values())
    md.append(f"| **Total** | **{total}** | **{val_total}** | **{val_total/total*100:.1f}%** | | |")
    md.append("")

    if mtype == "runtime":
        md.append(
            "> Full runtime fidelity (Full match / Partial match / Path mismatch / Provider timeout/error)"
            " requires re-executing model code against each problem's first test input. "
            "Only the 'No code block' vs 'Has code block' split is shown here."
        )
        md.append("")

md.append("## Notes")
md.append("")
md.append(
    "- `←` marks categories whose Val% deviates from the base rate by more than 10 pp.\n"
    "- For CAST and CFG, fidelity is computed by comparing the model's IR output against the provider's "
    "IR derived from the model's own generated code.\n"
    "- RUNTIME fidelity requires code execution and is not fully reproduced here."
)

report_path = OUTPUT_DIR / "fidelity_val_report.md"
with open(report_path, "w") as f:
    f.write("\n".join(md) + "\n")

print(f"Markdown report saved to {report_path}")
