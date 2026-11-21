"""
Runtime fidelity analysis for Analysis section models.
Runs each model's generated code against the first example input (120s timeout),
compares the resulting provider trace with the model's trace at two levels:
  - execution path: sequence of '>>> source_line' entries
  - program output: '# Program Output:' section

Categories (matching runtime_analysis.tex tables):
  full_match        – path + output both identical to provider trace
  partial_match     – path matches, output differs
  path_mismatch     – execution path diverges
  provider_timeout  – code exceeds 120s on first example
  provider_error    – code raises exception before producing output
  no_code_block     – no extractable Python code block

For RUNTIME_SAT the provider trace is compressed with
truncate_at_line_saturation(min_seen=2) before comparison (same compression
as the training data).

Usage:
    python scripts/runtime_fidelity_val.py
"""

import json
import re
import sys
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE))

VAL_PIDS_FILE = BASE / "data" / "val_pids.json"
OUTPUT_DIR = BASE / "analysis_outputs"
WORKERS = 8  # parallel workers

with open(VAL_PIDS_FILE) as f:
    VAL_PIDS = set(json.load(f))

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def extract_python_code(text):
    blocks = re.findall(r"```python\s*(.*?)```", text, re.DOTALL)
    return blocks[-1].strip() if blocks else None


def extract_input_from_trace(trace_text):
    """Extract stdin string from '# Input: ...' line at the start of a trace."""
    m = re.search(r"^# Input:\s*'(.*?)'(?:\s*$)", trace_text, re.MULTILINE | re.DOTALL)
    if m:
        # Unescape the repr-encoded string
        try:
            return bytes(m.group(1), "utf-8").decode("unicode_escape")
        except Exception:
            return m.group(1)
    # Try without quotes (bare string)
    m2 = re.search(r"^# Input:\s*(.+)$", trace_text, re.MULTILINE)
    if m2:
        return m2.group(1).strip()
    return ""


def extract_execution_path(trace_text):
    """Extract ordered list of '>>> line' strings from a trace."""
    lines = []
    for line in trace_text.splitlines():
        stripped = line.lstrip()
        if stripped.startswith(">>> "):
            lines.append(stripped[4:].strip())
    return lines


def extract_program_output(trace_text):
    """Extract the '# Program Output:' section content (stops at ``` or next # block)."""
    m = re.search(r"# Program Output:\s*\n([\s\S]*?)(?:\n```|\n# |\Z)", trace_text)
    if m:
        return m.group(1).strip()
    # Also check for '# Program Output: value' on one line
    m2 = re.search(r"# Program Output:\s+([^\n```]+)", trace_text)
    if m2:
        return m2.group(1).strip()
    return None


def get_runtime_provider():
    """Create a RuntimeContextProvider with 120s timeout."""
    from configs.runtime_config.runtime_config import RuntimeConfig
    from src.context_providers.runtime_provider import RuntimeContextProvider
    import copy
    config = RuntimeConfig(str(BASE / "configs/runtime_config/runtime_config.yaml"))
    config.timeout = 120
    return RuntimeContextProvider(config)


def apply_saturation(trace_text):
    """Apply line-saturation compression (min_seen=2) to a trace."""
    from src.context_providers.runtime_compressor import truncate_at_line_saturation
    return truncate_at_line_saturation(trace_text, min_seen=2)


# ─────────────────────────────────────────────────────────────────────────────
# Per-entry categorization
# ─────────────────────────────────────────────────────────────────────────────

def categorize_entry(args):
    """
    Categorize a single results.json entry.
    Returns (problem_id, category, is_val, is_solved).
    """
    entry, use_sat = args
    pid = str(entry.get("problem_id", ""))

    # For TRUNC (single-step): trace+code in 'output'
    # For SAT  (two-step):     trace in 'ir_output', code in 'output'
    output = entry.get("output", "")
    ir_output = entry.get("ir_output", "")

    trace_source = ir_output if (use_sat and ir_output) else output
    code = extract_python_code(output)

    is_val = pid in VAL_PIDS
    is_solved = (
        entry.get("tests_passed") == entry.get("tests_total")
        and entry.get("tests_total", 0) > 0
    )

    if code is None:
        return pid, "no_code_block", is_val, is_solved

    # Extract first-example input from model's trace
    stdin_input = extract_input_from_trace(trace_source)

    # Run provider
    try:
        provider = get_runtime_provider()
        provider_trace, status = provider.extract_runtime_from_code(code, stdin_input)
    except Exception as e:
        return pid, "provider_error", is_val, is_solved

    if status.get("timeout"):
        return pid, "provider_timeout", is_val, is_solved
    if not status.get("success"):
        return pid, "provider_error", is_val, is_solved

    # Apply saturation compression to provider trace for SAT comparison
    if use_sat:
        provider_trace = apply_saturation(provider_trace)

    # Extract execution paths
    model_path = extract_execution_path(trace_source)
    prov_path = extract_execution_path(provider_trace)

    # Extract program outputs
    model_out = extract_program_output(trace_source)
    prov_out = extract_program_output(provider_trace)

    if model_path == prov_path:
        if model_out is not None and prov_out is not None and model_out == prov_out:
            return pid, "full_match", is_val, is_solved
        else:
            return pid, "partial_match", is_val, is_solved
    else:
        return pid, "path_mismatch", is_val, is_solved


# ─────────────────────────────────────────────────────────────────────────────
# Per-model analysis
# ─────────────────────────────────────────────────────────────────────────────

CATEGORY_ORDER = [
    "full_match", "partial_match", "path_mismatch",
    "provider_timeout", "provider_error", "no_code_block",
]

def run_model(results_path, use_sat, label, cache_path):
    """Run fidelity analysis for one model. Uses cache if available."""
    if cache_path.exists():
        print(f"  Loading cached results from {cache_path}")
        with open(cache_path) as f:
            return json.load(f)

    with open(results_path) as f:
        data = json.load(f)

    print(f"  Running {len(data)} entries with {WORKERS} workers (use_sat={use_sat})...")
    args_list = [(entry, use_sat) for entry in data]

    results = {}
    done = 0
    with ThreadPoolExecutor(max_workers=WORKERS) as executor:
        futures = {executor.submit(categorize_entry, args): args[0].get("problem_id") for args in args_list}
        for future in as_completed(futures):
            try:
                pid, cat, is_val, is_solved = future.result()
                results[str(pid)] = {"cat": cat, "is_val": is_val, "is_solved": is_solved}
            except Exception as e:
                pid = futures[future]
                results[str(pid)] = {"cat": "provider_error", "is_val": str(pid) in VAL_PIDS, "is_solved": False}
            done += 1
            if done % 50 == 0:
                print(f"    {done}/{len(data)} done")

    with open(cache_path, "w") as f:
        json.dump(results, f)
    print(f"  Cached to {cache_path}")
    return results


def aggregate(results_dict):
    cats = {}
    for pid, info in results_dict.items():
        cat = info["cat"]
        if cat not in cats:
            cats[cat] = {"total": 0, "val": 0, "solved": 0, "val_solved": 0}
        cats[cat]["total"] += 1
        cats[cat]["solved"] += int(info["is_solved"])
        if info["is_val"]:
            cats[cat]["val"] += 1
            cats[cat]["val_solved"] += int(info["is_solved"])
    return cats


# ─────────────────────────────────────────────────────────────────────────────
# Models
# ─────────────────────────────────────────────────────────────────────────────

MODELS = {
    "RUNTIME_TRUNC_ep7": {
        "path": BASE / "codeforces_results/runtime_truncated_think/fixed/lora/1-gpu/llama31-8b/runtime_truncated/"
                "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_runtime_truncated_think_lora_32_32_lr_3e-5_bs_32_ep_7_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/"
                "checkpoint-1519/results.json",
        "use_sat": False,
        "label": "RUNTIME_TRUNC single-step ep=7 (checkpoint-1519)",
        "cache": OUTPUT_DIR / "runtime_trunc_fidelity_cache.json",
    },
    "RUNTIME_SAT_two_step_ep5": {
        "path": BASE / "codeforces_results/runtime_saturated_think_two_step/fixed/lora/1-gpu/llama31-8b/runtime_saturated/"
                "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_runtime_saturated_two_step_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/"
                "checkpoint-1085/results.json",
        "use_sat": True,
        "label": "RUNTIME_SAT two-step ep=5 (checkpoint-1085)",
        "cache": OUTPUT_DIR / "runtime_sat_fidelity_cache.json",
    },
}

DISPLAY = {
    "full_match":       "Full match (path + output = provider)",
    "partial_match":    "Partial match (path correct, output differs)",
    "path_mismatch":    "Path mismatch (execution path diverges)",
    "provider_timeout": "Provider timeout (120s)",
    "provider_error":   "Provider error",
    "no_code_block":    "No code block",
}

all_results = {}

for model_key, info in MODELS.items():
    print(f"\n{'='*60}")
    print(f"Analyzing: {info['label']}")

    raw = run_model(info["path"], info["use_sat"], info["label"], info["cache"])
    cats = aggregate(raw)
    all_results[model_key] = {"label": info["label"], "categories": cats}

    total = sum(v["total"] for v in cats.values())
    print(f"\n  {'Category':<45} {'Total':>6} {'Val':>5} {'Val%':>7} {'Solved':>7} {'VSolv':>6}")
    print(f"  {'-'*80}")
    for cat in CATEGORY_ORDER:
        if cat not in cats:
            continue
        c = cats[cat]
        pct = c["val"] / c["total"] * 100 if c["total"] > 0 else 0
        print(f"  {DISPLAY[cat]:<45} {c['total']:>6} {c['val']:>5} {pct:>6.1f}% {c['solved']:>7} {c['val_solved']:>6}")
    print(f"  {'TOTAL':<45} {total:>6}")


# ─────────────────────────────────────────────────────────────────────────────
# Update fidelity_val_report.md
# ─────────────────────────────────────────────────────────────────────────────

BASE_RATE = 281 / 422 * 100

report_path = OUTPUT_DIR / "fidelity_val_report.md"
with open(report_path) as f:
    content = f.read()

# Build replacement blocks for each runtime model
for model_key, info in all_results.items():
    label = info["label"]
    cats = info["categories"]

    table_lines = [
        f"| Category | Total | Val | Val% | Solved | Val solved |",
        f"|----------|------:|----:|-----:|-------:|----------:|",
    ]
    for cat in CATEGORY_ORDER:
        if cat not in cats:
            continue
        c = cats[cat]
        display = DISPLAY[cat]
        val_pct = c["val"] / c["total"] * 100 if c["total"] > 0 else 0
        flag = " ←" if abs(val_pct - BASE_RATE) > 10 else ""
        table_lines.append(
            f"| {display} | {c['total']} | {c['val']} | {val_pct:.1f}%{flag} "
            f"| {c['solved']} | {c['val_solved']} |"
        )
    total = sum(v["total"] for v in cats.values())
    val_total = sum(v["val"] for v in cats.values())
    table_lines.append(
        f"| **Total** | **{total}** | **{val_total}** | **{val_total/total*100:.1f}%** | | |"
    )

    new_section = f"## {label}\n\n" + "\n".join(table_lines) + "\n"

    # Replace the old section (which had the simplified table + note)
    # Match from ## {label} to the next ## or end
    pattern = re.compile(
        rf"## {re.escape(label)}\n.*?(?=\n## |\Z)",
        re.DOTALL
    )
    if pattern.search(content):
        content = pattern.sub(new_section, content)
    else:
        content += "\n" + new_section

# Remove old "RUNTIME fidelity requires..." notes if any remain
content = re.sub(
    r"> Full runtime fidelity.*?is not fully reproduced here\.\n?",
    "",
    content,
    flags=re.DOTALL,
)

with open(report_path, "w") as f:
    f.write(content)

print(f"\nUpdated {report_path}")
