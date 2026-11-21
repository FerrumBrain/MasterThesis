#!/usr/bin/env python3
"""
Comprehensive CAST evaluation analysis script.
Analyzes 4 CAST checkpoints + NONE baseline on Codeforces benchmark.
"""

import json
import re
import sys
import traceback
from pathlib import Path
from typing import Optional

sys.path.insert(0, "/Users/Timur.Kudashev/PycharmProjects/MasterThesis")

# ─── Dataset loading ────────────────────────────────────────────────────────

from datasets import load_dataset

print("Loading codeforces test dataset...")
cf_ds = load_dataset("open-r1/codeforces", "verifiable", split="test")
# Build index→rating map (problem_id in results.json = index into this dataset)
idx_to_rating = {i: cf_ds[i]["rating"] for i in range(len(cf_ds))}
print(f"  {len(idx_to_rating)} problems loaded")

# ─── AST provider (for CAST quality analysis) ────────────────────────────────

from configs.ast_config.ast_config import ASTConfig
from src.context_providers.ast_provider import ASTContextProvider

config = ASTConfig(
    "/Users/Timur.Kudashev/PycharmProjects/MasterThesis/configs/ast_config/compressed_ast_config.yaml"
)
provider = ASTContextProvider(config)
print("AST provider loaded")

# ─── Model definitions ───────────────────────────────────────────────────────

BASE = "/Users/Timur.Kudashev/PycharmProjects/MasterThesis/codeforces_results"

CAST_MODELS = [
    {
        "name": "CAST rank16 alpha32 lr1e-5 ep3 ckpt681",
        "short": "cast_r16_lr1e-5_ep3",
        "rank": 16,
        "alpha": 32,
        "lr": 1e-5,
        "epochs": 3,
        "checkpoint": 681,
        "path": f"{BASE}/cast_think/fixed/lora/1-gpu/llama31/cast/"
                "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_cast_think_lora_16_32_lr_1e-5_bs_32_ep_3_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/"
                "checkpoint-681/results.json",
    },
    {
        "name": "CAST rank16 alpha32 lr3e-5 ep2 ckpt454 (BEST)",
        "short": "cast_r16_lr3e-5_ep2_BEST",
        "rank": 16,
        "alpha": 32,
        "lr": 3e-5,
        "epochs": 2,
        "checkpoint": 454,
        "path": f"{BASE}/cast_think/fixed/lora/1-gpu/llama31/cast/"
                "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_cast_think_lora_16_32_lr_3e-5_bs_32_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/"
                "checkpoint-454/results.json",
    },
    {
        "name": "CAST rank32 alpha32 lr1e-5 ep3 ckpt681",
        "short": "cast_r32_lr1e-5_ep3",
        "rank": 32,
        "alpha": 32,
        "lr": 1e-5,
        "epochs": 3,
        "checkpoint": 681,
        "path": f"{BASE}/cast_think/fixed/lora/1-gpu/llama31/cast/"
                "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_cast_think_lora_32_32_lr_1e-5_bs_32_ep_3_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/"
                "checkpoint-681/results.json",
    },
    {
        "name": "CAST rank32 alpha32 lr3e-6 ep5 ckpt1135",
        "short": "cast_r32_lr3e-6_ep5",
        "rank": 32,
        "alpha": 32,
        "lr": 3e-6,
        "epochs": 5,
        "checkpoint": 1135,
        "path": f"{BASE}/cast_think/fixed/lora/1-gpu/llama31/cast/"
                "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_cast_think_lora_32_32_lr_3e-6_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/"
                "checkpoint-1135/results.json",
    },
]

BASELINE = {
    "name": "NONE rank32 alpha32 lr3e-5 ep2 ckpt456 (baseline)",
    "short": "none_r32_lr3e-5_ep2",
    "rank": 32,
    "alpha": 32,
    "lr": 3e-5,
    "epochs": 2,
    "checkpoint": 456,
    "path": f"{BASE}/none_no_think/fixed/lora/1-gpu/llama31/sonnet/"
            "llama31-8b-lora_expanded_merged_synthetic_successful_train_ascii_none_nothink_lora_32_32_lr_3e-5_bs_32_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/"
            "checkpoint-456/results.json",
}

# ─── Helpers ─────────────────────────────────────────────────────────────────

RATING_BUCKETS = [
    ("<=800", lambda r: r <= 800),
    ("801-1000", lambda r: 801 <= r <= 1000),
    ("1001-1200", lambda r: 1001 <= r <= 1200),
    ("1201-1500", lambda r: 1201 <= r <= 1500),
    ("1501-1800", lambda r: 1501 <= r <= 1800),
    ("1801-2000", lambda r: 1801 <= r <= 2000),
    (">2000", lambda r: r > 2000),
]


def extract_reasoning_and_code(output: str):
    """Split output into reasoning (before ```python) and code (inside ```python...```)."""
    if "```python" in output:
        idx = output.index("```python")
        reasoning = output[:idx].strip()
        code_block = output[idx:]
        # Extract code content
        code_match = re.search(r"```python\s*(.*?)(?:```|$)", code_block, re.DOTALL)
        code = code_match.group(1).strip() if code_match else ""
        return reasoning, code
    else:
        return output.strip(), None


def try_parse_json(text: str) -> Optional[dict | list]:
    """Try to parse text as JSON, stripping markdown code fences."""
    text = text.strip()
    # Strip ```json ... ``` fences
    if text.startswith("```json"):
        text = text[7:]
    if text.startswith("```"):
        text = text[3:]
    if text.endswith("```"):
        text = text[:-3]
    text = text.strip()
    try:
        return json.loads(text)
    except Exception:
        return None


def is_cast_structure(parsed) -> bool:
    """Check if parsed JSON looks like a valid CAST structure."""
    if parsed is None:
        return False
    if isinstance(parsed, list):
        # Array of nodes — check first node
        if len(parsed) == 0:
            return True  # empty is valid
        first = parsed[0]
        if isinstance(first, dict) and "node_type" in first:
            return True
    if isinstance(parsed, dict):
        # Single node
        if "node_type" in parsed:
            return True
        # Some other dict structure
    return False


def analyze_model(model_def: dict, is_cast: bool = True) -> dict:
    """Run full analysis on a single model results file."""
    path = model_def["path"]
    print(f"\nAnalyzing: {model_def['name']}")
    print(f"  Path: {path}")

    with open(path) as f:
        records = json.load(f)

    n = len(records)
    print(f"  {n} records")

    # ── Basic stats ──
    solved = 0
    total_passed = 0
    total_tests = 0
    no_code_block = 0
    empty_output = 0

    # ── Reasoning stats (CAST only) ──
    reasoning_nonempty = 0
    reasoning_valid_json = 0
    reasoning_is_cast = 0
    reasoning_empty_but_code = 0

    # ── Rating buckets ──
    bucket_stats = {name: {"solved": 0, "total": 0} for name, _ in RATING_BUCKETS}

    per_record = []

    for rec in records:
        pid = int(rec["problem_id"])
        tp = rec["tests_passed"]
        tt = rec["tests_total"]
        output = rec.get("output", "")

        # Solve / pass
        is_solved = (tt > 0) and (tp == tt)
        if is_solved:
            solved += 1
        total_passed += tp
        total_tests += tt

        # Code block
        has_code = "```python" in output
        if not has_code:
            no_code_block += 1
        if not output.strip():
            empty_output += 1

        # Rating bucket
        rating = idx_to_rating.get(pid)
        if rating is not None:
            for bucket_name, bucket_fn in RATING_BUCKETS:
                if bucket_fn(rating):
                    bucket_stats[bucket_name]["total"] += 1
                    if is_solved:
                        bucket_stats[bucket_name]["solved"] += 1
                    break

        # Reasoning analysis (CAST models only)
        reasoning_text = ""
        code_text = None
        if is_cast:
            reasoning_text, code_text = extract_reasoning_and_code(output)

            r_nonempty = bool(reasoning_text)
            r_parsed = try_parse_json(reasoning_text) if r_nonempty else None
            r_valid_json = r_parsed is not None
            r_is_cast = is_cast_structure(r_parsed)

            if r_nonempty:
                reasoning_nonempty += 1
            if r_valid_json:
                reasoning_valid_json += 1
            if r_is_cast:
                reasoning_is_cast += 1
            if not r_nonempty and has_code:
                reasoning_empty_but_code += 1

            per_record.append(
                {
                    "pid": pid,
                    "solved": is_solved,
                    "has_code": has_code,
                    "reasoning": reasoning_text,
                    "code": code_text,
                    "r_nonempty": r_nonempty,
                    "r_valid_json": r_valid_json,
                    "r_is_cast": r_is_cast,
                    "rating": rating,
                }
            )

    solve_rate = solved / n if n > 0 else 0.0
    pass_rate = total_passed / total_tests if total_tests > 0 else 0.0
    no_code_rate = no_code_block / n if n > 0 else 0.0
    empty_rate = empty_output / n if n > 0 else 0.0

    by_rating = {}
    for bucket_name, _ in RATING_BUCKETS:
        bdata = bucket_stats[bucket_name]
        bn = bdata["total"]
        bs = bdata["solved"]
        by_rating[bucket_name] = {
            "solve_rate": bs / bn if bn > 0 else 0.0,
            "n": bn,
            "solved": bs,
        }

    result = {
        "name": model_def["name"],
        "short": model_def["short"],
        "rank": model_def["rank"],
        "alpha": model_def.get("alpha", None),
        "lr": model_def["lr"],
        "epochs": model_def["epochs"],
        "checkpoint": model_def["checkpoint"],
        "n_problems": n,
        "solved": solved,
        "solve_rate": round(solve_rate, 4),
        "pass_rate": round(pass_rate, 4),
        "no_code_block_rate": round(no_code_rate, 4),
        "empty_output_rate": round(empty_rate, 4),
        "by_rating": by_rating,
    }

    if is_cast:
        result["reasoning_nonempty_rate"] = round(reasoning_nonempty / n, 4)
        result["reasoning_valid_json_rate"] = round(reasoning_valid_json / n, 4)
        result["reasoning_is_cast_rate"] = round(reasoning_is_cast / n, 4)
        result["reasoning_empty_but_code_rate"] = round(reasoning_empty_but_code / n, 4)
        result["_per_record"] = per_record

    print(
        f"  solve_rate={solve_rate:.2%}, pass_rate={pass_rate:.2%}, "
        f"no_code={no_code_rate:.2%}, empty={empty_rate:.2%}"
    )
    if is_cast:
        print(
            f"  reasoning: nonempty={reasoning_nonempty/n:.2%}, valid_json={reasoning_valid_json/n:.2%}, "
            f"is_cast={reasoning_is_cast/n:.2%}"
        )

    return result


# ─── Analyze all models ───────────────────────────────────────────────────────

print("\n" + "=" * 70)
print("Analyzing CAST models")
print("=" * 70)

cast_results = []
for mdef in CAST_MODELS:
    res = analyze_model(mdef, is_cast=True)
    cast_results.append(res)

print("\n" + "=" * 70)
print("Analyzing NONE baseline")
print("=" * 70)
baseline_result = analyze_model(BASELINE, is_cast=False)

# ─── CAST quality analysis (best model only) ─────────────────────────────────

print("\n" + "=" * 70)
print("CAST Quality Analysis (Best Model)")
print("=" * 70)

# Best model = rank16, lr=3e-5, ep=2, checkpoint-454
best_model_result = None
for r in cast_results:
    if "BEST" in r["name"]:
        best_model_result = r
        break

assert best_model_result is not None

per_record = best_model_result["_per_record"]
n_total = len(per_record)

exact_match_count = 0
valid_json_mismatch_count = 0
non_json_reasoning_count = 0
empty_reasoning_count = 0
no_code_count = 0
parse_error_count = 0

mismatch_cases = []

print(f"Processing {n_total} records for CAST quality analysis...")

for i, rec in enumerate(per_record):
    if i % 50 == 0:
        print(f"  [{i}/{n_total}]")

    reasoning = rec["reasoning"]
    code = rec["code"]

    # No code block
    if not rec["has_code"] or code is None:
        no_code_count += 1
        continue

    # Empty reasoning
    if not reasoning:
        empty_reasoning_count += 1
        continue

    # Try to parse model's reasoning
    model_cast = try_parse_json(reasoning)
    if model_cast is None:
        non_json_reasoning_count += 1
        continue

    # Compute ground-truth CAST for the model's code
    try:
        gt_result = provider.extract_ast_from_code(code)
        # extract_ast_from_code returns a tuple; first element is the JSON string
        if isinstance(gt_result, tuple):
            gt_json_str = gt_result[0]
        else:
            gt_json_str = gt_result
        gt_cast = json.loads(gt_json_str)
    except Exception as e:
        # Code parse error (syntax error etc.)
        parse_error_count += 1
        continue

    # Compare
    if model_cast == gt_cast:
        exact_match_count += 1
    else:
        valid_json_mismatch_count += 1
        # Collect mismatch details for sample analysis
        if len(mismatch_cases) < 15:
            mismatch_cases.append(
                {
                    "pid": rec["pid"],
                    "solved": rec["solved"],
                    "model_cast": model_cast,
                    "gt_cast": gt_cast,
                    "code_snippet": code[:300],
                }
            )

# Numbers of records that entered each category
n_with_code = n_total - no_code_count
n_with_code_and_reasoning = n_with_code - empty_reasoning_count
n_json_parseable = n_with_code_and_reasoning - non_json_reasoning_count
n_comparable = n_json_parseable - parse_error_count

print(f"\nCAST Quality Summary:")
print(f"  Total records: {n_total}")
print(f"  No code block: {no_code_count}")
print(f"  Empty reasoning (has code): {empty_reasoning_count}")
print(f"  Non-JSON reasoning: {non_json_reasoning_count}")
print(f"  Code parse error: {parse_error_count}")
print(f"  Exact match: {exact_match_count}")
print(f"  Valid JSON but mismatch: {valid_json_mismatch_count}")

# Analyze mismatch patterns
def analyze_mismatch(model_cast, gt_cast) -> str:
    """Produce a brief description of the difference."""
    if type(model_cast) != type(gt_cast):
        return f"type_mismatch: model={type(model_cast).__name__}, gt={type(gt_cast).__name__}"

    if isinstance(model_cast, list) and isinstance(gt_cast, list):
        if len(model_cast) != len(gt_cast):
            return f"length_mismatch: model={len(model_cast)}, gt={len(gt_cast)}"
        # Same length — compare node types
        diffs = []
        for i, (m, g) in enumerate(zip(model_cast, gt_cast)):
            if isinstance(m, dict) and isinstance(g, dict):
                mtype = m.get("node_type", "?")
                gtype = g.get("node_type", "?")
                if mtype != gtype:
                    diffs.append(f"node[{i}].node_type: model={mtype}, gt={gtype}")
                elif m != g:
                    diffs.append(f"node[{i}] same type={mtype} but different content")
        if diffs:
            return "; ".join(diffs[:3])
        return "same_structure_different_values"

    if isinstance(model_cast, dict) and isinstance(gt_cast, dict):
        m_keys = set(model_cast.keys())
        g_keys = set(gt_cast.keys())
        extra = m_keys - g_keys
        missing = g_keys - m_keys
        parts = []
        if extra:
            parts.append(f"extra_keys={extra}")
        if missing:
            parts.append(f"missing_keys={missing}")
        if not parts:
            parts.append("same_keys_different_values")
        return "; ".join(parts)

    return "unknown_mismatch"


pattern_counts = {}
for case in mismatch_cases:
    pattern = analyze_mismatch(case["model_cast"], case["gt_cast"])
    pattern_counts[pattern] = pattern_counts.get(pattern, 0) + 1
    case["mismatch_pattern"] = pattern

# Build complete mismatch patterns by analyzing ALL mismatch data (not just stored 15)
# Re-run but just collect patterns
print("\nAnalyzing mismatch patterns across all mismatches...")
all_patterns = []

# Reload best model data for full pattern analysis
best_path = CAST_MODELS[1]["path"]  # lr=3e-5, ep=2 is index 1
with open(best_path) as f:
    best_records_raw = json.load(f)

pattern_bucket = {}
for rec_raw in best_records_raw:
    output = rec_raw.get("output", "")
    if "```python" not in output:
        continue
    reasoning_text, code_text = extract_reasoning_and_code(output)
    if not reasoning_text or code_text is None:
        continue
    model_cast = try_parse_json(reasoning_text)
    if model_cast is None:
        continue
    try:
        gt_result = provider.extract_ast_from_code(code_text)
        gt_json_str = gt_result[0] if isinstance(gt_result, tuple) else gt_result
        gt_cast = json.loads(gt_json_str)
    except Exception:
        continue
    if model_cast != gt_cast:
        pattern = analyze_mismatch(model_cast, gt_cast)
        pattern_bucket[pattern] = pattern_bucket.get(pattern, 0) + 1

# Sort by frequency
sorted_patterns = sorted(pattern_bucket.items(), key=lambda x: -x[1])
print("Top mismatch patterns:")
for pat, cnt in sorted_patterns[:10]:
    print(f"  [{cnt}] {pat}")

mismatch_pattern_list = [
    f"{pat} ({cnt} cases)" for pat, cnt in sorted_patterns[:10]
]

# ─── Compute rates relative to n_total ───────────────────────────────────────

cast_quality = {
    "model": best_model_result["name"],
    "n_analyzed": n_total,
    "n_with_code": n_with_code,
    "n_with_code_and_nonempty_reasoning": n_with_code_and_reasoning,
    "n_json_parseable_reasoning": n_json_parseable,
    "n_comparable_gt": n_comparable,
    "exact_match_count": exact_match_count,
    "valid_json_mismatch_count": valid_json_mismatch_count,
    "non_json_reasoning_count": non_json_reasoning_count,
    "empty_reasoning_count": empty_reasoning_count,
    "no_code_count": no_code_count,
    "parse_error_count": parse_error_count,
    # Rates relative to n_total
    "exact_match_rate": round(exact_match_count / n_total, 4),
    "valid_json_but_mismatch_rate": round(valid_json_mismatch_count / n_total, 4),
    "non_json_reasoning_rate": round(non_json_reasoning_count / n_total, 4),
    "empty_reasoning_rate": round(empty_reasoning_count / n_total, 4),
    "no_code_rate": round(no_code_count / n_total, 4),
    # Rates relative to comparable (has code + nonempty reasoning + parseable)
    "exact_match_rate_of_comparable": round(
        exact_match_count / n_comparable if n_comparable > 0 else 0.0, 4
    ),
    "mismatch_rate_of_comparable": round(
        valid_json_mismatch_count / n_comparable if n_comparable > 0 else 0.0, 4
    ),
    "mismatch_patterns": mismatch_pattern_list,
    "mismatch_sample_cases": [
        {
            "pid": c["pid"],
            "solved": c["solved"],
            "pattern": c["mismatch_pattern"],
            "code_snippet": c["code_snippet"],
            "model_cast_snippet": str(c["model_cast"])[:300],
            "gt_cast_snippet": str(c["gt_cast"])[:300],
        }
        for c in mismatch_cases[:5]
    ],
}

# ─── Assemble final output ────────────────────────────────────────────────────

# Remove _per_record from cast_results before serializing
for r in cast_results:
    r.pop("_per_record", None)

output_data = {
    "models": cast_results,
    "baseline": baseline_result,
    "cast_quality": cast_quality,
    "summary_table": {
        "headers": ["Model", "Solved", "Solve%", "Pass%", "NoCode%", "ReasoningNonempty%", "ValidJSON%"],
        "rows": [
            [
                r["short"],
                r["solved"],
                f"{r['solve_rate']:.2%}",
                f"{r['pass_rate']:.2%}",
                f"{r['no_code_block_rate']:.2%}",
                f"{r.get('reasoning_nonempty_rate', 'N/A'):.2%}" if isinstance(r.get('reasoning_nonempty_rate'), float) else "N/A",
                f"{r.get('reasoning_valid_json_rate', 'N/A'):.2%}" if isinstance(r.get('reasoning_valid_json_rate'), float) else "N/A",
            ]
            for r in cast_results + [baseline_result]
        ],
    },
}

output_path = "/Users/Timur.Kudashev/PycharmProjects/MasterThesis/cast_analysis_results.json"
with open(output_path, "w") as f:
    json.dump(output_data, f, indent=2, default=str)

print(f"\n\nResults written to: {output_path}")

# ─── Print summary table ──────────────────────────────────────────────────────

print("\n" + "=" * 70)
print("SUMMARY TABLE")
print("=" * 70)
print(f"{'Model':<30} {'Solved':>6} {'Solve%':>7} {'Pass%':>7} {'NoCode%':>8}")
print("-" * 70)
for r in cast_results:
    print(
        f"{r['short']:<30} {r['solved']:>6} {r['solve_rate']:>7.2%} "
        f"{r['pass_rate']:>7.2%} {r['no_code_block_rate']:>8.2%}"
    )
print("-" * 70)
br = baseline_result
print(
    f"{br['short']:<30} {br['solved']:>6} {br['solve_rate']:>7.2%} "
    f"{br['pass_rate']:>7.2%} {br['no_code_block_rate']:>8.2%}"
)

print("\n" + "=" * 70)
print("REASONING QUALITY (CAST models)")
print("=" * 70)
print(f"{'Model':<30} {'Nonempty%':>10} {'ValidJSON%':>11} {'IsCASTStr%':>11}")
print("-" * 70)
for r in cast_results:
    print(
        f"{r['short']:<30} "
        f"{r.get('reasoning_nonempty_rate', 0):>10.2%} "
        f"{r.get('reasoning_valid_json_rate', 0):>11.2%} "
        f"{r.get('reasoning_is_cast_rate', 0):>11.2%}"
    )

print("\n" + "=" * 70)
print("BY RATING BUCKET")
print("=" * 70)
bucket_names = [b[0] for b in RATING_BUCKETS]
header = f"{'Model':<30}" + "".join(f" {b:>12}" for b in bucket_names)
print(header)
print("-" * (30 + 13 * len(bucket_names)))
for r in cast_results + [baseline_result]:
    row = f"{r['short']:<30}"
    for b in bucket_names:
        bdata = r["by_rating"].get(b, {})
        n = bdata.get("n", 0)
        sr = bdata.get("solve_rate", 0.0)
        if n > 0:
            row += f" {sr:.0%}({n}):>12"
        else:
            row += f" {'N/A':>12}"
    print(row)

print("\n" + "=" * 70)
print("CAST QUALITY ANALYSIS (Best Model)")
print("=" * 70)
cq = cast_quality
print(f"Model: {cq['model']}")
print(f"Total samples analyzed: {cq['n_analyzed']}")
print(f"  - Has code block: {cq['n_with_code']} ({cq['n_with_code']/cq['n_analyzed']:.1%})")
print(f"  - Has code + nonempty reasoning: {cq['n_with_code_and_nonempty_reasoning']} ({cq['n_with_code_and_nonempty_reasoning']/cq['n_analyzed']:.1%})")
print(f"  - Has code + valid JSON reasoning: {cq['n_json_parseable_reasoning']} ({cq['n_json_parseable_reasoning']/cq['n_analyzed']:.1%})")
print(f"  - Comparable (GT parseable too): {cq['n_comparable_gt']} ({cq['n_comparable_gt']/cq['n_analyzed']:.1%})")
print(f"Exact match rate (of total): {cq['exact_match_rate']:.2%}")
print(f"Exact match rate (of comparable): {cq['exact_match_rate_of_comparable']:.2%}")
print(f"Valid JSON but mismatched (of total): {cq['valid_json_but_mismatch_rate']:.2%}")
print(f"Non-JSON reasoning (of total): {cq['non_json_reasoning_rate']:.2%}")
print(f"Empty reasoning (of total): {cq['empty_reasoning_rate']:.2%}")
print(f"No code block (of total): {cq['no_code_rate']:.2%}")
print("\nTop mismatch patterns:")
for p in cq["mismatch_patterns"]:
    print(f"  - {p}")

print("\nDone.")
