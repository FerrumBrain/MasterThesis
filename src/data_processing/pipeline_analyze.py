"""
Analyse the processed HF datasets and the final ShareGPT JSON files.

Checks:
  • HF datasets: row counts, column presence, null/empty fields,
    runtime status error rates, token-length distributions
  • ShareGPT JSON: sample counts, field presence, non-ASCII residuals,
    conversation structure, empty assistant answers, duplicate system prompts

Writes a markdown report to  data/codeforces/pipeline_report.md

Usage (from repo root):
    uv run python src/data_processing/pipeline_analyze.py
"""

from __future__ import annotations

import json
import logging
import os
from collections import Counter, defaultdict
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
)
log = logging.getLogger(__name__)

# ── Paths ─────────────────────────────────────────────────────────────────────

PROCESSED_DIR = Path("data/codeforces/processed")
FINAL_DIR = Path("data/codeforces/final")
REPORT_PATH = Path("data/codeforces/pipeline_report.md")

BASE_NAMES = [
    "self_repair_merged_successful_train",
    "self_repair_successful_test",
]

PROCESSED_SUFFIXES = [
    "+ast+cast",
    "+ast+cast+runtime",
    "+ast+cast+runtime+compressed",
]

REASONING_GROUPS = [
    ("+ast+cast",                    ["NONE", "NL", "AST", "CAST"]),
    ("+ast+cast+runtime",            ["RUNTIME", "RUNTIME_VARS"]),
    ("+ast+cast+runtime+compressed", ["RUNTIME_TRUNCATED", "RUNTIME_LOOPS",
                                      "RUNTIME_SATURATED", "RUNTIME_COMBINED"]),
]

ADD_NO_THINK = True


# ── Helpers ───────────────────────────────────────────────────────────────────

def _pct(value: float, total: int) -> str:
    if total == 0:
        return "n/a"
    return f"{100 * value / total:.1f}%"


def has_non_ascii(text: str) -> bool:
    return any(ord(c) > 127 for c in text)


def rough_token_count(text: str) -> int:
    """Very rough token estimate: len(text) / 4."""
    return len(text) // 4


# ── HF dataset analysis ───────────────────────────────────────────────────────

def analyse_hf_dataset(ds_path: Path) -> dict:
    from src.utils import load_dataset  # avoid top-level import issue

    result: dict = {"path": str(ds_path), "exists": False}

    if not ds_path.exists():
        return result

    result["exists"] = True
    try:
        ds = load_dataset(str(ds_path), "hf")
    except Exception as e:
        result["load_error"] = str(e)
        return result

    n = len(ds)
    result["n_rows"] = n
    result["columns"] = list(ds.column_names)

    issues: list[str] = []

    # Check required columns
    required_cols = ["source"]
    for col in required_cols:
        if col not in ds.column_names:
            issues.append(f"Missing required column: {col}")

    # Check nulls / empties in key columns
    text_cols = [c for c in ds.column_names
                 if hasattr(ds.features[c], 'dtype') and ds.features[c].dtype == "string"]
    null_counts: dict[str, int] = {}
    for col in text_cols:
        nulls = sum(1 for row in ds if not row.get(col))
        if nulls:
            null_counts[col] = nulls
            issues.append(f"Column '{col}': {nulls}/{n} null/empty ({_pct(nulls, n)})")

    result["null_counts"] = null_counts

    # Runtime status analysis
    # Field format: {"success": true/false, "timeout": false, "error": null|"..."}
    if "runtime_status" in ds.column_names:
        ok, fail, timeout, parse_err = 0, 0, 0, 0
        for row in ds:
            try:
                s = json.loads(row["runtime_status"] or "{}")
                if s.get("success"):
                    ok += 1
                elif s.get("timeout"):
                    timeout += 1
                else:
                    fail += 1
            except Exception:
                parse_err += 1
        result["runtime_status_counts"] = {"success": ok, "fail": fail, "timeout": timeout, "parse_error": parse_err}
        errors = fail + timeout + parse_err
        if errors:
            issues.append(f"Runtime errors: {errors}/{n} ({_pct(errors, n)}) — fail={fail}, timeout={timeout}")

    if "runtime_vars_status" in ds.column_names:
        ok_v, fail_v, timeout_v, parse_err_v = 0, 0, 0, 0
        for row in ds:
            try:
                s = json.loads(row["runtime_vars_status"] or "{}")
                if s.get("success"):
                    ok_v += 1
                elif s.get("timeout"):
                    timeout_v += 1
                else:
                    fail_v += 1
            except Exception:
                parse_err_v += 1
        result["runtime_vars_status_counts"] = {"success": ok_v, "fail": fail_v, "timeout": timeout_v, "parse_error": parse_err_v}
        errors_v = fail_v + timeout_v + parse_err_v
        if errors_v:
            issues.append(f"Runtime-vars errors: {errors_v}/{n} ({_pct(errors_v, n)}) — fail={fail_v}, timeout={timeout_v}")

    # Token length stats for runtime columns
    runtime_cols = [c for c in ds.column_names if c.startswith("runtime_data")]
    token_stats: dict[str, dict] = {}
    for col in runtime_cols:
        counts = [rough_token_count(row.get(col) or "") for row in ds]
        arr = sorted(counts)
        total = len(arr)
        token_stats[col] = {
            "mean": int(sum(arr) / total) if total else 0,
            "p50": arr[total // 2] if total else 0,
            "p90": arr[int(total * 0.9)] if total else 0,
            "p99": arr[int(total * 0.99)] if total else 0,
            "max": arr[-1] if total else 0,
            "n_empty": sum(1 for c in arr if c == 0),
        }
    result["token_stats"] = token_stats

    result["issues"] = issues
    return result


# ── ShareGPT JSON analysis ────────────────────────────────────────────────────

def analyse_sharegpt(json_path: Path) -> dict:
    result: dict = {"path": str(json_path), "exists": False}

    if not json_path.exists():
        return result

    result["exists"] = True
    try:
        with open(json_path) as f:
            data = json.load(f)
    except Exception as e:
        result["load_error"] = str(e)
        return result

    n = len(data)
    result["n_samples"] = n
    issues: list[str] = []

    missing_system = sum(1 for s in data if not s.get("system"))
    missing_convs = sum(1 for s in data if not s.get("conversations"))
    bad_structure = sum(
        1 for s in data
        if len(s.get("conversations", [])) < 2
        or s["conversations"][0].get("from") != "user"
        or s["conversations"][1].get("from") != "assistant"
    )

    if missing_system:
        issues.append(f"Missing 'system' field: {missing_system}/{n}")
    if missing_convs:
        issues.append(f"Missing 'conversations' field: {missing_convs}/{n}")
    if bad_structure:
        issues.append(f"Bad conversation structure (not user→assistant): {bad_structure}/{n}")

    empty_user = sum(
        1 for s in data
        if s.get("conversations") and not s["conversations"][0].get("value", "").strip()
    )
    empty_asst = sum(
        1 for s in data
        if len(s.get("conversations", [])) > 1
        and not s["conversations"][1].get("value", "").strip()
    )
    if empty_user:
        issues.append(f"Empty user prompt: {empty_user}/{n}")
    if empty_asst:
        issues.append(f"Empty assistant answer: {empty_asst}/{n}")

    # Non-ASCII residuals
    non_ascii_user = sum(
        1 for s in data
        if s.get("conversations") and has_non_ascii(s["conversations"][0].get("value", ""))
    )
    non_ascii_asst = sum(
        1 for s in data
        if len(s.get("conversations", [])) > 1
        and has_non_ascii(s["conversations"][1].get("value", ""))
    )
    if non_ascii_user:
        issues.append(f"Non-ASCII in user prompt: {non_ascii_user}/{n}")
    if non_ascii_asst:
        issues.append(f"Non-ASCII in assistant answer: {non_ascii_asst}/{n}")

    # Token length stats
    user_lengths = [
        rough_token_count(s["conversations"][0].get("value", ""))
        for s in data if s.get("conversations")
    ]
    asst_lengths = [
        rough_token_count(s["conversations"][1].get("value", ""))
        for s in data if len(s.get("conversations", [])) > 1
    ]

    def stats(arr: list[int]) -> dict:
        if not arr:
            return {}
        arr_s = sorted(arr)
        t = len(arr_s)
        return {
            "mean": int(sum(arr_s) / t),
            "p50": arr_s[t // 2],
            "p90": arr_s[int(t * 0.9)],
            "max": arr_s[-1],
        }

    result["user_token_stats"] = stats(user_lengths)
    result["asst_token_stats"] = stats(asst_lengths)
    result["issues"] = issues
    return result


# ── Report formatting ─────────────────────────────────────────────────────────

def _fmt_hf(info: dict) -> list[str]:
    lines: list[str] = []
    if not info["exists"]:
        lines.append("  **MISSING**")
        return lines
    if "load_error" in info:
        lines.append(f"  **LOAD ERROR**: {info['load_error']}")
        return lines

    lines.append(f"  rows={info['n_rows']}  columns={len(info['columns'])}")
    lines.append(f"  cols: {', '.join(info['columns'])}")

    if info.get("runtime_status_counts"):
        sc = info["runtime_status_counts"]
        lines.append(f"  runtime_status: {sc}")
    if info.get("runtime_vars_status_counts"):
        sv = info["runtime_vars_status_counts"]
        lines.append(f"  runtime_vars_status: {sv}")

    for col, s in info.get("token_stats", {}).items():
        lines.append(
            f"  {col}: mean={s['mean']:,} p50={s['p50']:,} p90={s['p90']:,} "
            f"p99={s['p99']:,} max={s['max']:,} empty={s['n_empty']}"
        )

    issues = info.get("issues", [])
    if issues:
        lines.append(f"  ⚠ Issues ({len(issues)}):")
        for iss in issues:
            lines.append(f"    - {iss}")
    else:
        lines.append("  ✓ No issues detected")
    return lines


def _fmt_sharegpt(info: dict) -> list[str]:
    lines: list[str] = []
    if not info["exists"]:
        lines.append("  **MISSING**")
        return lines
    if "load_error" in info:
        lines.append(f"  **LOAD ERROR**: {info['load_error']}")
        return lines

    lines.append(f"  n={info['n_samples']}")
    us = info.get("user_token_stats", {})
    as_ = info.get("asst_token_stats", {})
    if us:
        lines.append(f"  user  tokens: mean={us.get('mean'):,} p50={us.get('p50'):,} "
                     f"p90={us.get('p90'):,} max={us.get('max'):,}")
    if as_:
        lines.append(f"  asst  tokens: mean={as_.get('mean'):,} p50={as_.get('p50'):,} "
                     f"p90={as_.get('p90'):,} max={as_.get('max'):,}")

    issues = info.get("issues", [])
    if issues:
        lines.append(f"  ⚠ Issues ({len(issues)}):")
        for iss in issues:
            lines.append(f"    - {iss}")
    else:
        lines.append("  ✓ No issues detected")
    return lines


# ── Main ──────────────────────────────────────────────────────────────────────

def run_analysis() -> None:
    report_lines: list[str] = [
        "# Pipeline Analysis Report\n",
        f"Generated from: `src/data_processing/pipeline_analyze.py`\n",
        "",
    ]

    total_issues = 0

    # ── HF datasets ──────────────────────────────────────────────────────────
    report_lines.append("## 1. Processed HF Datasets\n")

    for base in BASE_NAMES:
        for suffix in PROCESSED_SUFFIXES:
            ds_name = base + suffix
            ds_path = PROCESSED_DIR / ds_name
            log.info(f"Analysing HF dataset: {ds_name}")
            info = analyse_hf_dataset(ds_path)
            total_issues += len(info.get("issues", []))
            report_lines.append(f"### `{ds_name}`\n")
            report_lines.extend(_fmt_hf(info))
            report_lines.append("")

    # ── Final ShareGPT files ──────────────────────────────────────────────────
    report_lines.append("## 2. Final ShareGPT Files\n")

    think_suffix = "no" if ADD_NO_THINK else ""
    for suffix, rtypes in REASONING_GROUPS:
        for base in BASE_NAMES:
            src_name = base + suffix
            for rtype in rtypes:
                fname = f"{src_name}_sharegpt_v3_{rtype.lower()}_{think_suffix}think.json"
                json_path = FINAL_DIR / fname
                log.info(f"Analysing ShareGPT file: {fname}")
                info = analyse_sharegpt(json_path)
                total_issues += len(info.get("issues", []))
                report_lines.append(f"### `{fname}`\n")
                report_lines.extend(_fmt_sharegpt(info))
                report_lines.append("")

    # ── Summary ───────────────────────────────────────────────────────────────
    report_lines.insert(2, f"**Total issues found: {total_issues}**\n")

    report_text = "\n".join(report_lines)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report_text, encoding="utf-8")
    log.info(f"Report written to {REPORT_PATH}  ({total_issues} issues)")


if __name__ == "__main__":
    run_analysis()
