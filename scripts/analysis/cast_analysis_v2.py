#!/usr/bin/env python3
"""
CAST Modality Analysis
======================
Best model: CAST two-step r32 lr=3e-5 ep=5 mh=F  →  15/422 (3.55%)

Sections:
  1. Overview stats (solve rate by rating bucket)
  2. CAST generation quality  (ir_output vs provider CAST from code)
  3. Failure mode taxonomy for mismatched CAST
  4. Unique-solve comparison vs raw LLaMA (12) and NONE-FT (22)
  5. CRUXEval: in_free=27.0, out_free=35.625; reasoning analysis
  6. Save all results to analysis_outputs/cast/
"""

from pathlib import Path
import json, re, sys, os, collections
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = str(Path(__file__).resolve().parents[2])
OUT  = f"{ROOT}/analysis_outputs/cast"
os.makedirs(OUT, exist_ok=True)

sys.path.insert(0, ROOT)
from configs.ast_config.ast_config import ASTConfig
from src.context_providers.ast_provider import ASTContextProvider

# ─────────────────────────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────────────────────────
CAST_BEST = (
    f"{ROOT}/codeforces_results/cast_think_two_step/fixed/lora/1-gpu/llama31-8b/cast/"
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_cast_two_step_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/"
    "checkpoint-1135/results.json"
)
RAW_MODEL = (
    f"{ROOT}/codeforces_results/cast_think/fixed/lora/1-gpu/llama31/raw/llama31/1/results.json"
)
NONE_FT = (
    f"{ROOT}/codeforces_results/none_no_think/fixed/lora/1-gpu/llama31/sonnet/"
    "llama31-8b-lora_expanded_merged_synthetic_successful_train_ascii_none_nothink_lora_32_32_lr_3e-5_bs_32_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/"
    "checkpoint-456/results.json"
)
CRUX_IN  = (
    f"{ROOT}/cruxeval_results/input_few_shot_free/think/fixed/lora/1-gpu/llama31-8b/cast/"
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_cast_two_step_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/"
    "checkpoint-1135"
)
CRUX_OUT = (
    f"{ROOT}/cruxeval_results/output_few_shot_free/think/fixed/lora/1-gpu/llama31-8b/cast/"
    "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_cast_two_step_lora_32_32_lr_3e-5_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/"
    "checkpoint-1135"
)

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
cast_provider = ASTContextProvider(
    ASTConfig(f"{ROOT}/configs/ast_config/compressed_ast_config.yaml"))

RATING_BUCKETS = ["<=800", "801-1000", "1001-1200", "1201-1500", "1501-1800", "1801-2000", ">2000"]

def _bucket(r):
    if r is None: return None
    if r <= 800:  return "<=800"
    if r <= 1000: return "801-1000"
    if r <= 1200: return "1001-1200"
    if r <= 1500: return "1201-1500"
    if r <= 1800: return "1501-1800"
    if r <= 2000: return "1801-2000"
    return ">2000"

def load_results(path):
    with open(path) as f:
        d = json.load(f)
    return {int(r["problem_id"]): r for r in d}

def extract_code(output):
    m = re.search(r"```python\s*([\s\S]*?)```", str(output))
    return m.group(1).strip() if m else None

def parse_json_block(text):
    m = re.search(r"```json\s*([\s\S]*?)```", str(text))
    if not m: return None
    try: return json.loads(m.group(1).strip())
    except: return None

def compute_provider_cast(code):
    try:
        result, _ = cast_provider.extract_ast_from_code(code)
        return json.loads(result)
    except: return None

def cast_depth(nodes, key="for_body"):
    """Rough depth: max nesting of for/if/while bodies."""
    if not isinstance(nodes, list): return 0
    mx = 0
    for n in nodes:
        if not isinstance(n, dict): continue
        for sub_key in ["for_body","if_body","else_body","while_body","body"]:
            sub = n.get(sub_key)
            if sub: mx = max(mx, 1 + cast_depth(sub))
    return mx

def node_types(nodes):
    """Flatten all node_type values in a CAST list."""
    if not isinstance(nodes, list): return []
    result = []
    for n in nodes:
        if not isinstance(n, dict): continue
        nt = n.get("node_type")
        if nt: result.append(nt)
        for sub_key in ["for_body","if_body","else_body","while_body","body","orelse"]:
            sub = n.get(sub_key)
            if sub: result.extend(node_types(sub))
    return result

# ─────────────────────────────────────────────────────────────────────────────
# 1. Load data
# ─────────────────────────────────────────────────────────────────────────────
print("Loading results…")
cast_res  = load_results(CAST_BEST)
raw_res   = load_results(RAW_MODEL)
none_res  = load_results(NONE_FT)

with open(f"{ROOT}/test_problem_meta.json") as f:
    meta_list = json.load(f)
meta = {m["idx"]: m for m in meta_list}  # idx → {id, rating, title}
ratings = [meta.get(i, {}).get("rating") for i in range(422)]

# ─────────────────────────────────────────────────────────────────────────────
# 2. CAST generation quality analysis
# ─────────────────────────────────────────────────────────────────────────────
print("Categorising CAST ir_outputs…")
records = []
for idx in range(422):
    r = cast_res[idx]
    ir_raw   = r.get("ir_output", "")
    code_out = r.get("output", "")
    solved   = (r["tests_passed"] == r["tests_total"] and r["tests_total"] > 0)

    code = extract_code(code_out)
    model_cast = parse_json_block(ir_raw)
    prov_cast  = compute_provider_cast(code) if code else None

    if code is None:
        cat = "no_code_block"
    elif model_cast is None:
        cat = "invalid_cast_json"
    elif prov_cast is None:
        cat = "unparseable_code"
    elif model_cast == prov_cast:
        cat = "exact_match"
    else:
        cat = "mismatch"

    # structure mismatch sub-classification
    sub = None
    if cat == "mismatch" and model_cast and prov_cast:
        if len(model_cast) != len(prov_cast):
            sub = "length_mismatch"
        else:
            m_types = node_types(model_cast)
            p_types = node_types(prov_cast)
            if m_types != p_types:
                sub = "node_type_mismatch"
            else:
                sub = "value_mismatch"

    rec = dict(
        idx=idx,
        solved=solved,
        tests_passed=r["tests_passed"],
        tests_total=r["tests_total"],
        category=cat,
        sub_category=sub,
        model_cast=model_cast,
        prov_cast=prov_cast,
        code=code,
        rating=ratings[idx],
        title=meta.get(idx, {}).get("title"),
        cf_id=meta.get(idx, {}).get("id"),
        user_prompt=r.get("user_prompt",""),
        ir_output=ir_raw,
        output=code_out,
    )
    records.append(rec)

# Category counts
cat_counts = collections.Counter(r["category"] for r in records)
sub_counts = collections.Counter(r["sub_category"] for r in records if r["sub_category"])
solved_by_cat = collections.Counter(r["category"] for r in records if r["solved"])
print("Category distribution:", dict(cat_counts))
print("Sub-category (mismatches):", dict(sub_counts))
print("Solved by category:", dict(solved_by_cat))

# ─────────────────────────────────────────────────────────────────────────────
# 3. Solve comparison
# ─────────────────────────────────────────────────────────────────────────────
cast_solved  = {i for i in range(422) if cast_res[i]["tests_passed"] == cast_res[i]["tests_total"] and cast_res[i]["tests_total"] > 0}
raw_solved   = {i for i in range(422) if raw_res[i]["tests_passed"] == raw_res[i]["tests_total"] and raw_res[i]["tests_total"] > 0}
none_solved  = {i for i in range(422) if none_res[i]["tests_passed"] == none_res[i]["tests_total"] and none_res[i]["tests_total"] > 0}

cast_only     = cast_solved - raw_solved - none_solved
raw_only      = raw_solved  - cast_solved
none_only     = none_solved - cast_solved
cast_not_none = cast_solved - none_solved
none_not_cast = none_solved - cast_solved
both_cast_raw = cast_solved & raw_solved
all_three     = cast_solved & raw_solved & none_solved

print(f"\nSolve sets:")
print(f"  CAST: {len(cast_solved)} — {sorted(cast_solved)}")
print(f"  RAW:  {len(raw_solved)}  — {sorted(raw_solved)}")
print(f"  NONE: {len(none_solved)} — {sorted(none_solved)}")
print(f"  CAST only (excl raw+none): {sorted(cast_only)}")
print(f"  RAW only: {sorted(raw_only)}")
print(f"  NONE only (excl cast): {sorted(none_only)}")
print(f"  CAST ∩ RAW: {sorted(both_cast_raw)}")
print(f"  All three: {sorted(all_three)}")

# ─────────────────────────────────────────────────────────────────────────────
# 4. Plots
# ─────────────────────────────────────────────────────────────────────────────

# 4a. Category pie chart
CATS   = ["exact_match", "mismatch", "invalid_cast_json", "no_code_block", "unparseable_code"]
COLORS = ["#70AD47", "#FFC000", "#FF7F7F", "#C00000", "#9B9B9B"]
sizes  = [cat_counts.get(c, 0) for c in CATS]
labels = [f"{c}\n{cat_counts.get(c,0)} ({cat_counts.get(c,0)/422*100:.1f}%)" for c in CATS]

fig, ax = plt.subplots(figsize=(8, 7))
wedges, _ = ax.pie(sizes, colors=COLORS, startangle=90)
ax.legend(wedges, labels, loc="lower center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=9)
ax.set_title("CAST ir_output quality (n=422)\nTwo-step ep=5 mh=F", fontsize=12)
plt.tight_layout()
plt.savefig(f"{OUT}/cast_category_pie.pdf", bbox_inches="tight")
plt.savefig(f"{OUT}/cast_category_pie.png", bbox_inches="tight", dpi=150)
plt.close()
print(f"Saved cast_category_pie")

# 4b. Mismatch sub-type bar
sub_cats = ["length_mismatch", "node_type_mismatch", "value_mismatch"]
sub_vals = [sub_counts.get(c, 0) for c in sub_cats]
fig, ax = plt.subplots(figsize=(7, 4))
bars = ax.bar(sub_cats, sub_vals, color=["#FFC000","#FF7F7F","#ED7D31"])
ax.bar_label(bars, padding=3)
ax.set_ylabel("Count")
ax.set_title("CAST mismatch sub-types\n(among mismatched outputs)", fontsize=11)
plt.tight_layout()
plt.savefig(f"{OUT}/cast_mismatch_subtypes.pdf", bbox_inches="tight")
plt.savefig(f"{OUT}/cast_mismatch_subtypes.png", bbox_inches="tight", dpi=150)
plt.close()
print(f"Saved cast_mismatch_subtypes")

# 4c. Solve rate by rating bucket
def by_rating_solved(solved_set, ratings):
    by = {b: {"solved": 0, "n": 0} for b in RATING_BUCKETS}
    for i, r in enumerate(ratings):
        b = _bucket(r)
        if b:
            by[b]["n"] += 1
            if i in solved_set: by[b]["solved"] += 1
    return by

cast_by = by_rating_solved(cast_solved, ratings)
raw_by  = by_rating_solved(raw_solved, ratings)
none_by = by_rating_solved(none_solved, ratings)

x = np.arange(len(RATING_BUCKETS))
w = 0.25
fig, ax = plt.subplots(figsize=(12, 5))
ax.bar(x - w, [cast_by[b]["solved"] for b in RATING_BUCKETS], w, label="CAST (15)", color="#4472C4")
ax.bar(x,     [raw_by[b]["solved"]  for b in RATING_BUCKETS], w, label="Raw LLaMA (12)", color="#A5A5A5")
ax.bar(x + w, [none_by[b]["solved"] for b in RATING_BUCKETS], w, label="NONE-FT (22)", color="#ED7D31")
ax.set_xticks(x); ax.set_xticklabels(RATING_BUCKETS, rotation=30, ha="right")
ax.set_ylabel("Problems solved"); ax.set_title("Solved count by rating bucket")
ax.legend(); plt.tight_layout()
plt.savefig(f"{OUT}/cast_solve_by_rating.pdf", bbox_inches="tight")
plt.savefig(f"{OUT}/cast_solve_by_rating.png", bbox_inches="tight", dpi=150)
plt.close()
print("Saved cast_solve_by_rating")

# 4d. Category vs solved (stacked bar: solved/failed per category)
fig, ax = plt.subplots(figsize=(9, 4))
cats_order = ["exact_match", "mismatch", "invalid_cast_json", "no_code_block", "unparseable_code"]
solved_counts = [sum(1 for r in records if r["category"]==c and r["solved"]) for c in cats_order]
failed_counts = [cat_counts.get(c,0) - s for c, s in zip(cats_order, solved_counts)]
bars1 = ax.bar(cats_order, solved_counts, label="Solved", color="#70AD47")
bars2 = ax.bar(cats_order, failed_counts, bottom=solved_counts, label="Not solved", color="#FF7F7F")
ax.bar_label(bars1, label_type="center", fmt="%d", fontsize=10)
ax.set_ylabel("Count"); ax.set_title("Solved/not-solved per CAST category")
ax.legend(); plt.tight_layout()
plt.savefig(f"{OUT}/cast_category_vs_solved.pdf", bbox_inches="tight")
plt.savefig(f"{OUT}/cast_category_vs_solved.png", bbox_inches="tight", dpi=150)
plt.close()
print("Saved cast_category_vs_solved")

# ─────────────────────────────────────────────────────────────────────────────
# 5. Detailed failure mode examples
# ─────────────────────────────────────────────────────────────────────────────
def get_example_record(idx):
    r = records[idx]
    return {
        "idx": idx,
        "cf_id": r["cf_id"],
        "title": r["title"],
        "rating": r["rating"],
        "solved": r["solved"],
        "category": r["category"],
        "sub_category": r["sub_category"],
        "model_cast_len": len(r["model_cast"]) if r["model_cast"] else 0,
        "prov_cast_len": len(r["prov_cast"]) if r["prov_cast"] else 0,
        "model_cast_head": json.dumps(r["model_cast"][:3], indent=2) if r["model_cast"] else None,
        "prov_cast_head": json.dumps(r["prov_cast"][:3], indent=2) if r["prov_cast"] else None,
        "code_head": (r["code"] or "")[:600],
        "ir_output_head": (r["ir_output"] or "")[:600],
    }

# Find good examples for each category
examples = {}

# exact_match examples (solved and not solved)
em_solved = [i for i, r in enumerate(records) if r["category"] == "exact_match" and r["solved"]]
em_fail   = [i for i, r in enumerate(records) if r["category"] == "exact_match" and not r["solved"]]
examples["exact_match_solved"] = [get_example_record(i) for i in em_solved[:3]]
examples["exact_match_fail"]   = [get_example_record(i) for i in em_fail[:3]]

# length mismatch examples
lm = [i for i, r in enumerate(records) if r["sub_category"] == "length_mismatch"]
examples["length_mismatch"] = [get_example_record(i) for i in lm[:5]]

# node_type mismatch
ntm = [i for i, r in enumerate(records) if r["sub_category"] == "node_type_mismatch"]
examples["node_type_mismatch"] = [get_example_record(i) for i in ntm[:5]]

# value mismatch
vm = [i for i, r in enumerate(records) if r["sub_category"] == "value_mismatch"]
examples["value_mismatch"] = [get_example_record(i) for i in vm[:5]]

# invalid cast json
icj = [i for i, r in enumerate(records) if r["category"] == "invalid_cast_json"]
examples["invalid_cast_json"] = [get_example_record(i) for i in icj[:5]]

# Cast-only unique solves (CAST solves but neither raw nor none)
examples["cast_only_solves"] = [get_example_record(i) for i in sorted(cast_only)]

# Raw-only solves (raw solves but not cast)
examples["raw_only_solves"] = [get_example_record(i) for i in sorted(raw_only)]

# NONE-only (NONE solves but not CAST)
examples["none_only_solves"] = [get_example_record(i) for i in sorted(none_only)[:10]]

with open(f"{OUT}/examples.json", "w") as f:
    json.dump(examples, f, indent=2, default=str)
print(f"Saved examples.json")

# ─────────────────────────────────────────────────────────────────────────────
# 6. Detailed mismatch analysis: which node types differ
# ─────────────────────────────────────────────────────────────────────────────
mismatch_records = [r for r in records if r["category"] == "mismatch"]
print(f"\nMismatch records: {len(mismatch_records)}")

# Length distribution: model CAST vs provider CAST
model_lens = [len(r["model_cast"]) for r in mismatch_records]
prov_lens  = [len(r["prov_cast"])  for r in mismatch_records]
len_diffs  = [ml - pl for ml, pl in zip(model_lens, prov_lens)]

print(f"Model CAST length: mean={np.mean(model_lens):.1f}, median={np.median(model_lens):.1f}")
print(f"Provider CAST length: mean={np.mean(prov_lens):.1f}, median={np.median(prov_lens):.1f}")
print(f"Length diff (model-prov): mean={np.mean(len_diffs):.1f}, median={np.median(len_diffs):.1f}")
print(f"Model longer than prov: {sum(1 for d in len_diffs if d>0)}/{len(len_diffs)}")
print(f"Model shorter: {sum(1 for d in len_diffs if d<0)}/{len(len_diffs)}")
print(f"Same length: {sum(1 for d in len_diffs if d==0)}/{len(len_diffs)}")

# For exact match records, similar stats
em_records = [r for r in records if r["category"] == "exact_match"]
em_lens = [len(r["model_cast"]) for r in em_records if r["model_cast"]]
print(f"\nExact match CAST length: mean={np.mean(em_lens) if em_lens else 0:.1f}")

# Node type distributions in model vs provider
all_model_types = collections.Counter()
all_prov_types  = collections.Counter()
for r in mismatch_records:
    all_model_types.update(node_types(r["model_cast"] or []))
    all_prov_types.update(node_types(r["prov_cast"] or []))

print(f"\nTop model node types (mismatches):")
for t, c in all_model_types.most_common(10): print(f"  {t}: {c}")
print(f"\nTop provider node types (mismatches):")
for t, c in all_prov_types.most_common(10): print(f"  {t}: {c}")

# Length histogram
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].hist(model_lens, bins=20, alpha=0.7, label="Model CAST", color="#4472C4")
axes[0].hist(prov_lens, bins=20, alpha=0.7, label="Provider CAST", color="#ED7D31")
axes[0].set_xlabel("Top-level node count"); axes[0].set_ylabel("Frequency")
axes[0].set_title("CAST length distribution (mismatches)"); axes[0].legend()

axes[1].hist(len_diffs, bins=20, color="#9DC3E6")
axes[1].axvline(0, color="red", linestyle="--")
axes[1].set_xlabel("Length diff (model − provider)"); axes[1].set_ylabel("Frequency")
axes[1].set_title("Model CAST length bias vs provider")
plt.tight_layout()
plt.savefig(f"{OUT}/cast_length_distribution.pdf", bbox_inches="tight")
plt.savefig(f"{OUT}/cast_length_distribution.png", bbox_inches="tight", dpi=150)
plt.close()
print("Saved cast_length_distribution")

# ─────────────────────────────────────────────────────────────────────────────
# 7. CRUXEval analysis
# ─────────────────────────────────────────────────────────────────────────────
print("\n=== CRUXEval analysis ===")

with open(f"{CRUX_IN}/scored_results.json") as f:
    crux_in_scores = json.load(f)
with open(f"{CRUX_OUT}/scored_results.json") as f:
    crux_out_scores = json.load(f)
with open(f"{CRUX_IN}/prompts_and_responses.json") as f:
    crux_in_pr = json.load(f)
with open(f"{CRUX_OUT}/prompts_and_responses.json") as f:
    crux_out_pr = json.load(f)

print(f"in_free  pass@1: {crux_in_scores['pass_at_1']:.2f}%")
print(f"out_free pass@1: {crux_out_scores['pass_at_1']:.2f}%")

# Analyze reasoning patterns in responses
def analyze_reasoning(responses_dict, label):
    cast_keywords  = ["cast", "compressed ast", "compressed_ast", "ast_json", "node_type"]
    ast_keywords   = ["ast sketch", "abstract syntax", "ast representation", "ast analysis"]
    trace_keywords = ["trace", "execution trace", "simulate", "step by step", "line by line"]
    nl_keywords    = ["step 1", "step 2", "step-by-step", "let me analyze", "let's analyze", "first,"]

    n = len(responses_dict)
    counts = {"cast": 0, "ast": 0, "trace": 0, "nl": 0, "other": 0}
    cast_correct = 0
    cast_total   = 0

    # scored info: raw_scored_generations  →  sample_id → [True/False, ...]
    scored = crux_in_scores if label == "input" else crux_out_scores
    raw_scored = scored.get("raw_scored_generations", {})

    samples = []
    for k, v in responses_dict.items():
        resp = v.get("response", "").lower()
        used_cast  = any(kw in resp for kw in cast_keywords)
        used_ast   = any(kw in resp for kw in ast_keywords)
        used_trace = any(kw in resp for kw in trace_keywords)
        used_nl    = any(kw in resp for kw in nl_keywords)

        is_correct = False
        sc = raw_scored.get(k, [])
        if sc: is_correct = bool(sc[0])

        if used_cast:
            counts["cast"] += 1
            cast_total += 1
            if is_correct: cast_correct += 1
        elif used_ast:
            counts["ast"] += 1
        elif used_trace:
            counts["trace"] += 1
        elif used_nl:
            counts["nl"] += 1
        else:
            counts["other"] += 1

        samples.append({
            "sample_id": k,
            "used_cast": used_cast,
            "used_ast": used_ast,
            "used_trace": used_trace,
            "correct": is_correct,
            "response_head": v.get("response","")[:400],
        })

    overall_correct = sum(s["correct"] for s in samples) / n * 100
    print(f"\n{label} predictions ({n} samples):")
    print(f"  Overall accuracy: {overall_correct:.1f}%")
    print(f"  Reasoning types: {counts}")
    print(f"  CAST usage: {counts['cast']}/{n} ({counts['cast']/n*100:.1f}%)")
    if cast_total:
        print(f"  CAST accuracy: {cast_correct}/{cast_total} ({cast_correct/cast_total*100:.1f}%)")
    non_cast_correct = sum(s["correct"] for s in samples if not s["used_cast"])
    non_cast_total   = n - counts["cast"]
    if non_cast_total:
        print(f"  Non-CAST accuracy: {non_cast_correct}/{non_cast_total} ({non_cast_correct/non_cast_total*100:.1f}%)")

    return counts, samples, cast_correct, cast_total

in_counts, in_samples, in_cast_correct, in_cast_total   = analyze_reasoning(crux_in_pr,  "input")
out_counts, out_samples, out_cast_correct, out_cast_total = analyze_reasoning(crux_out_pr, "output")

# Find CAST examples in CRUXEval
cast_in_examples = [s for s in in_samples if s["used_cast"]][:5]
cast_out_examples = [s for s in out_samples if s["used_cast"]][:5]

# ─────────────────────────────────────────────────────────────────────────────
# 8. Full detailed code examples for the most interesting cases
# ─────────────────────────────────────────────────────────────────────────────
print("\n=== Detailed examples ===")

def full_example(idx):
    r = records[idx]
    raw_r = raw_res.get(idx, {})
    none_r = none_res.get(idx, {})
    return {
        "idx": idx,
        "cf_id": r["cf_id"],
        "title": r["title"],
        "rating": r["rating"],
        "cast_solved": r["solved"],
        "raw_solved": idx in raw_solved,
        "none_solved": idx in none_solved,
        "category": r["category"],
        "sub_category": r["sub_category"],
        "user_prompt": r["user_prompt"],
        "ir_output": r["ir_output"],
        "cast_output": r["output"],
        "cast_code": r["code"],
        "model_cast": r["model_cast"],
        "prov_cast": r["prov_cast"],
        "raw_output": raw_r.get("output"),
        "none_output": none_r.get("output"),
    }

full_examples = {}
full_examples["cast_unique_solves"] = [full_example(i) for i in sorted(cast_only)]
full_examples["raw_unique_solves"]  = [full_example(i) for i in sorted(raw_only)]
full_examples["cast_fails_mismatch_examples"] = [full_example(i) for i in
    [i for i, r in enumerate(records) if r["category"]=="mismatch" and not r["solved"]][:5]]
full_examples["cast_fails_invalid_json_examples"] = [full_example(i) for i in
    [i for i, r in enumerate(records) if r["category"]=="invalid_cast_json" and not r["solved"]][:5]]
full_examples["mismatch_but_solved"] = [full_example(i) for i in
    [i for i, r in enumerate(records) if r["category"]=="mismatch" and r["solved"]][:5]]

with open(f"{OUT}/full_examples.json", "w") as f:
    json.dump(full_examples, f, indent=2, default=str)
print("Saved full_examples.json")

# ─────────────────────────────────────────────────────────────────────────────
# 9. Summary statistics
# ─────────────────────────────────────────────────────────────────────────────
summary = {
    "model": "CAST two-step r32 lr=3e-5 ep=5 mh=F checkpoint-1135",
    "codeforces": {
        "cast_solved": len(cast_solved),
        "raw_solved": len(raw_solved),
        "none_ft_solved": len(none_solved),
        "cast_only": sorted(cast_only),
        "raw_only": sorted(raw_only),
        "none_only": sorted(none_only),
        "cast_and_raw": sorted(cast_solved & raw_solved),
        "cast_and_none": sorted(cast_solved & none_solved),
        "all_three": sorted(all_three),
    },
    "cast_quality": {
        "n": 422,
        "categories": dict(cat_counts),
        "sub_categories": dict(sub_counts),
        "solved_by_category": dict(solved_by_cat),
        "exact_match_solve_rate": solved_by_cat.get("exact_match",0)/cat_counts.get("exact_match",1),
        "mismatch_solve_rate": solved_by_cat.get("mismatch",0)/cat_counts.get("mismatch",1) if cat_counts.get("mismatch") else 0,
        "model_cast_len_mean_mismatch": float(np.mean(model_lens)),
        "prov_cast_len_mean_mismatch": float(np.mean(prov_lens)),
        "model_longer_than_prov": sum(1 for d in len_diffs if d>0),
    },
    "cruxeval": {
        "in_free_pass1": crux_in_scores["pass_at_1"],
        "out_free_pass1": crux_out_scores["pass_at_1"],
        "in_cast_usage_count": in_counts["cast"],
        "in_cast_accuracy": in_cast_correct / in_cast_total * 100 if in_cast_total else 0,
        "in_non_cast_accuracy": (sum(s["correct"] for s in in_samples if not s["used_cast"]) /
                                  max(1, len(in_samples) - in_counts["cast"]) * 100),
        "out_cast_usage_count": out_counts["cast"],
        "out_cast_accuracy": out_cast_correct / out_cast_total * 100 if out_cast_total else 0,
        "in_reasoning_types": in_counts,
        "out_reasoning_types": out_counts,
    }
}

with open(f"{OUT}/summary.json", "w") as f:
    json.dump(summary, f, indent=2)
print("Saved summary.json")
print("\n=== SUMMARY ===")
print(json.dumps(summary, indent=2))
