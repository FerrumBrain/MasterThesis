"""Build cast_analysis.ipynb and ast_analysis.ipynb from scratch."""
from pathlib import Path
import json, uuid, os

ROOT = str(Path(__file__).resolve().parents[2])
RES  = ROOT + "/codeforces_results"

def cell(source, cell_type="code"):
    c = {"id": uuid.uuid4().hex[:16], "cell_type": cell_type,
         "source": source, "metadata": {}}
    if cell_type == "code":
        c["outputs"] = []
        c["execution_count"] = None
    return c

def notebook(cells):
    return {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {"kernelspec": {"display_name": "Python 3",
                                    "language": "python", "name": "python3"},
                     "language_info": {"name": "python"}},
        "cells": cells,
    }

# ═══════════════════════════════════════════════════════════════════════════
# Shared code snippets
# ═══════════════════════════════════════════════════════════════════════════

IMPORTS = """\
import json, re, sys, os
import html as html_lib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import ipywidgets as widgets
from IPython.display import display, HTML, clear_output

plt.rcParams['figure.dpi'] = 120
plt.rcParams['font.size'] = 11
"""

HELPERS = """\
META_PATH = "{root}/test_problem_meta.json"

RATING_BUCKETS = ["<=800", "801-1000", "1001-1200", "1201-1500",
                  "1501-1800", "1801-2000", ">2000"]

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
        data = json.load(f)
    return {{int(r["problem_id"]): r for r in data}}

def compute_stats(results_dict, ratings, label):
    n = 422
    by = {{b: {{"solved": 0, "n": 0}} for b in RATING_BUCKETS}}
    solved = pass_t = total_t = no_code = 0
    for pid in range(n):
        r = results_dict[pid]
        is_solved = (r["tests_passed"] == r["tests_total"] and r["tests_total"] > 0)
        solved   += is_solved
        pass_t   += r["tests_passed"]
        total_t  += r["tests_total"]
        no_code  += "```python" not in r.get("output", "")
        b = _bucket(ratings[pid])
        if b:
            by[b]["n"]      += 1
            by[b]["solved"] += is_solved
    return {{
        "label":        label,
        "solved":       solved,
        "solve_rate":   solved / n,
        "pass_rate":    pass_t / total_t if total_t else 0,
        "no_code_rate": no_code / n,
        "by_rating":    {{b: {{"solve_rate": v["solved"]/v["n"] if v["n"] else 0,
                              "n": v["n"], "solved": v["solved"]}}
                         for b, v in by.items()}},
    }}

with open(META_PATH) as f:
    _meta = json.load(f)
ratings      = [m["rating"] for m in _meta]
_idx_to_meta = {{m["idx"]: m for m in _meta}}
""".format(root=ROOT)

BASELINE_PATH = (RES + "/none_no_think/fixed/lora/1-gpu/llama31/sonnet/"
    "llama31-8b-lora_expanded_merged_synthetic_successful_train_ascii_none_nothink_lora_32_32_lr_3e-5_bs_32_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/"
    "checkpoint-456/results.json")

BASELINE_RAW_STATS = """\
BASELINE_PATH = "{baseline}"
RAW_PATHS = ["{res}/none_no_think/fixed/lora/1-gpu/llama31/raw/{{i}}/results.json".format(i=i)
             for i in range(1, 6)]

baseline  = compute_stats(load_results(BASELINE_PATH), ratings, "NONE FT (r32 lr=3e-5 ep=2)")
raw_runs  = [load_results(p) for p in RAW_PATHS]
_raw_per  = [compute_stats(r, ratings, "") for r in raw_runs]
raw_avg   = {{
    "label":        "Raw (no FT, avg 5 runs)",
    "solve_rate":   np.mean([m["solve_rate"]   for m in _raw_per]),
    "pass_rate":    np.mean([m["pass_rate"]    for m in _raw_per]),
    "no_code_rate": 0.0,
    "by_rating":    {{b: {{"solve_rate": np.mean([m["by_rating"][b]["solve_rate"] for m in _raw_per]),
                          "n": _raw_per[0]["by_rating"][b]["n"]}}
                    for b in RATING_BUCKETS}},
}}
""".format(baseline=BASELINE_PATH, res=RES)

RATING_CHART = """\
fig, ax = plt.subplots(figsize=(14, 5))
all_entries = models + [baseline, raw_avg]
color_map   = ["#4472C4", "#2E75B6", "#1F4E79", "#9DC3E6", "#ED7D31", "#A5A5A5"][:len(all_entries)]
x       = np.arange(len(RATING_BUCKETS))
width   = 0.13
offsets = np.linspace(-(len(all_entries)-1)/2*width,
                       (len(all_entries)-1)/2*width, len(all_entries))
for entry, color, offset in zip(all_entries, color_map, offsets):
    rates = [entry["by_rating"].get(b, {{}}).get("solve_rate", 0)*100 for b in RATING_BUCKETS]
    ax.bar(x + offset, rates, width, label=entry["label"], color=color,
           edgecolor="white", linewidth=0.3)
ns = [models[0]["by_rating"][b]["n"] for b in RATING_BUCKETS]
ax.set_xticks(x)
ax.set_xticklabels([f"{{b}}\\n(n={{n}})" for b, n in zip(RATING_BUCKETS, ns)])
ax.set_ylabel("Solve rate (%)")
ax.set_title(CHART_TITLE, fontweight="bold")
ax.legend(fontsize=9)
ax.set_ylim(0, 30)
plt.tight_layout()
plt.show()
"""

ATTACH_META = """\
df_cat["_idx"]         = df_cat["problem_id"].apply(
    lambda x: int(x) if str(x).lstrip("-").isdigit() else None)
df_cat["rating"]       = df_cat["_idx"].map(lambda i: _idx_to_meta.get(i, {{}}).get("rating"))
df_cat["title"]        = df_cat["_idx"].map(lambda i: _idx_to_meta.get(i, {{}}).get("title"))
df_cat["cf_problem_id"]= df_cat["_idx"].map(lambda i: _idx_to_meta.get(i, {{}}).get("id"))
print(f"Matched {{df_cat['rating'].notna().sum()}}/422 to metadata")
"""

DIST_PIE = """\
counts = df_cat["category"].value_counts()
n      = len(df_cat)
CATS   = ["exact_match", "mismatch", "truncated", "invalid_json"]
sizes  = [counts.get(c, 0) for c in CATS]
colors = ["#70AD47", "#FFC000", "#FF0000", "#FF7F7F"]
slbls  = [f"{{c}}\\n{{counts.get(c,0)}} ({{counts.get(c,0)/n*100:.1f}}%)" for c in CATS]
fig, ax = plt.subplots(figsize=(7, 7))
ax.pie(sizes, labels=slbls, colors=colors, startangle=90, labeldistance=1.15,
       wedgeprops={{"edgecolor": "white", "linewidth": 1.5}})
ax.set_title(PIE_TITLE, fontweight="bold")
plt.tight_layout()
plt.show()
"""

VIEWER = '''\
df_mismatch = df_cat[df_cat["category"] == "mismatch"].reset_index(drop=True)
print(f"Mismatch samples: {len(df_mismatch)}")

_st   = {"idx": 0}
_out  = widgets.Output()
_ctr  = widgets.Label(value=f"1 / {len(df_mismatch)}")
_prev = widgets.Button(description="◀ Prev", layout=widgets.Layout(width="100px"))
_next = widgets.Button(description="Next ▶", layout=widgets.Layout(width="100px"))
_sort = widgets.Dropdown(
    options=[("Problem index","pid"),("Rating low→high","rating_asc"),
             ("Rating high→low","rating_desc"),("Solved first","solved_first")],
    description="Sort:", style={"description_width":"initial"},
    layout=widgets.Layout(width="240px"))
_sorted = df_mismatch.copy()

def _resort(change):
    global _sorted
    k = change["new"]
    if   k == "pid":          _sorted = df_mismatch.sort_values("problem_id").reset_index(drop=True)
    elif k == "rating_asc":   _sorted = df_mismatch.sort_values("rating", na_position="last").reset_index(drop=True)
    elif k == "rating_desc":  _sorted = df_mismatch.sort_values("rating", ascending=False, na_position="last").reset_index(drop=True)
    elif k == "solved_first": _sorted = df_mismatch.sort_values("passed", ascending=False).reset_index(drop=True)
    _st["idx"] = 0; _render()

def _render():
    idx, total = _st["idx"], len(_sorted)
    _ctr.value = f"{idx+1} / {total}"
    _prev.disabled = idx == 0
    _next.disabled = idx == total - 1
    row    = _sorted.iloc[idx]
    pid    = row.get("cf_problem_id", row.get("problem_id", idx))
    rating = row.get("rating", "?")
    passed = row.get("passed", False)
    tp, tt = row.get("tests_passed", 0), row.get("tests_total", 0)
    rc     = "#155724" if passed else "#721c24"
    rs     = "✓ SOLVED" if passed else f"✗ FAILED ({tp}/{tt})"
    title  = html_lib.escape(str(row.get("title") or ""))
    code   = html_lib.escape(str(row.get("code") or ""))
    mj     = row.get("model_ir")
    gj     = row.get("gen_ir")
    mtext  = html_lib.escape(json.dumps(mj, indent=2, ensure_ascii=False) if mj is not None else "(none)")
    gtext  = html_lib.escape(json.dumps(gj if not isinstance(gj, str) else json.loads(gj),
                                         indent=2, ensure_ascii=False) if gj is not None else "(none)")
    diff   = _diff_widget(mj, gj)
    with _out:
        clear_output(wait=True)
        display(HTML(f"""
        <div class='tex2jax_ignore' style='font-family:sans-serif'>
          <div style='background:#fff3cd;padding:10px;border-radius:5px;margin-bottom:10px'>
            <h3 style='margin:0 0 4px 0'>#{idx+1}/{total} \u2014 {pid} | Rating: {rating}
              <span style='float:right;color:{rc}'>{rs}</span></h3>
            <b>{title}</b>
          </div>
          {diff}
          <div style='display:flex;gap:10px;margin-bottom:10px'>
            <div style='flex:1;background:#e5f0ff;padding:8px;border-radius:5px'>
              <b>Model IR (planned)</b>
              <pre style='background:white;padding:6px;border:1px solid #ccc;max-height:450px;
                   overflow-y:auto;font-size:10px;white-space:pre-wrap'>{mtext}</pre>
            </div>
            <div style='flex:1;background:#e5ffe5;padding:8px;border-radius:5px'>
              <b>Actual IR of generated code</b>
              <pre style='background:white;padding:6px;border:1px solid #ccc;max-height:450px;
                   overflow-y:auto;font-size:10px;white-space:pre-wrap'>{gtext}</pre>
            </div>
          </div>
          <div style='background:#f5f5f5;padding:8px;border-radius:5px'>
            <b>Generated Code</b>
            <pre style='background:white;padding:6px;border:1px solid #ccc;max-height:300px;
                 overflow-y:auto;font-size:11px;white-space:pre-wrap'>{code}</pre>
          </div>
        </div>"""))

_sort.observe(_resort, names="value")
_prev.on_click(lambda _: (_st.update(idx=_st["idx"]-1), _render()))
_next.on_click(lambda _: (_st.update(idx=_st["idx"]+1), _render()))
_resort({"new": "pid"})
display(widgets.HBox([_sort, _prev, _ctr, _next]))
display(_out)
'''

# ═══════════════════════════════════════════════════════════════════════════
# CAST notebook
# ═══════════════════════════════════════════════════════════════════════════

CAST_PATHS_CODE = """\
CAST_PATHS = [
    ("{res}/cast_think/fixed/lora/1-gpu/llama31/cast/"
     "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_cast_think_lora_16_32_lr_1e-5_bs_32_ep_3_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/"
     "checkpoint-681/results.json",  "r16 lr=1e-5 ep=3"),
    ("{res}/cast_think/fixed/lora/1-gpu/llama31/cast/"
     "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_cast_think_lora_16_32_lr_3e-5_bs_32_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/"
     "checkpoint-454/results.json",  "r16 lr=3e-5 ep=2 (BEST)"),
    ("{res}/cast_think/fixed/lora/1-gpu/llama31/cast/"
     "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_cast_think_lora_32_32_lr_1e-5_bs_32_ep_3_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/"
     "checkpoint-681/results.json",  "r32 lr=1e-5 ep=3"),
    ("{res}/cast_think/fixed/lora/1-gpu/llama31/cast/"
     "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_cast_think_lora_32_32_lr_3e-6_bs_32_ep_5_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/"
     "checkpoint-1135/results.json", "r32 lr=3e-6 ep=5"),
]
BEST_PATH = CAST_PATHS[1][0]

models = [compute_stats(load_results(p), ratings, lbl) for p, lbl in CAST_PATHS]
{baseline_raw}
CHART_TITLE = "Solve Rate by Rating Bucket \u2014 CAST vs NONE FT vs Raw"
for m in models + [baseline, raw_avg]:
    print(f"{{m['label']:35s}}  solve={{m['solve_rate']*100:.2f}}%")
""".format(res=RES, baseline_raw=BASELINE_RAW_STATS)

CAST_CATEGORISE = """\
sys.path.insert(0, "{root}")
from configs.ast_config.ast_config import ASTConfig
from src.context_providers.ast_provider import ASTContextProvider

cast_provider = ASTContextProvider(
    ASTConfig("{root}/configs/ast_config/compressed_ast_config.yaml"))

with open(BEST_PATH) as f:
    best_df = pd.DataFrame(json.load(f))

def _extract_code(output):
    m = re.search(r"```python\\s*([\\s\\S]*?)```", str(output))
    return m.group(1).strip() if m else None

def _parse_json_block(output):
    m = re.search(r"```json\\s*([\\s\\S]*?)```", str(output))
    if not m: return None
    try:    return json.loads(m.group(1).strip())
    except: return None

def _compute_cast(code):
    try:
        result, _ = cast_provider.extract_ast_from_code(code)
        return json.loads(result)
    except: return None

def _categorize(row):
    out  = str(row.get("output") or "")
    code = _extract_code(out)
    if code is None:         return "truncated",    None,  None,   None
    mj = _parse_json_block(out)
    if mj is None:           return "invalid_json", code,  None,   None
    gj = _compute_cast(code)
    if gj is None:           return "invalid_json", code,  mj,     None
    if mj == gj:             return "exact_match",  code,  mj,     gj
    return                          "mismatch",     code,  mj,     gj

print("Categorising 422 outputs\u2026")
rows = []
for _, row in best_df.iterrows():
    cat, code, mj, gj = _categorize(row)
    rows.append(dict(problem_id=row["problem_id"],
                     tests_passed=row["tests_passed"], tests_total=row["tests_total"],
                     passed=(row["tests_passed"]==row["tests_total"] and row["tests_total"]>0),
                     output=row["output"], category=cat, code=code, model_ir=mj, gen_ir=gj))
df_cat = pd.DataFrame(rows)
{attach}
print(df_cat["category"].value_counts().to_string())
PIE_TITLE = "CAST output categories (best model, n={{}})\\nr16 lr=3e-5 ep=2".format(len(df_cat))
""".format(root=ROOT, attach=ATTACH_META)

CAST_DIFF_WIDGET = """\
def _diff_widget(mc, gc_raw):
    if mc is None or gc_raw is None: return ""
    try:
        gc = json.loads(gc_raw) if isinstance(gc_raw, str) else gc_raw
        if not (isinstance(mc, list) and isinstance(gc, list)): return ""
        rows_html = []
        for i in range(max(len(mc), len(gc))):
            mn = mc[i] if i < len(mc) else None
            gn = gc[i] if i < len(gc) else None
            equal  = mn == gn
            same_t = (mn or {{}}).get("node_type") == (gn or {{}}).get("node_type")
            bg  = "#d4edda" if equal else ("#fff3cd" if same_t else "#f8d7da")
            sym = "=" if equal else ("~" if same_t else "≠")
            mp = html_lib.escape(json.dumps(mn, ensure_ascii=False)[:120]) if mn else "(missing)"
            gp = html_lib.escape(json.dumps(gn, ensure_ascii=False)[:120]) if gn else "(missing)"
            rows_html.append(
                f"<tr style='background:{{bg}}'><td style='padding:3px 6px'><b>{{i}}</b></td>"
                f"<td style='padding:3px'>{{sym}}</td>"
                f"<td style='padding:3px 6px;font-family:monospace;font-size:11px'>{{mp}}</td>"
                f"<td style='padding:3px 6px;font-family:monospace;font-size:11px'>{{gp}}</td></tr>")
        return ("<b>Node diff:</b>"
                "<table style='width:100%;border-collapse:collapse;margin-bottom:10px'>"
                "<thead><tr style='background:#dee2e6'><th style='padding:4px'>\\#</th>"
                "<th>Δ</th><th>Model CAST node</th><th>Actual CAST node</th></tr></thead>"
                "<tbody>" + "".join(rows_html) + "</tbody></table>")
    except: return ""
"""

# ═══════════════════════════════════════════════════════════════════════════
# AST notebook
# ═══════════════════════════════════════════════════════════════════════════

AST_PATHS_CODE = """\
AST_PATHS = [
    ("{res}/ast_think/fixed/lora/1-gpu/llama31/ast/"
     "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_ast_think_lora_16_32_lr_1e-5_bs_32_ep_3_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/"
     "checkpoint-681/results.json",  "r16 lr=1e-5 ep=3"),
    ("{res}/ast_think/fixed/lora/1-gpu/llama31/ast/"
     "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_ast_think_lora_32_32_lr_3e-5_bs_32_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/"
     "checkpoint-454/results.json",  "r32 lr=3e-5 ep=2 (BEST)"),
    ("{res}/ast_think/fixed/lora/1-gpu/llama31/ast/"
     "llama31-8b-lora_sonnet_synthetic_v1_train_ascii_ast_think_lora_32_32_lr_1e-5_bs_32_ep_3_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/"
     "checkpoint-681/results.json",  "r32 lr=1e-5 ep=3"),
]
BEST_PATH = AST_PATHS[1][0]

models = [compute_stats(load_results(p), ratings, lbl) for p, lbl in AST_PATHS]
{baseline_raw}
CHART_TITLE = "Solve Rate by Rating Bucket \u2014 AST vs NONE FT vs Raw"
for m in models + [baseline, raw_avg]:
    print(f"{{m['label']:35s}}  solve={{m['solve_rate']*100:.2f}}%")
""".format(res=RES, baseline_raw=BASELINE_RAW_STATS)

AST_CATEGORISE = """\
sys.path.insert(0, "{root}")
from configs.ast_config.ast_config import ASTConfig
from src.context_providers.ast_provider import ASTContextProvider

ast_provider = ASTContextProvider(
    ASTConfig("{root}/configs/ast_config/ast_config.yaml"))

with open(BEST_PATH) as f:
    best_df = pd.DataFrame(json.load(f))

def _extract_code(output):
    m = re.search(r"```python\\s*([\\s\\S]*?)```", str(output))
    return m.group(1).strip() if m else None

def _parse_json_block(output):
    m = re.search(r"```json\\s*([\\s\\S]*?)```", str(output))
    if not m: return None
    try:    return json.loads(m.group(1).strip())
    except: return None

def _compute_ast(code):
    try:
        result, _ = ast_provider.extract_ast_from_code(code)
        return json.loads(result)
    except: return None

def _categorize(row):
    out  = str(row.get("output") or "")
    code = _extract_code(out)
    if code is None:         return "truncated",    None,  None,   None
    mj = _parse_json_block(out)
    if mj is None:           return "invalid_json", code,  None,   None
    gj = _compute_ast(code)
    if gj is None:           return "invalid_json", code,  mj,     None
    if mj == gj:             return "exact_match",  code,  mj,     gj
    return                          "mismatch",     code,  mj,     gj

print("Categorising 422 outputs\u2026")
rows = []
for _, row in best_df.iterrows():
    cat, code, mj, gj = _categorize(row)
    rows.append(dict(problem_id=row["problem_id"],
                     tests_passed=row["tests_passed"], tests_total=row["tests_total"],
                     passed=(row["tests_passed"]==row["tests_total"] and row["tests_total"]>0),
                     output=row["output"], category=cat, code=code, model_ir=mj, gen_ir=gj))
df_cat = pd.DataFrame(rows)
{attach}
print(df_cat["category"].value_counts().to_string())
PIE_TITLE = "AST output categories (best model, n={{}})\\nr32 lr=3e-5 ep=2".format(len(df_cat))
""".format(root=ROOT, attach=ATTACH_META)

AST_DIFF_WIDGET = """\
def _diff_widget(model_ast, gen_ast, max_diffs=8):
    if model_ast is None or gen_ast is None: return ""
    diffs = []
    def walk(a, b, path=""):
        if len(diffs) >= max_diffs: return
        if type(a) != type(b):
            diffs.append(f"{{path}}: type {{type(a).__name__}} \u2192 {{type(b).__name__}}"); return
        if isinstance(a, dict):
            for k in sorted(set(a) | set(b)):
                if k not in a: diffs.append(f"{{path}}.{{k}}: missing in model")
                elif k not in b: diffs.append(f"{{path}}.{{k}}: missing in actual")
                else: walk(a[k], b[k], f"{{path}}.{{k}}")
        elif isinstance(a, list):
            if len(a) != len(b): diffs.append(f"{{path}}: len {{len(a)}} \u2192 {{len(b)}}")
            for i,(ai,bi) in enumerate(zip(a,b)): walk(ai, bi, f"{{path}}[{{i}}]")
        elif a != b:
            diffs.append(f"{{path}}: {{str(a)[:60]!r}} \u2192 {{str(b)[:60]!r}}")
    try:
        gj = json.loads(gen_ast) if isinstance(gen_ast, str) else gen_ast
        walk(model_ast, gj)
    except: pass
    if not diffs: return ""
    items = "".join(f"<li style='font-family:monospace;font-size:11px'>{{html_lib.escape(d)}}</li>" for d in diffs)
    more  = f"<li style='color:#888'>\u2026 more</li>" if len(diffs) >= max_diffs else ""
    return (f"<div style='background:#fff3cd;padding:8px;border-radius:4px;margin-bottom:8px'>"
            f"<b>Diff (model \u2192 actual):</b><ul>{{items}}{{more}}</ul></div>")
"""

# ═══════════════════════════════════════════════════════════════════════════
# Build notebooks
# ═══════════════════════════════════════════════════════════════════════════

for name, modality, paths_code, categorise_code, diff_code in [
    ("cast_analysis", "CAST", CAST_PATHS_CODE, CAST_CATEGORISE, CAST_DIFF_WIDGET),
    ("ast_analysis",  "AST",  AST_PATHS_CODE,  AST_CATEGORISE,  AST_DIFF_WIDGET),
]:
    cells = [
        cell(f"# {modality} Analysis", "markdown"),
        cell(IMPORTS),
        cell(HELPERS + paths_code),
        cell("## Solved tasks by rating", "markdown"),
        cell(RATING_CHART),
        cell(f"## {modality} match / mismatch / truncated distribution", "markdown"),
        cell(categorise_code),
        cell(DIST_PIE),
        cell(f"## {modality} viewer\n\nBrowse mismatch samples.", "markdown"),
        cell(diff_code + "\n" + VIEWER),
    ]
    path = f"{ROOT}/src/useful/{name}.ipynb"
    with open(path, "w") as f:
        json.dump(notebook(cells), f, indent=1)
    print(f"Written {path}  ({len(cells)} cells)")
