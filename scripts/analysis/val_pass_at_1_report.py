"""
Steps 3+4: Calculate validation set pass@1 from val_subsets and write markdown report.
"""
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[2]
SUBSETS_DIR = BASE / "analysis_outputs" / "val_subsets"
REPORTS_DIR = BASE / "analysis_outputs"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def is_solved(entry):
    return (
        entry.get("tests_passed") is not None
        and entry.get("tests_total") is not None
        and entry["tests_total"] > 0
        and entry["tests_passed"] == entry["tests_total"]
    )


# Load summary
with open(SUBSETS_DIR / "summary.json") as f:
    summary = json.load(f)

# Re-count from the actual JSON files for accuracy
rows = []
for row in summary:
    modality = row["modality"]
    val_file = SUBSETS_DIR / f"{modality}_best.json"
    if not val_file.exists():
        continue
    with open(val_file) as f:
        val_data = json.load(f)

    val_total = len(val_data)
    val_solved = sum(1 for x in val_data if is_solved(x))
    test_solved = row["test_solved"]
    test_total = row["test_total"]

    val_pass_at_1 = val_solved / val_total * 100 if val_total > 0 else 0.0
    test_pass_at_1 = test_solved / test_total * 100 if test_total > 0 else 0.0

    rows.append(
        {
            "modality": modality,
            "test_solved": test_solved,
            "test_total": test_total,
            "test_pass_at_1": test_pass_at_1,
            "val_solved": val_solved,
            "val_total": val_total,
            "val_pass_at_1": val_pass_at_1,
            "best_checkpoint": row["best_checkpoint"],
        }
    )

rows.sort(key=lambda x: x["val_pass_at_1"], reverse=True)

# Print results
print(f"\n{'Modality':<45}  {'Test':>10}  {'Val':>10}")
print("-" * 70)
for r in rows:
    print(
        f"{r['modality']:<45}  {r['test_solved']:2d}/{r['test_total']} ({r['test_pass_at_1']:5.2f}%)  "
        f"{r['val_solved']:2d}/{r['val_total']} ({r['val_pass_at_1']:5.2f}%)"
    )

# Group by representation family for the report
family_order = [
    ("NONE baselines", ["none_no_think", "none_think"]),
    ("Free (RUNTIME)", ["free_think"]),
    ("RUNTIME", ["runtime_truncated_think", "runtime_truncated_think_two_step",
                 "runtime_think", "runtime_think_two_step",
                 "runtime_saturated_think", "runtime_saturated_think_two_step",
                 "runtime_combined_think", "runtime_combined_think_two_step",
                 "runtime_loops_think", "runtime_loops_think_two_step",
                 "runtime_vars_think", "runtime_vars_think_two_step"]),
    ("CAST / AST", ["cast_think", "cast_think_two_step",
                    "ast_think", "ast_think_two_step"]),
    ("CFG", ["cfg_think", "cfg_think_two_step",
             "cfg_struct_think", "cfg_struct_think_two_step",
             "cfg_struct_full_think", "cfg_struct_full_think_two_step",
             "cfg_struct_full_think_three_step",
             "cfg_levels_think", "cfg_levels_think_two_step",
             "cfg_levels_struct_full_think", "cfg_levels_struct_full_think_two_step",
             "cfg_levels_struct_full_think_three_step"]),
]

row_dict = {r["modality"]: r for r in rows}

md_lines = [
    "# Validation Set Pass@1 Results",
    "",
    "The **validation set** consists of 281 problems from the 422-problem Codeforces test set "
    "for which Claude Sonnet has at least one correct solution.",
    "",
    "Best checkpoint per modality (LLaMA 3.1-8B fine-tuned) is selected by highest solve count "
    "on the full 422-problem test set.",
    "",
    "| Modality | Test solved | Test pass@1 | Val solved | Val pass@1 |",
    "|----------|------------|-------------|-----------|------------|",
]

for family_name, modalities in family_order:
    md_lines.append(f"| **{family_name}** | | | | |")
    for m in modalities:
        if m not in row_dict:
            continue
        r = row_dict[m]
        md_lines.append(
            f"| {r['modality']} | {r['test_solved']}/{r['test_total']} | "
            f"{r['test_pass_at_1']:.2f}% | {r['val_solved']}/{r['val_total']} | "
            f"{r['val_pass_at_1']:.2f}% |"
        )

md_lines += [
    "",
    "## Notes",
    "",
    "- Val pass@1 denominators are all 281 (all val problems found in each model's test results).",
    "- Higher val pass@1 than test pass@1 would indicate the model performs better on problems "
    "where Sonnet also succeeds (i.e., the easier/more tractable subset).",
    "- The raw LLaMA 3.1-8B baseline (no fine-tuning) is not included as it was not run with 422 entries.",
]

report_path = REPORTS_DIR / "val_pass_at_1.md"
with open(report_path, "w") as f:
    f.write("\n".join(md_lines) + "\n")

print(f"\nReport written to {report_path}")
