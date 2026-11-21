"""
Extract val subsets: for each modality, find the best checkpoint (highest solve rate on
the 422-problem test set) and save a JSON file containing only the entries corresponding
to the 281 validation problems (identified by data/val_pids.json).

Output: analysis_outputs/val_subsets/<modality>_best.json
"""
import json
import os
import glob
from pathlib import Path

BASE = Path(__file__).resolve().parents[2]

VAL_PIDS_FILE = BASE / "data" / "val_pids.json"
OUTPUT_DIR = BASE / "analysis_outputs" / "val_subsets"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

with open(VAL_PIDS_FILE) as f:
    val_pids = set(json.load(f))  # set of string PIDs

print(f"Loaded {len(val_pids)} val PIDs")


def is_solved(entry):
    return (
        entry.get("tests_passed") is not None
        and entry.get("tests_total") is not None
        and entry["tests_total"] > 0
        and entry["tests_passed"] == entry["tests_total"]
    )


# Scan all llama31 results files with exactly 422 entries
all_results = {}  # modality -> (solved_count, path)

seen_paths = set()
for f in sorted(glob.glob(str(BASE / "codeforces_results/**/**/results.json"), recursive=True)):
    if "llama31-8b" not in f and "llama31/" not in f:
        continue
    if f in seen_paths:
        continue
    seen_paths.add(f)

    try:
        with open(f) as fp:
            data = json.load(fp)
    except Exception:
        continue

    if len(data) != 422:
        continue

    solved = sum(1 for x in data if is_solved(x))
    parts = f.split(os.sep)
    # modality = second path component after codeforces_results/
    try:
        cf_idx = parts.index("codeforces_results")
        modality = parts[cf_idx + 1]
    except (ValueError, IndexError):
        modality = "unknown"

    if modality not in all_results or solved > all_results[modality][0]:
        all_results[modality] = (solved, f, data)

print(f"\nFound best checkpoint for {len(all_results)} modalities:\n")

summary_rows = []
for modality in sorted(all_results):
    solved, path, data = all_results[modality]

    # Filter to val PIDs
    val_data = [entry for entry in data if str(entry.get("problem_id", "")) in val_pids]
    val_solved = sum(1 for x in val_data if is_solved(x))

    out_path = OUTPUT_DIR / f"{modality}_best.json"
    with open(out_path, "w") as fp:
        json.dump(val_data, fp, indent=2)

    print(
        f"  {modality:45s}  test={solved:2d}/422  val={val_solved:2d}/{len(val_data)}  -> {out_path.name}"
    )
    summary_rows.append(
        {
            "modality": modality,
            "test_solved": solved,
            "test_total": 422,
            "val_solved": val_solved,
            "val_total": len(val_data),
            "best_checkpoint": path,
        }
    )

summary_path = OUTPUT_DIR / "summary.json"
with open(summary_path, "w") as fp:
    json.dump(summary_rows, fp, indent=2)

print(f"\nSummary written to {summary_path}")
