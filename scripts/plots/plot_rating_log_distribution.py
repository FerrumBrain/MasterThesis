"""
Generate two plots:
  1. Log-scale rating distribution of training data (why we keep hard problems)
  2. Test-set rating bucket breakdown (422 problems)

Outputs:
  Thesis/Thesis/pics/rating_distribution_log.png
  Thesis/Thesis/pics/test_rating_distribution.png
"""

import json
import collections
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from pathlib import Path
from datasets import load_from_disk

OUT_DIR = Path("Thesis/Thesis/pics")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Load training ratings ──────────────────────────────────────────────────────
train_ds = load_from_disk("data/codeforces/raw/self_repair_merged_successful_train")
train_ratings = [r for r in train_ds["rating"] if r is not None]

# ── Load test ratings from metadata ───────────────────────────────────────────
with open("test_problem_meta.json") as f:
    test_meta = json.load(f)
test_ratings = [m["rating"] for m in test_meta if m["rating"] is not None]

# ── Shared bin setup ───────────────────────────────────────────────────────────
BINS = [800, 1000, 1200, 1400, 1600, 1800, 2000, 2200, 2400, 2600, 2800, 3000, 4000]
LABELS = [
    "800–999", "1000–1199", "1200–1399", "1400–1599",
    "1600–1799", "1800–1999", "2000–2199", "2200–2399",
    "2400–2599", "2600–2799", "2800–2999", "3000+",
]
N = len(LABELS)
centers = np.arange(N)

def bin_counts(ratings):
    counts, _ = np.histogram(ratings, bins=BINS)
    return counts.astype(float)

train_counts = bin_counts(train_ratings)
test_counts  = bin_counts(test_ratings)


# ══════════════════════════════════════════════════════════════════════════════
# Plot 1: Log-scale training distribution + test distribution overlay
# ══════════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(11, 5))

BAR_W = 0.38
C_TRAIN = "#4C72B0"
C_TEST  = "#DD8452"

ax.bar(centers - BAR_W / 2, train_counts, width=BAR_W, color=C_TRAIN, alpha=0.80,
       label=f"Training set  (n = {len(train_ratings):,} problems)")
ax.bar(centers + BAR_W / 2, test_counts,  width=BAR_W, color=C_TEST,  alpha=0.80,
       label=f"Test set  (n = {len(test_ratings):,} problems)")

ax.set_yscale("log")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
ax.set_xticks(centers)
ax.set_xticklabels(LABELS, rotation=40, ha="right", fontsize=9)
ax.set_ylabel("Problem count  (log scale)")
ax.set_xlabel("Codeforces rating bucket")
ax.set_title(
    "Rating distribution of training and test problems\n"
    "(log scale — hard problems are rare but included for algorithmic diversity)"
)
ax.legend(fontsize=10, framealpha=0.9)
ax.grid(axis="y", which="both", linewidth=0.4, alpha=0.45)
ax.set_xlim(-0.7, N - 0.3)

# Annotate bar tops
for i, (tc, vc) in enumerate(zip(train_counts, test_counts)):
    if tc > 0:
        ax.text(i - BAR_W / 2, tc * 1.15, str(int(tc)),
                ha="center", va="bottom", fontsize=7, color=C_TRAIN)
    if vc > 0:
        ax.text(i + BAR_W / 2, vc * 1.15, str(int(vc)),
                ha="center", va="bottom", fontsize=7, color=C_TEST)

plt.tight_layout()
out1 = OUT_DIR / "rating_distribution_log.png"
plt.savefig(out1, dpi=150, bbox_inches="tight")
print(f"Saved → {out1}")
plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# Plot 2: Test-set rating buckets with solve-rate overlay
# ══════════════════════════════════════════════════════════════════════════════

# Load NONE fine-tuned solve rates from canonical result file
import os, json as js

NONE_FT_RESULTS = (
    "codeforces_results/none_no_think/llama31/lora/"
    "llama31-8b-lora_expanded_merged_synthetic_successful_train_ascii_none_nothink"
    "_lora_32_32_lr_3e-5_bs_32_ep_2_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/"
    "checkpoint-456/results.json"
)
RAW_RESULT_PATHS = [
    f"codeforces_results/none_no_think/fixed/lora/1-gpu/llama31/raw/{i}/results.json"
    for i in range(1, 6)
]

id_to_rating = {m["idx"]: m["rating"] for m in test_meta if m["rating"] is not None}

def load_solved_ids(path):
    if not os.path.exists(path):
        return set()
    with open(path) as f:
        data = js.load(f)
    return {
        int(r["problem_id"])
        for r in data
        if r["tests_total"] > 0 and r["tests_passed"] == r["tests_total"]
    }

ft_solved  = load_solved_ids(NONE_FT_RESULTS)
raw_solved_runs = [load_solved_ids(p) for p in RAW_RESULT_PATHS if os.path.exists(p)]

def solved_bucket_counts(solved_ids):
    ratings = [id_to_rating[i] for i in solved_ids if i in id_to_rating]
    counts, _ = np.histogram(ratings, bins=BINS)
    return counts.astype(float)

ft_solved_bins  = solved_bucket_counts(ft_solved)
raw_bins_list   = [solved_bucket_counts(s) for s in raw_solved_runs]
raw_mean_bins   = np.array(raw_bins_list).mean(axis=0) if raw_bins_list else np.zeros(N)
raw_std_bins    = np.array(raw_bins_list).std(axis=0)  if raw_bins_list else np.zeros(N)

solve_rate_ft  = np.where(test_counts > 0, ft_solved_bins  / test_counts, 0.0)
solve_rate_raw = np.where(test_counts > 0, raw_mean_bins   / test_counts, 0.0)
solve_rate_raw_std = np.where(test_counts > 0, raw_std_bins / test_counts, 0.0)

fig, ax1 = plt.subplots(figsize=(11, 5))

# Problem counts per bucket
ax1.bar(centers, test_counts, color=C_TEST, alpha=0.82,
        label=f"Test problems per bucket  (total {len(test_ratings)})")
for i, v in enumerate(test_counts):
    if v > 0:
        ax1.text(i, v + 0.4, str(int(v)), ha="center", va="bottom", fontsize=8)
ax1.set_ylabel("Problem count")
ax1.set_title("Test-set rating distribution")
ax1.legend(fontsize=10, framealpha=0.9)
ax1.grid(axis="y", linewidth=0.4, alpha=0.45)
ax1.set_xlim(-0.6, N - 0.4)
ax1.set_xticks(centers)
ax1.set_xticklabels(LABELS, rotation=40, ha="right", fontsize=9)
ax1.set_xlabel("Codeforces rating bucket")

plt.tight_layout()
out2 = OUT_DIR / "test_rating_distribution.png"
plt.savefig(out2, dpi=150, bbox_inches="tight")
print(f"Saved → {out2}")
plt.close()
