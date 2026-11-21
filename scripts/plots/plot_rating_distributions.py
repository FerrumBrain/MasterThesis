"""
Plot rating distributions for:
  - All problems in the test benchmark
  - Problems solved by the raw model (avg over 5 runs, with std dev bars)
  - Problems solved by the best FT model (r16/a32/ep3)
  - Problems in the training dataset
"""

import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from datasets import load_dataset, load_from_disk

# ── Paths ──────────────────────────────────────────────────────────────────────
RAW_RESULT_PATHS = [
    f"codeforces_results/none_no_think/fixed/lora/1-gpu/llama31/raw/{i}/results.json"
    for i in range(1, 6)
]
FT_RESULT_PATH = (
    "codeforces_results/none_no_think/fixed/lora/1-gpu/llama31/sonnet/"
    "llama31-8b-lora_expanded_merged_synthetic_successful_train_ascii_none_nothink"
    "_lora_16_32_lr_1e-5_bs_32_ep_3_mgn_1_wr_0p05_wd_0p01_b1_0p9_b2_0p98/"
    "checkpoint-684/results.json"
)
TRAIN_DATASET_PATH = "data/codeforces/raw/self_repair_merged_successful_train"

# ── Load test dataset ratings (index → rating) ────────────────────────────────
print("Loading test dataset...")
test_ds = load_dataset("open-r1/codeforces", "verifiable", split="test")
idx_to_rating = {
    i: test_ds[i]["rating"]
    for i in range(len(test_ds))
    if test_ds[i]["rating"] is not None
}
all_test_ratings = list(idx_to_rating.values())

# ── Load training dataset ratings ─────────────────────────────────────────────
print("Loading training dataset...")
train_ds = load_from_disk(TRAIN_DATASET_PATH)
train_ratings = [r for r in train_ds["rating"] if r is not None]

# ── Load raw model results (5 runs) ───────────────────────────────────────────
print("Loading raw model results...")
raw_run_solved: list[set[int]] = []
for path in RAW_RESULT_PATHS:
    with open(path) as f:
        results = json.load(f)
    solved = {
        int(r["problem_id"])
        for r in results
        if r["tests_total"] > 0 and r["tests_passed"] == r["tests_total"]
    }
    raw_run_solved.append(solved)

# ── Load FT model results ─────────────────────────────────────────────────────
print("Loading FT model results...")
with open(FT_RESULT_PATH) as f:
    ft_results = json.load(f)
ft_solved_ids = {
    int(r["problem_id"])
    for r in ft_results
    if r["tests_total"] > 0 and r["tests_passed"] == r["tests_total"]
}

# ── Rating bins ───────────────────────────────────────────────────────────────
BINS = list(range(800, 3601, 200))
BIN_CENTERS = np.array([(BINS[i] + BINS[i + 1]) / 2 for i in range(len(BINS) - 1)])
BIN_LABELS = [f"{b}–{b+199}" for b in BINS[:-1]]
N_BINS = len(BINS) - 1


def bin_ratings(ratings: list[int]) -> np.ndarray:
    clean = [r for r in ratings if r is not None]
    counts, _ = np.histogram(clean, bins=BINS)
    return counts.astype(float)


test_bin_counts = bin_ratings(all_test_ratings)
train_bin_counts = bin_ratings(train_ratings)
ft_bin_counts = bin_ratings(
    [idx_to_rating[i] for i in ft_solved_ids if i in idx_to_rating]
)

raw_bins_per_run = np.array([
    bin_ratings([idx_to_rating[i] for i in ids if i in idx_to_rating])
    for ids in raw_run_solved
])
raw_bin_mean = raw_bins_per_run.mean(axis=0)
raw_bin_std = raw_bins_per_run.std(axis=0)

# Solve rate = solved / total problems in that bucket
solve_rate_raw = np.where(test_bin_counts > 0, raw_bin_mean / test_bin_counts, 0.0)
solve_rate_raw_std = np.where(test_bin_counts > 0, raw_bin_std / test_bin_counts, 0.0)
solve_rate_ft = np.where(test_bin_counts > 0, ft_bin_counts / test_bin_counts, 0.0)

train_frac = train_bin_counts / train_bin_counts.sum() * 100
test_frac = test_bin_counts / test_bin_counts.sum() * 100

# ── Colours ───────────────────────────────────────────────────────────────────
C_TRAIN = "#4C72B0"
C_TEST  = "#DD8452"
C_RAW   = "#55A868"
C_FT    = "#C44E52"

# ── Figure ────────────────────────────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 9))
fig.suptitle(
    "LLaMA-3.1-8B on Codeforces: rating distributions & solve rates",
    fontsize=13, y=0.99
)

BAR_W = 82

# ── Panel 1: dataset distributions ───────────────────────────────────────────
ax1.bar(BIN_CENTERS, train_frac, width=BAR_W, alpha=0.72, color=C_TRAIN,
        label=f"Training data  (n={len(train_ratings):,} solutions)")
ax1.bar(BIN_CENTERS, test_frac, width=BAR_W * 0.46, alpha=0.88, color=C_TEST,
        label=f"Test benchmark  (n={len(all_test_ratings):,} problems)")

ax1.set_ylabel("Share of samples (%)")
ax1.set_title("Rating distribution: training solutions vs. test benchmark")
ax1.legend(framealpha=0.9, fontsize=10)
ax1.set_xticks(BIN_CENTERS)
ax1.set_xticklabels(BIN_LABELS, rotation=40, ha="right", fontsize=9)
ax1.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f%%"))
ax1.grid(axis="y", linewidth=0.4, alpha=0.5)
ax1.set_xlim(BINS[0] - 160, BINS[-1] + 160)

# Annotate counts on bars
for xc, tf, trf in zip(BIN_CENTERS, train_frac, test_frac):
    if tf > 0.1:
        ax1.text(xc - BAR_W * 0.22, tf + 0.08, f"{int(train_bin_counts[list(BIN_CENTERS).index(xc)]):,}",
                 ha="center", va="bottom", fontsize=7, color=C_TRAIN)
    if trf > 0.1:
        ax1.text(xc + BAR_W * 0.15, trf + 0.08, f"{int(test_bin_counts[list(BIN_CENTERS).index(xc)])}",
                 ha="center", va="bottom", fontsize=7, color=C_TEST)

# ── Panel 2: solve rates per rating bucket ────────────────────────────────────
W2 = BAR_W * 0.44
raw_n_avg = raw_bin_mean.sum()
ft_n = int(ft_bin_counts.sum())

ax2.bar(BIN_CENTERS - W2 * 0.6, solve_rate_raw * 100, width=W2, alpha=0.75,
        color=C_RAW, label=f"Raw model  (avg {raw_n_avg:.1f} solved / 5 runs)")
ax2.errorbar(BIN_CENTERS - W2 * 0.6, solve_rate_raw * 100,
             yerr=solve_rate_raw_std * 100,
             fmt="none", color=C_RAW, capsize=3.5, linewidth=1.3, alpha=0.9)

ax2.bar(BIN_CENTERS + W2 * 0.6, solve_rate_ft * 100, width=W2, alpha=0.75,
        color=C_FT, label=f"FT model  r16/a32 lr=1e-5 ep3  ({ft_n} solved)")

# Count labels on bars
for i, xc in enumerate(BIN_CENTERS):
    rv = raw_bin_mean[i]
    fv = ft_bin_counts[i]
    rp = solve_rate_raw[i] * 100
    fp = solve_rate_ft[i] * 100
    if rv > 0:
        ax2.text(xc - W2 * 0.6, rp + solve_rate_raw_std[i] * 100 + 0.6,
                 f"{rv:.1f}", ha="center", va="bottom", fontsize=7, color=C_RAW)
    if fv > 0:
        ax2.text(xc + W2 * 0.6, fp + 0.6,
                 f"{int(fv)}", ha="center", va="bottom", fontsize=7, color=C_FT)

ax2.set_ylabel("Solve rate within rating bucket (%)")
ax2.set_title("Solve rate by rating bucket  (raw model vs. best FT model, r16/a32 ep3)")
ax2.set_xticks(BIN_CENTERS)
ax2.set_xticklabels(BIN_LABELS, rotation=40, ha="right", fontsize=9)
ax2.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
ax2.grid(axis="y", linewidth=0.4, alpha=0.5)
ax2.set_xlim(BINS[0] - 160, BINS[-1] + 160)
ax2.set_ylim(0, max((solve_rate_raw + solve_rate_raw_std).max(),
                     solve_rate_ft.max()) * 100 * 1.25 + 3)

# Secondary axis: problem count per bucket
ax2b = ax2.twinx()
ax2b.step(np.append(BINS[:-1], BINS[-1]), np.append(test_bin_counts, test_bin_counts[-1]),
          where="post", color="grey", linewidth=1.0, linestyle="--", alpha=0.45,
          label="# problems in bucket")
ax2b.set_ylabel("# problems in bucket", color="grey", fontsize=9)
ax2b.tick_params(axis="y", colors="grey")
ax2b.set_ylim(0, test_bin_counts.max() * 4.5)

h1, l1 = ax2.get_legend_handles_labels()
h2, l2 = ax2b.get_legend_handles_labels()
ax2.legend(h1 + h2, l1 + l2, framealpha=0.9, fontsize=9, loc="upper right")

plt.tight_layout()
out_path = "rating_distributions.png"
plt.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"\nSaved → {out_path}")

# ── Print summary table ───────────────────────────────────────────────────────
print(f"\n{'Bucket':>11} | {'Train':>7} | {'Test':>5} | {'Raw(avg)':>9} | {'±':>5} | {'Raw%':>6} | {'FT':>4} | {'FT%':>6}")
print("─" * 70)
for i in range(N_BINS):
    lo, hi = BINS[i], BINS[i+1]
    print(
        f"{lo:>4}–{hi-1:<4} | "
        f"{int(train_bin_counts[i]):>7,} | "
        f"{int(test_bin_counts[i]):>5} | "
        f"{raw_bin_mean[i]:>9.1f} | "
        f"{raw_bin_std[i]:>5.2f} | "
        f"{solve_rate_raw[i]*100:>5.1f}% | "
        f"{int(ft_bin_counts[i]):>4} | "
        f"{solve_rate_ft[i]*100:>5.1f}%"
    )
print("─" * 70)
print(
    f"{'TOTAL':>11} | "
    f"{int(train_bin_counts.sum()):>7,} | "
    f"{int(test_bin_counts.sum()):>5} | "
    f"{raw_bin_mean.sum():>9.1f} | "
    f"{'':>5} | "
    f"{'':>6} | "
    f"{int(ft_bin_counts.sum()):>4} |"
)
