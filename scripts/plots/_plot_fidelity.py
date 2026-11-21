"""
Generate generation-fidelity bar plots for each representation in the analysis section.
Each bar is split: bottom (green) = solved, top (red) = unsolved, showing solve rate within each category.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "sans-serif",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.linestyle": ":",
    "grid.alpha": 0.45,
    "axes.axisbelow": True,
})

GREEN = "#2ca02c"
RED   = "#d62728"
GRAY  = "#aaaaaa"

def make_fidelity_plot(title, categories, counts, solved, filename, n_total):
    """
    categories: list of str
    counts:     list of int (total in each category)
    solved:     list of int (solved in each category)
    """
    unsolved = [c - s for c, s in zip(counts, solved)]
    pcts     = [c / n_total * 100 for c in counts]

    # Separate fidelity categories from infrastructure failures
    # Infrastructure failures (0 solved, grouped at end): shown in gray
    # We mark them by checking if solved == 0 AND they're timeout/error/no-code-block
    # Instead, we color by solved>0 capability: green/red split for all
    x = np.arange(len(categories))
    width = 0.55

    fig, ax = plt.subplots(figsize=(max(6.5, len(categories) * 1.15), 4.6))

    bars_unsolved = ax.bar(x, unsolved, width, color=RED,   label="Unsolved", zorder=3)
    bars_solved   = ax.bar(x, solved,   width, color=GREEN, label="Solved",   zorder=3,
                           bottom=[0] * len(solved))

    # Overlap: draw solved on bottom, unsolved on top
    # (already done above with bottom=0 for solved — need to stack unsolved on top of solved)
    # Redo properly:
    ax.cla()
    ax.set_axisbelow(True)
    ax.grid(True, linestyle=":", alpha=0.45)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)

    bars_s = ax.bar(x, solved,   width, color=GREEN, label="Solved",   zorder=3)
    bars_u = ax.bar(x, unsolved, width, color=RED,   label="Unsolved", zorder=3,
                    bottom=solved)

    # Annotate each bar with: total count (%), and solve rate inside bar
    for i, (cat, cnt, sol, pct) in enumerate(zip(categories, counts, solved, pcts)):
        total_h = cnt  # bar height in count space
        # Solve rate label inside green portion (only if solved > 0)
        if sol > 0:
            solve_rate = sol / cnt * 100
            ax.text(x[i], sol / 2, f"{solve_rate:.0f}%",
                    ha="center", va="center", fontsize=7.5,
                    color="white", fontweight="bold", zorder=5)
        # Top label: total count and % of all 422
        ax.text(x[i], cnt + n_total * 0.008,
                f"{cnt}\n({pct:.1f}%)",
                ha="center", va="bottom", fontsize=7.5, linespacing=1.35, zorder=5)

    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=8.5, wrap=True)
    ax.set_ylabel("Problem count", fontsize=10)
    ax.set_ylim(0, max(counts) * 1.32)
    ax.set_title(title, fontsize=11, pad=10)
    ax.legend(fontsize=9, loc="upper right")

    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {filename}")


# ──────────────────────────────────────────────────────────────────────────────
# CAST  (best: two-step ep=5, n=422, total solved=15)
# tab:cast_quality
# ──────────────────────────────────────────────────────────────────────────────
make_fidelity_plot(
    title="CAST — Generation Fidelity",
    categories=["Exact\nmatch", "Mismatch", "Invalid\nJSON", "No code\nblock", "Unparseable\ncode"],
    counts =[322, 50, 26, 23, 1],
    solved =[14,   1,  0,  0, 0],
    filename="fidelity_cast.png",
    n_total=422,
)

# ──────────────────────────────────────────────────────────────────────────────
# CFG SF  (best: single-step ep=7, n=422, total solved=16)
# tab:cfg_quality
# ──────────────────────────────────────────────────────────────────────────────
make_fidelity_plot(
    title="CFG SF — Generation Fidelity",
    categories=["Exact\nmatch", "Mismatch", "CFG\ntruncated", "Code\ntruncated",
                "JSON\nparse error", "Provider\nfailed"],
    counts =[51, 324, 23, 13, 9, 2],
    solved =[ 7,   9,  0,  0, 0, 0],
    filename="fidelity_cfg_sf.png",
    n_total=422,
)

# ──────────────────────────────────────────────────────────────────────────────
# RUNTIME TRUNC  (best: single-step ep=7, n=422, total solved=19)
# tab:trunc_quality
# ──────────────────────────────────────────────────────────────────────────────
make_fidelity_plot(
    title="RUNTIME TRUNC — Generation Fidelity",
    categories=["Full\nmatch", "Partial\nmatch", "Path\nmismatch",
                "Provider\ntimeout", "Provider\nerror", "No code\nblock"],
    counts =[26,  80, 238, 14, 33, 31],
    solved =[10,   1,   8,  0,  0,  0],
    filename="fidelity_runtime_trunc.png",
    n_total=422,
)

# ──────────────────────────────────────────────────────────────────────────────
# RUNTIME SAT  (best: two-step ep=5, n=422, total solved=21)
# tab:sat_quality
# ──────────────────────────────────────────────────────────────────────────────
make_fidelity_plot(
    title="RUNTIME SAT — Generation Fidelity",
    categories=["Full\nmatch", "Partial\nmatch", "Path\nmismatch",
                "Provider\ntimeout", "Provider\nerror", "No code\nblock"],
    counts =[25, 232, 75, 8, 36, 46],
    solved =[17,   2,  2, 0,  0,  0],
    filename="fidelity_runtime_sat.png",
    n_total=422,
)
