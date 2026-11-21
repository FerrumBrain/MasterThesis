"""
Generate frame-by-frame reveal versions of Codeforces and CRUXEval bar plots.

Codeforces frames (8):
  01 – empty axes
  02 – Raw LLaMA baseline only
  03 – Raw LLaMA + GEPA baselines
  04 – all baselines
  05 – all baselines + CAST
  06 – all baselines + CAST + RUNTIME TRUNC.
  07 – all baselines + CAST + RUNTIME TRUNC. + RUNTIME SAT.
  08 – full plot (all baselines + all 4 bars)

CRUXEval frames (8, same reveal order, both subplots updated together):
  same sequence as above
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

BAR_COLORS = ["#4c78a8", "#f58518", "#e45756", "#72b7b2"]

# ── shared data ────────────────────────────────────────────────────────────────
labels  = ["CAST", "RUNTIME TRUNC.", "RUNTIME SAT.", "CFG SF"]

cf_values = [15/422*100, 19/422*100, 21/422*100, 16/422*100]
cf_solved = [15, 19, 21, 16]

cf_baselines = [
    ("Raw LLaMA 3.1-8B (avg)", 14.4/422*100, "#999999", "--"),
    ("NONE fine-tuned",        22/422*100,   "#222222", ":"),
    ("GEPA",                   19/422*100,   "#b07aa1", "-."),
]

crux_in  = [27.00, 31.63, 19.38, 30.13]
crux_out = [35.63, 47.38, 29.63, 42.25]

crux_baselines = {
    "input_free":  [("Raw LLaMA 3.1-8B", 26.73, "#999999", "--"),
                    ("NONE fine-tuned",   31.63, "#222222", ":"),
                    ("GEPA",             26.88, "#b07aa1", "-.")],
    "output_free": [("Raw LLaMA 3.1-8B", 42.75, "#999999", "--"),
                    ("NONE fine-tuned",   28.13, "#222222", ":"),
                    ("GEPA",             47.13, "#b07aa1", "-.")],
}

# reveal schedule: (n_baselines_shown, n_bars_shown)
FRAMES = [
    (0, 0),   # 01 – empty
    (1, 0),   # 02 – raw LLaMA only
    (2, 0),   # 03 – raw LLaMA + GEPA   (GEPA is index 2, so show indices 0 and 2)
    (3, 0),   # 04 – all baselines
    (3, 1),   # 05 – all + CAST
    (3, 2),   # 06 – all + CAST + RUNTIME TRUNC.
    (3, 3),   # 07 – all + CAST + RUNTIME TRUNC. + RUNTIME SAT.
    (3, 4),   # 08 – full
]

# For frame 03 we want Raw LLaMA (idx 0) and GEPA (idx 2), skipping NONE (idx 1).
# Encode as explicit index sets instead of a count.
BASELINE_SETS = [
    [],          # 01
    [0],         # 02
    [0, 2],      # 03
    [0, 1, 2],   # 04
    [0, 1, 2],   # 05
    [0, 1, 2],   # 06
    [0, 1, 2],   # 07
    [0, 1, 2],   # 08
]
BAR_COUNTS = [0, 0, 0, 0, 1, 2, 3, 4]


# ── Codeforces frames ──────────────────────────────────────────────────────────
def draw_cf_frame(ax, bl_indices, n_bars):
    x = np.arange(len(labels))

    # bars (visible ones only; invisible bars keep axis stable)
    for i, (lbl, val, solved, color) in enumerate(
            zip(labels, cf_values, cf_solved, BAR_COLORS)):
        if i < n_bars:
            bar = ax.bar(x[i], val, color=color, width=0.52, zorder=3)
            ax.text(x[i],
                    val + 0.04,
                    f"{solved}/422\n({val:.2f}%)",
                    ha="center", va="bottom", fontsize=8.5, linespacing=1.4)
        else:
            ax.bar(x[i], 0, color=color, width=0.52, zorder=3, alpha=0)

    # baselines
    bl_handles = []
    for idx in bl_indices:
        label, val, color, ls = cf_baselines[idx]
        ax.axhline(val, color=color, linestyle=ls, linewidth=1.8, zorder=4)
        ax.text(len(labels) - 0.5 + 0.08, val + 0.05,
                f"{val:.2f}%", color=color, fontsize=8, va="bottom")
        bl_handles.append(plt.Line2D([0], [0], color=color, linestyle=ls,
                                     linewidth=1.8, label=label))

    ax.set_xticks(x)
    ax.set_xticklabels([lbl if i < n_bars else "" for i, lbl in enumerate(labels)], fontsize=9)
    ax.set_ylabel("Pass@1 (%)", fontsize=10)
    ax.set_ylim(0, 6.8)
    if bl_handles:
        ax.legend(handles=bl_handles, fontsize=8.5, loc="upper left",
                  title="Baselines", title_fontsize=8.5)


for frame_i, (bl_idx, n_bars) in enumerate(zip(BASELINE_SETS, BAR_COUNTS)):
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    draw_cf_frame(ax, bl_idx, n_bars)
    plt.tight_layout()
    fname = f"codeforces_frame_{frame_i+1:02d}.png"
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {fname}")


# ── CRUXEval frames ────────────────────────────────────────────────────────────
crux_ymax = max(
    max(crux_in), max(crux_out),
    max(v for _, v, _, _ in crux_baselines["input_free"]),
    max(v for _, v, _, _ in crux_baselines["output_free"]),
)
crux_ylim = (0, crux_ymax * 1.28)


def draw_crux_frame(ax, metric_key, values, bl_indices, n_bars):
    x = np.arange(len(labels))
    ax.set_ylim(*crux_ylim)

    for i, (val, color) in enumerate(zip(values, BAR_COLORS)):
        if i < n_bars:
            ax.bar(x[i], val, color=color, width=0.52, zorder=3)
            ax.text(x[i], val + 0.4,
                    f"{val:.2f}%", ha="center", va="bottom", fontsize=8.5)
        else:
            ax.bar(x[i], 0, color=color, width=0.52, zorder=3, alpha=0)

    bl_handles = []
    for idx in bl_indices:
        label, val, color, ls = crux_baselines[metric_key][idx]
        ax.axhline(val, color=color, linestyle=ls, linewidth=1.8, zorder=4)
        ax.text(len(labels) - 0.5 + 0.08, val + 0.3,
                f"{val:.2f}%", color=color, fontsize=8, va="bottom")
        bl_handles.append(plt.Line2D([0], [0], color=color, linestyle=ls,
                                     linewidth=1.8, label=label))

    ax.set_xticks(x)
    ax.set_xticklabels([lbl if i < n_bars else "" for i, lbl in enumerate(labels)], fontsize=8.5)
    ax.set_ylabel("Pass@1 (%)", fontsize=10)
    if bl_handles:
        ax.legend(handles=bl_handles, fontsize=8, loc="upper left",
                  title="Baselines", title_fontsize=8)


for frame_i, (bl_idx, n_bars) in enumerate(zip(BASELINE_SETS, BAR_COUNTS)):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax, metric_key, values in zip(
            axes, ["input_free", "output_free"], [crux_in, crux_out]):
        draw_crux_frame(ax, metric_key, values, bl_idx, n_bars)
    plt.tight_layout()
    fname = f"cruxeval_frame_{frame_i+1:02d}.png"
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {fname}")
