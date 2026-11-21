"""
Generate bar plots for Codeforces and CRUXEval results.
Only representations analysed in the thesis analysis section are included.
Baselines (raw LLaMA and NONE fine-tuned) are drawn as horizontal reference lines.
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

# ──────────────────────────────────────────────────────────────────────────────
# Codeforces
# ──────────────────────────────────────────────────────────────────────────────
cf_labels  = ["CAST", "RUNTIME TRUNC.", "RUNTIME SAT.", "CFG SF"]
cf_values  = [15/422*100, 19/422*100, 21/422*100, 16/422*100]
cf_solved  = [15, 19, 21, 16]

cf_baselines = [
    ("Raw LLaMA 3.1-8B (avg)",  14.4/422*100, "#999999", "--"),
    ("NONE fine-tuned",         22/422*100,   "#222222", ":"),
    ("GEPA",                    19/422*100,   "#b07aa1", "-."),
]

fig, ax = plt.subplots(figsize=(7.5, 4.2))
x = np.arange(len(cf_labels))
bars = ax.bar(x, cf_values, color=BAR_COLORS, width=0.52, zorder=3)

for bar, pct, solved in zip(bars, cf_values, cf_solved):
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.04,
            f"{solved}/422\n({pct:.2f}%)",
            ha="center", va="bottom", fontsize=8.5, linespacing=1.4)

bl_handles = []
for label, val, color, ls in cf_baselines:
    line = ax.axhline(val, color=color, linestyle=ls, linewidth=1.8, zorder=4)
    ax.text(len(cf_labels) - 0.5 + 0.08, val + 0.05,
            f"{val:.2f}%", color=color, fontsize=8, va="bottom")
    bl_handles.append(plt.Line2D([0], [0], color=color, linestyle=ls,
                                 linewidth=1.8, label=label))

ax.set_xticks(x)
ax.set_xticklabels(cf_labels, fontsize=9)
ax.set_ylabel("Pass@1 (%)", fontsize=10)
ax.set_ylim(0, 6.8)

ax.legend(handles=bl_handles, fontsize=8.5, loc="upper left",
          title="Baselines", title_fontsize=8.5)

plt.tight_layout()
plt.savefig("codeforces_best_results.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved codeforces_best_results.png")

# ──────────────────────────────────────────────────────────────────────────────
# CRUXEval
# ──────────────────────────────────────────────────────────────────────────────
crux_labels = ["CAST", "RUNTIME TRUNC.", "RUNTIME SAT.", "CFG SF"]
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

crux_ymax = max(
    max(crux_in), max(crux_out),
    max(v for _, v, _, _ in crux_baselines["input_free"]),
    max(v for _, v, _, _ in crux_baselines["output_free"]),
)
crux_ylim = (0, crux_ymax * 1.28)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

for ax, metric_key, values in zip(
    axes,
    ["input_free", "output_free"],
    [crux_in, crux_out],
):
    x = np.arange(len(crux_labels))
    bars = ax.bar(x, values, color=BAR_COLORS, width=0.52, zorder=3)

    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.4,
                f"{val:.2f}%", ha="center", va="bottom", fontsize=8.5)

    ax.set_ylim(*crux_ylim)

    bl_handles = []
    for label, val, color, ls in crux_baselines[metric_key]:
        ax.axhline(val, color=color, linestyle=ls, linewidth=1.8, zorder=4)
        ax.text(len(crux_labels) - 0.5 + 0.08, val + 0.3,
                f"{val:.2f}%", color=color, fontsize=8, va="bottom")
        bl_handles.append(plt.Line2D([0], [0], color=color, linestyle=ls,
                                     linewidth=1.8, label=label))

    ax.set_xticks(x)
    ax.set_xticklabels(crux_labels, fontsize=8.5)
    ax.set_ylabel("Pass@1 (%)", fontsize=10)

    ax.legend(handles=bl_handles, fontsize=8, loc="upper left",
              title="Baselines", title_fontsize=8)


plt.tight_layout()
plt.savefig("cruxeval_best_results.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved cruxeval_best_results.png")
