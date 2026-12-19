"""Single-column random vs held-out figure for section 4.1 (replaces Table 1). Run from the repo root."""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
                     "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8,
                     "xtick.labelsize": 8, "ytick.labelsize": 7, "legend.fontsize": 7})
OUT = sys.argv[1] if len(sys.argv) > 1 else "figures/random_vs_block_column.png"
runs = json.load(open("results/split_comparison.json"))["runs"]
MODELS = [("Baseline 1", "Smith & Sandwell*", "#6e6e6e"),
          ("Ridge (all)", "Ridge", "#2f6fd0"),
          ("LightGBM (all)", "LightGBM", "#d62828")]

fig, ax = plt.subplots(figsize=(3.25, 1.95))
for i, (key, label, col) in enumerate(MODELS):
    blk = np.array([r["rmse"] for r in runs[f"{key} | block"]])
    rnd = np.array([r["rmse"] for r in runs[f"{key} | random"]])
    xb, xr = i - 0.17, i + 0.17
    for b, r in zip(blk, rnd):
        ax.plot([xb, xr], [b, r], color=col, lw=0.6, alpha=0.45, zorder=1)
    ax.scatter(np.full(blk.size, xb), blk, marker="s", s=14, color=col, zorder=2)
    ax.scatter(np.full(rnd.size, xr), rnd, marker="o", s=16, facecolor="white", edgecolor=col, lw=1, zorder=3)
    ratio = np.mean(blk / rnd)
    ax.text(i, max(blk.max(), rnd.max()) + 45, f"{ratio:.1f}×", ha="center", va="bottom", color=col,
            fontsize=8, fontweight="bold")
ax.set_xticks(range(len(MODELS)), [m[1] for m in MODELS])
ax.set_xlim(-0.55, len(MODELS) - 0.45)
ax.set_ylim(0, 1050)
ax.set_ylabel("Test RMSE (m)")
ax.grid(axis="y", color="0.88", lw=0.5)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(handles=[Line2D([], [], marker="s", ls="", color="0.3", ms=4, label="held-out tiles"),
                   Line2D([], [], marker="o", ls="", mfc="white", mec="0.3", ms=4.5, label="random split")],
          loc="upper right", frameon=False, handletextpad=0.3)
# equal left and right margins so the plot sits in the middle of the column (the y label only on the left
# would otherwise push it right)
fig.subplots_adjust(left=0.15, right=0.85, bottom=0.14, top=0.97)
fig.savefig(OUT, dpi=300, facecolor="white")
print("saved", OUT)
