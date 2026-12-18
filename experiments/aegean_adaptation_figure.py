"""Single-column Figure 7: Aegean test RMSE against the number of local measurements, (a) scattered samples
(results/aegean_fewshot.json) and (b) clustered samples (results/aegean_fewshot_tracks.json). Points are means
over the five Aegean splits, bars one sample standard deviation between splits; off-scale means are labelled. Run from the repo root:
    python experiments/aegean_adaptation_figure.py [out.png]
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
                     "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7})
OUT = sys.argv[1] if len(sys.argv) > 1 else "figures/aegean_adaptation_column.png"
W, H = 3.25, 2.45
L, R, GAP, BOT, PH = 0.46, 0.06, 0.10, 0.36, 1.42
pw = (W - L - R - GAP) / 2
fig = plt.figure(figsize=(W, H))
axes = [fig.add_axes([(L + i * (pw + GAP)) / W, BOT / H, pw / W, PH / H]) for i in range(2)]

scat = json.load(open("results/aegean_fewshot.json"))["rmse"]
clus = json.load(open("results/aegean_fewshot_tracks.json"))["rmse"]
ns = ["0", "10", "100", "1000", "10000", "all"]
x = {n: i for i, n in enumerate(ns)}
LINES = [("transfer ridge + bias", "Transfer + shift", "#85B7EB", "o", "--"),
         ("transfer ridge + affine", "Transfer + scale and shift", "#378ADD", "s", "--"),
         ("transfer ridge + local residual ridge", "Transfer + local correction", "#0C447C", "D", "-"),
         ("ridge from scratch", "Ridge from scratch", "#2f6fd0", "^", ":"),
         ("LightGBM from scratch", "LightGBM from scratch", "#d62828", "v", ":")]
YMAX = 3200
direct = float(np.mean(scat["transfer ridge"]["0"]))

for ax, r, title in ((axes[0], scat, "(a) Scattered"), (axes[1], clus, "(b) Clustered")):
    ax.plot([x["0"]], [direct], marker="o", color="0.3", ms=3.2, ls="", label="Direct transfer")
    for j, (key, label, col, mk, ls) in enumerate(LINES):
        ks = [n for n in ns if n in r.get(key, {})]
        if not ks:
            continue
        v = [np.asarray(r[key][n], dtype=float) for n in ks]
        m = np.array([a.mean() for a in v])
        s = np.array([a.std(ddof=1) for a in v])
        xs = np.array([x[n] for n in ks]) + (j - 2) * 0.09          # small offsets so the bars do not overlap
        top = YMAX * 0.93
        shown = np.minimum(m, top)
        ax.errorbar(xs, shown, yerr=[np.where(m > top, 0, np.minimum(s, shown - 1)), np.where(m > top, 0, s)], color=col, lw=0, elinewidth=0.6,
                    capsize=1.2, capthick=0.6)
        ax.plot(xs, shown, color=col, marker=mk, ms=2.8, lw=1.0, ls=ls, label=label)
        for xi, mi in zip(xs, m):
            if mi > top:                                            # off-scale mean: mark it at the top with its value
                ax.annotate(f"{mi:,.0f}", (xi, top), xytext=(3, -1), textcoords="offset points", fontsize=6.5,
                            color=col, ha="left", va="center")
    ax.set_title(title, loc="left", pad=2)
    ax.set_xticks(range(len(ns)), ["0", "10", "100", "1k", "10k", "all"])
    ax.set_xlim(-0.3, len(ns) - 0.7)
    ax.set_yscale("log")
    ax.set_ylim(330, YMAX)
    ax.set_yticks([400, 600, 1000, 1500, 2000], ["400", "600", "1000", "1500", "2000"])
    ax.minorticks_off()
    ax.grid(axis="y", color="0.9", lw=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(length=2, pad=1.5)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
axes[1].set_yticklabels([])
axes[0].set_ylabel("Test RMSE (m)", labelpad=2)
fig.text((L + pw + GAP / 2) / W, 0.02, "Local measurements", ha="center", va="bottom")
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False,
           bbox_to_anchor=(0.5, 1.0), handlelength=2.0, columnspacing=0.8, labelspacing=0.2, handletextpad=0.4)
fig.savefig(OUT, dpi=300, facecolor="white")
print("saved", OUT)
