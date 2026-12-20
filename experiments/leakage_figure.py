"""Single-column figure for section 4.1: test RMSE as training cells within d km of each test cell are removed
(E48, results/controlled_leakage.json). Same colours and style as random_vs_block_column.png. Run from repo root."""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
                     "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7})
OUT = sys.argv[1] if len(sys.argv) > 1 else "figures/controlled_leakage_column.png"
res = json.load(open("results/controlled_leakage.json"))
cla = json.load(open("results/controlled_leakage_classical.json"))   # E48b: classical with all training cells
CLASSICAL_MAX_KM = 32   # at 64 km too few cells remain for the regional depth map (E48b, report_notes 7.59)
d = res["d_km"]
MODELS = [("classical", "Smith & Sandwell*", "#6e6e6e", "o"), ("ridge", "Ridge", "#2f6fd0", "s"),
          ("lgbm", "LightGBM", "#d62828", "^")]

fig, ax = plt.subplots(figsize=(3.25, 1.95))
x = np.arange(len(d))
for j, (key, label, col, mk) in enumerate(MODELS):
    dd = [k for k in d if key != "classical" or k <= CLASSICAL_MAX_KM]
    src = cla["rmse"] if key == "classical" else res["rmse"][key]
    v = np.array([src[str(k)] for k in dd])  # (len(dd), draws)
    m, s = v.mean(1), v.std(1, ddof=1)
    xx = x[:len(dd)] + (j - 1) * 0.08          # small offsets so the bars do not overlap
    # bars: one sample standard deviation over the eight draws, drawn as in Figure 7
    ax.errorbar(xx, m, yerr=s, color=col, lw=0, elinewidth=0.6, capsize=1.2, capthick=0.6)
    ax.plot(xx, m, color=col, marker=mk, ms=3, lw=1, label=label)
ax.set_xticks(x, [f"{k:g}" for k in d])
ax.set_xlim(-0.3, len(d) - 0.7)
ax.set_ylim(0, 760)
ax.set_xlabel("Training cells removed within $d$ (km) of each test cell")
ax.set_ylabel("Test RMSE (m)")
ax.grid(axis="y", color="0.88", lw=0.5)
ax.set_axisbelow(True)
for s_ in ("top", "right"):
    ax.spines[s_].set_visible(False)
ax.legend(loc="upper left", frameon=False, handletextpad=0.4, ncol=3, bbox_to_anchor=(0.0, 1.06), columnspacing=1.0)
fig.subplots_adjust(left=0.15, right=0.85, bottom=0.2, top=0.97)
fig.savefig(OUT, dpi=300, facecolor="white")
print("saved", OUT)
