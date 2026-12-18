"""Full-width figure for section 4.3: test RMSE of the five models by water depth, terrain class, sediment thickness,
satellite gravity error and distance to the training data, and the bias by water depth.
Reads results/depth_terrain_breakdown.json (E43), results/error_breakdown_extended.json (E62) and
results/distance_error.json (E34). Run from the repo root:
    python experiments/error_breakdown_figure.py figures/error_breakdown_full.png"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
                     "mathtext.fontset": "stix", "font.size": 8.5, "axes.labelsize": 8.5, "axes.titlesize": 8.5,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 8})
OUT = sys.argv[1] if len(sys.argv) > 1 else "figures/error_breakdown_full.png"
dt = json.load(open("results/depth_terrain_breakdown.json"))["groups"]
ex = json.load(open("results/error_breakdown_extended.json"))
de = json.load(open("results/distance_error.json"))
MODELS = [("Classical", "linear", "Smith & Sandwell*", "#6e6e6e", "o"), ("Ridge", "ridge", "Ridge", "#2f6fd0", "s"),
          ("LightGBM", "lgbm", "LightGBM", "#d62828", "^"), ("Ridge + MLP", "pointwise", "Ridge + MLP", "#2a9d8f", "D"),
          ("Ridge + U-Net", "unet", "Ridge + U-Net", "#e9a23b", "v")]
DEPTH = ["<1 km", "1-2 km", "2-3 km", "3-4 km", "4-5 km", ">5 km"]
DEPTH_T = ["<1", "1–2", "2–3", "3–4", "4–5", ">5"]

panels = [
    ("(a) RMSE by water depth", DEPTH_T, "Water depth (km)", True,
     lambda m, k: [dt["depth"][b]["models"][m]["mean"] for b in DEPTH]),
    ("(b) Bias by water depth", DEPTH_T, "Water depth (km)", False,
     lambda m, k: [ex["bias_by_depth"][m][b] for b in DEPTH]),
    ("(c) RMSE by terrain class", ["Seamount", "Slope", "Flat", "Other"], "Terrain class", True,
     lambda m, k: [dt["terrain"][b]["models"][m]["mean"] for b in ("seamount/ridge", "slope/canyon", "abyssal plain", "other")]),
    ("(d) RMSE by sediment thickness", ["<0.5", "0.5–1", "1–2", "2–4", ">4"], "Sediment thickness (km)", True,
     lambda m, k: list(ex["rmse_by"]["sediment"][m].values())),
    ("(e) RMSE by gravity error", ["<1", "1–2", "2–4", ">4"], "Error of satellite gravity (mGal)", True,
     lambda m, k: list(ex["rmse_by"]["grav_error"][m].values())),
    ("(f) RMSE by distance to training data", ["16–30", "30–50", "50–100", "≥100"], "Distance to nearest training cell (km)",
     True, lambda m, k: de["rmse"][k]),
]

fig, axs = plt.subplots(2, 3, figsize=(6.75, 3.1))
for ax, (title, ticks, xlabel, logy, get) in zip(axs.ravel(), panels):
    x = np.arange(len(ticks))
    for name, key, label, col, mk in MODELS:
        if not logy and name == "Classical":
            continue
        ax.plot(x, get(name, key), color=col, marker=mk, ms=3, lw=0.9, label=label)
    ax.set_xticks(x, ticks)
    ax.set_xlim(-0.4, len(ticks) - 0.6)
    ax.set_xlabel(xlabel, labelpad=1)
    ax.set_title(title, loc="left", pad=3)
    if logy:
        ax.set_yscale("log")
        ax.set_yticks([200, 300, 500, 1000, 2000], ["200", "300", "500", "1000", "2000"])
        ax.minorticks_off()
        ax.set_ylim(150, 2300)
    else:
        ax.axhline(0, color="0.4", lw=0.6)
        ax.set_ylim(-620, 400)
        ax.set_yticks([-500, -250, 0, 250])
    ax.grid(axis="y", color="0.88", lw=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(length=2, pad=1.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axs[0, 0].set_ylabel("Test RMSE (m)")
axs[1, 0].set_ylabel("Test RMSE (m)")
axs[0, 1].set_ylabel("Mean error (m)")
h, l = axs[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.0), handlelength=1.8,
           columnspacing=1.4, handletextpad=0.4)
fig.subplots_adjust(left=0.07, right=0.99, bottom=0.125, top=0.865, wspace=0.28, hspace=0.78)
fig.savefig(OUT, dpi=300, facecolor="white")
print("saved", OUT)
