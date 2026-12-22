"""
Panels (c) and (d) of the report's Aegean figure: test RMSE against the number of local cells, for cells drawn at
random (results/aegean_fewshot.json) and in patches of 50 neighbouring cells (results/aegean_fewshot_tracks.json).
Markers: mean over the five Aegean splits; bars: lowest and highest split. Nothing is retrained.

    python -m experiments.aegean_layout_panels      # -> figures/aegean_layout_panels.png
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from src.evaluate import RESULTS

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 7, "axes.linewidth": 0.7})
M = [("transfer ridge + bias", "Shift", "#d17a00", "o", "--"), ("transfer ridge + affine", "Scale + shift", "#8e44ad", "s", "--"),
     ("transfer ridge + local residual ridge", "Residual fit", "#0b4a8a", "D", "-"),
     ("ridge from scratch", "Local ridge", "#0a8a78", "^", ":"), ("LightGBM from scratch", "Local LightGBM", "#d62828", "v", ":")]
W, H = 1892 / 600, 1212 / 600


def main():
    data = [json.loads((RESULTS / f"{n}.json").read_text())["rmse"] for n in ("aegean_fewshot", "aegean_fewshot_tracks")]
    ref = np.mean(data[0]["ridge from scratch"]["all"])
    fig = plt.figure(figsize=(W, H), dpi=600)
    top, bot = 1 - 93 / 1212, 1 - 857 / 1212
    axs = [fig.add_axes([x, bot, 0.395, top - bot]) for x in (0.165, 0.595)]
    for ax, d, title in zip(axs, data, ("(c) Random cells", "(d) Clustered cells")):
        ax.axhline(ref, color="0.4", lw=0.7, ls=(0, (4, 2)), zorder=1)
        for k, (key, _, c, m, ls) in enumerate(M):
            ns = [n for n in ("100", "1000", "10000") if n in d[key]]
            v = np.array([d[key][n] for n in ns], float)
            x = np.array([{"100": 0, "1000": 1, "10000": 2}[n] for n in ns]) + (k - 2) * 0.1
            ax.plot(x, v.mean(1), ls=ls, marker=m, ms=3.2, lw=0.9, color=c, mew=0, zorder=3)
            ax.vlines(x, v.min(1), v.max(1), color=c, lw=0.7, zorder=2)
        ax.set_yscale("log"), ax.set_ylim(270, 50000), ax.set_xlim(-0.42, 2.42), ax.minorticks_off()
        ax.set_xticks([0, 1, 2], ["100", "1k", "10k"]), ax.set_yticks([300, 1000, 3000, 10000, 30000])
        ax.set_title(title, loc="left", fontsize=7.9, pad=2.5), ax.tick_params(length=2, width=0.6, pad=1.5, labelsize=7)
        ax.grid(axis="y", color="0.85", lw=0.5), ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_xlabel("Local training cells", fontsize=7.3, labelpad=2)
    axs[0].set_yticklabels(["300", "1,000", "3,000", "10,000", "30,000"]), axs[1].set_yticklabels([])
    axs[0].set_ylabel("Test RMSE (m)", fontsize=7.3, labelpad=1.5)
    h = [Line2D([], [], color=c, marker=m, ls=ls, ms=3.2, lw=0.9, mew=0, label=l) for _, l, c, m, ls in M]
    h.append(Line2D([], [], color="0.4", lw=0.7, ls=(0, (4, 2)), label="All local cells"))
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.55, -0.012), ncol=3, frameon=False, fontsize=6.8,
               handlelength=2, columnspacing=1.0, handletextpad=0.4, labelspacing=0.3)
    fig.savefig("figures/aegean_layout_panels.png", dpi=600, facecolor="white")


if __name__ == "__main__":
    main()
