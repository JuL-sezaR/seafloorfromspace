"""
Figures of the report appendix, drawn from saved results (nothing is retrained):
  figures/appendix_local_layout.png   random and clustered local cells (Aegean seed 0, first draw, n = 1,000, the
                                      samples of aegean_fewshot.py and aegean_fewshot_tracks.py) and the test RMSE
  results/appendix_layout_coverage.json  share of the depth range of the training cells seen by each sample (15 draws)
  figures/appendix_gap_distance.png   ridge and LightGBM against the distance to the nearest training cell
                                      (results/review9_gap_size.json, 12 draws)

    python -m experiments.appendix_figures
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.spatial import cKDTree

from experiments.aegean_fewshot_tracks import track_sample
from experiments.aegean_prepare import AEG
from experiments.aegean_transfer import aegean_roles
from experiments.aegean_transfer import read as aread
from src.evaluate import RESULTS
from src.split import ROLE_TEST, ROLE_TRAIN

NAVY, TEAL, RED, PURPLE, BLUE = "#1c4e80", "#1a8a85", "#d62828", "#7d3c98", "#2f6fd0"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "font.size": 9,
                     "mathtext.fontset": "stix", "axes.linewidth": 0.7, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 400})


def local_layout():
    ae = dict(np.load(AEG / "cells.npz"))
    depth = aread(AEG, "depth_480m.tif")
    labelled = (aread(AEG, "validfrac_480m.tif") >= 0.5) & np.isfinite(depth)
    row, col, lon, lat = ae["row"], ae["col"], ae["lon"], ae["lat"]
    rc = aegean_roles(depth, labelled, 0)[row, col]
    pool, te = np.flatnonzero(rc == ROLE_TRAIN), np.flatnonzero(rc == ROLE_TEST)
    n = 1000
    rnd = np.random.default_rng(n).choice(pool, n, replace=False)
    xy = np.column_stack([row[pool], col[pool]]).astype("float64")
    clu = track_sample(pool, cKDTree(xy), xy, n, np.random.default_rng(n))
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.45), gridspec_kw={"width_ratios": [1, 1, 1.3], "wspace": 0.12})
    for ax, idx, title in ((axs[0], rnd, "(a) 1,000 random cells"), (axs[1], clu, "(b) 1,000 clustered cells")):
        ax.plot(lon[pool][::7], lat[pool][::7], ",", color="#b9cde6", rasterized=True)
        ax.plot(lon[te][::7], lat[te][::7], ",", color="#f3c1bb", rasterized=True)
        ax.plot(lon[idx], lat[idx], "o", ms=1.5, mew=0, color=NAVY)
        ax.set_title(title, loc="left", fontsize=9.5, pad=4)
        ax.set_xlim(23.25, 29), ax.set_ylim(34, 41), ax.set_aspect(1 / np.cos(np.radians(37.5)))
        ax.set_xticks([24, 26, 28], ["24°E", "26°E", "28°E"]), ax.set_yticks([35, 37, 39, 41], ["35°N", "37°N", "39°N", "41°N"])
        ax.tick_params(length=2, labelsize=8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(True)
    axs[1].set_yticklabels([])
    box = axs[2].get_position()
    axs[2].set_position([box.x0 + 0.055, box.y0, box.width - 0.03, box.height])
    print("depth range (10-90%) random", np.percentile(ae["depth"][rnd], [10, 90]).round(), "clustered",
          np.percentile(ae["depth"][clu], [10, 90]).round())
    fr = json.loads((RESULTS / "aegean_fewshot.json").read_text())["rmse"]
    ft = json.loads((RESULTS / "aegean_fewshot_tracks.json").read_text())["rmse"]
    ax = axs[2]
    for key, lab, c, m in (("transfer ridge + affine", "Scale + shift", PURPLE, "s"),
                           ("transfer ridge + local residual ridge", "Residual fit", NAVY, "D"),
                           ("ridge from scratch", "Local ridge", TEAL, "^"), ("LightGBM from scratch", "Local LightGBM", RED, "v")):
        for d, ls, mfc in ((fr, ":", "white"), (ft, "-", c)):
            ns = [k for k in ("100", "1000", "10000") if k in d[key]]
            ax.plot([int(k) for k in ns], [np.mean(d[key][k]) for k in ns], ls=ls, marker=m, color=c, mfc=mfc, ms=4, lw=1.2)
    ax.axhline(np.mean(fr["ridge from scratch"]["all"]), color="0.45", lw=0.8, ls="--")
    ax.set_xscale("log"), ax.set_yscale("log"), ax.set_xlim(75, 14000)
    ax.set_xticks([100, 1000, 10000], ["100", "1,000", "10,000"]), ax.set_yticks([500, 1000, 2000, 5000, 10000], ["500", "1,000", "2,000", "5,000", "10,000"])
    ax.minorticks_off(), ax.grid(axis="y", color="0.9", lw=0.6), ax.set_axisbelow(True)
    ax.set_xlabel("Local training cells"), ax.set_ylabel("Test RMSE (m)", labelpad=1)
    ax.set_title("(c) Error by layout", loc="left", fontsize=9.5, pad=4), ax.tick_params(length=2, labelsize=8)
    h = [Line2D([], [], color=c, marker=m, ms=4, lw=1.2, label=l) for l, c, m in
         (("Scale + shift", PURPLE, "s"), ("Residual fit", NAVY, "D"), ("Local ridge", TEAL, "^"), ("Local LightGBM", RED, "v"))]
    h += [Line2D([], [], color="0.3", lw=1.2, label="clustered"), Line2D([], [], color="0.3", lw=1.2, ls=":", label="random")]
    ax.legend(handles=h, fontsize=7.5, frameon=False, loc="upper right", handlelength=2, labelspacing=0.25, borderaxespad=0)
    fig.savefig("figures/appendix_local_layout.png", bbox_inches="tight", pad_inches=0.02)


def local_maps():
    """The two maps alone, for the report (the error curves are in experiments/aegean_layout_panels.py)."""
    ae = dict(np.load(AEG / "cells.npz"))
    depth, land = aread(AEG, "depth_480m.tif"), aread(AEG, "land_mask_480m.tif") > 0.5
    labelled = (aread(AEG, "validfrac_480m.tif") >= 0.5) & np.isfinite(depth)
    row, col, lon, lat = ae["row"], ae["col"], ae["lon"], ae["lat"]
    rc = aegean_roles(depth, labelled, 0)[row, col]
    pool, te = np.flatnonzero(rc == ROLE_TRAIN), np.flatnonzero(rc == ROLE_TEST)
    n = 1000
    rnd = np.random.default_rng(n).choice(pool, n, replace=False)
    xy = np.column_stack([row[pool], col[pool]]).astype("float64")
    clu = track_sample(pool, cKDTree(xy), xy, n, np.random.default_rng(n))
    ext = [23.25, 29, 34, 41]
    fig, axs = plt.subplots(1, 2, figsize=(4.3, 2.75), gridspec_kw={"wspace": 0.06})
    for ax, idx, title, ms in ((axs[0], rnd, "(a) 1,000 random cells", 1.6), (axs[1], clu, "(b) 1,000 clustered cells", 2.6)):
        ax.imshow(np.where(land, 1.0, np.nan), extent=ext, cmap="Greys", vmin=0, vmax=3, aspect="auto")
        ax.plot(lon[pool][::3], lat[pool][::3], ",", color="#a9c4e6", rasterized=True)
        ax.plot(lon[te][::3], lat[te][::3], ",", color="#f2b8b0", rasterized=True)
        ax.plot(lon[idx], lat[idx], "o", ms=ms, mew=0, color="#0b3a75")
        ax.set_title(title, loc="left", fontsize=9.5, pad=3)
        ax.set_xlim(ext[:2]), ax.set_ylim(ext[2:]), ax.set_aspect(1 / np.cos(np.radians(37.5)))
        ax.set_xticks([24, 26, 28], ["24°E", "26°E", "28°E"]), ax.set_yticks([35, 37, 39, 41], ["35°N", "37°N", "39°N", "41°N"])
        ax.tick_params(length=2, labelsize=8.5)
        for side in ("top", "right"):
            ax.spines[side].set_visible(True)
    axs[1].set_yticklabels([])
    fig.savefig("figures/appendix_local_maps.png", bbox_inches="tight", pad_inches=0.02)


def layout_coverage():
    ae = dict(np.load(AEG / "cells.npz"))
    depth = aread(AEG, "depth_480m.tif")
    labelled = (aread(AEG, "validfrac_480m.tif") >= 0.5) & np.isfinite(depth)
    d, out = ae["depth"], {}
    span = lambda v: float(np.ptp(np.percentile(v, [5, 95])))
    for seed in range(5):
        pool = np.flatnonzero(aegean_roles(depth, labelled, seed)[ae["row"], ae["col"]] == ROLE_TRAIN)
        xy = np.column_stack([ae["row"][pool], ae["col"][pool]]).astype("float64")
        tree = cKDTree(xy)
        for n in (100, 1000):
            for k in range(3):
                rnd = np.random.default_rng(1000 * seed + k + n).choice(pool, n, replace=False)
                clu = track_sample(pool, tree, xy, n, np.random.default_rng(1000 * seed + k + n))
                for name, i in (("random", rnd), ("clustered", clu)):
                    out.setdefault(f"{name} {n}", []).append(span(d[i]) / span(d[pool]))
    out = {k: {"mean_share_of_5_95_depth_range": float(np.mean(v)), "draws": len(v)} for k, v in out.items()}
    print(out)
    (RESULTS / "appendix_layout_coverage.json").write_text(json.dumps(out, indent=1))


def gap_distance():
    g = json.loads((RESULTS / "review9_gap_size.json").read_text())
    d = g["d_km"]
    r, l = (np.array([g["rmse"][m][str(k)] for k in d]) for m in ("ridge", "lgbm"))
    print("wins of LightGBM", [(k, int((b < a).sum())) for k, a, b in zip(d, r, l)], r.mean(1).round(), l.mean(1).round())
    fig, ax = plt.subplots(figsize=(4.3, 2.1))
    for v, c, m, lab, o in ((r, BLUE, "s", "Ridge", -2.5), (l, RED, "^", "LightGBM", 2.5)):
        ax.errorbar(np.array(d) + o, v.mean(1), v.std(1, ddof=1), color=c, marker=m, ms=4, lw=1.3, elinewidth=0.8, capsize=2, label=lab)
    for k, a, b in zip(d, r, l):
        ax.text(k, 775, f"{int((b < a).sum())}/12", ha="center", fontsize=8.5, color=RED)
    ax.text(-22, 850, "Draws in which LightGBM is better:", fontsize=8.5, color=RED)
    ax.set_xlim(-22, 235), ax.set_ylim(0, 760), ax.set_xticks(d)
    ax.set_xlabel("Training cells removed within this distance (km)"), ax.set_ylabel("Test RMSE (m)")
    ax.grid(axis="y", color="0.9", lw=0.6), ax.set_axisbelow(True), ax.tick_params(length=2, labelsize=8.5)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    fig.savefig("figures/appendix_gap_distance.png", bbox_inches="tight", pad_inches=0.02)


if __name__ == "__main__":
    local_layout()
    local_maps()
    layout_coverage()
    gap_distance()
