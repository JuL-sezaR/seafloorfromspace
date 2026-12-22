"""
The Aegean figure of the report, drawn at its printed size (5.5 in wide) with larger text: (a) survey depth, (b) tile
split of Aegean seed 0, (c, d) test RMSE against the number of local cells, drawn at random (results/aegean_fewshot.json)
or in patches of 50 neighbouring cells (results/aegean_fewshot_tracks.json). Nothing is retrained.

    python -m experiments.aegean_figure_v17 [out.png]      (as aegean_figure_v14.py, with text of 8.2-9 pt)
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from experiments.aegean_layout_panels import M
from experiments.aegean_prepare import AEG
from experiments.aegean_transfer import aegean_roles
from src.evaluate import RESULTS
from src.split import ROLE_BUFFER, ROLE_TEST, ROLE_TRAIN, ROLE_VAL

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 7.6, "axes.linewidth": 0.7})
ROLE_COLORS = ["#2f6fd0", "#e69a00", "#d62828", "#151a22"]
TILE_BG = {ROLE_TRAIN: "#4c9be8", ROLE_VAL: "#f2b134", ROLE_TEST: "#e4572e"}
TITLE, LABEL, TICK, LEG = 9.0, 8.6, 8.2, 8.2


def read(name):
    with rasterio.open(AEG / name) as s:
        b = s.bounds
        return s.read(1).astype("float64"), [b.left, b.right, b.bottom, b.top]


def main():
    depth, ext = read("depth_480m.tif")
    frac, _ = read("validfrac_480m.tif")
    land = read("land_mask_480m.tif")[0] > 0.5
    labelled = (frac >= 0.5) & np.isfinite(depth)
    roles = aegean_roles(depth, labelled, 0).astype("float32")
    roles[roles < 0] = np.nan
    shown = np.where(labelled & ~land, depth, np.nan) / 1000

    W, L, GAP, MH, BOT, TOP = 5.5, 0.40, 0.09, 1.25, 0.68, 0.175
    MW = MH / ((ext[3] - ext[2]) / (ext[1] - ext[0]))
    H = BOT + MH + TOP
    fig = plt.figure(figsize=(W, H), dpi=600)
    box = lambda x, y, w, h: fig.add_axes([x / W, y / H, w / W, h / H])
    ax, bx = box(L, BOT, MW, MH), box(L + MW + GAP, BOT, MW, MH)
    for a in (ax, bx):
        a.imshow(np.where(land, 1.0, np.nan), extent=ext, cmap="Greys", vmin=0, vmax=3, zorder=1)
    im = ax.imshow(shown, extent=ext, cmap="YlGnBu_r", vmin=-4.5, vmax=0, interpolation="nearest", zorder=2)
    cb = fig.colorbar(im, cax=box(L + 0.04 * MW, 0.405, 0.92 * MW, 0.07), orientation="horizontal")
    cb.set_ticks([-4, -3, -2, -1, 0])
    cb.ax.tick_params(labelsize=TICK, length=2, width=0.6, pad=1)
    cb.set_label("Depth (km)", fontsize=LABEL, labelpad=0.5)

    lon = ext[0] + (np.arange(depth.shape[1]) + 0.5) * (ext[1] - ext[0]) / depth.shape[1]
    lat = ext[3] - (np.arange(depth.shape[0]) + 0.5) * (ext[3] - ext[2]) / depth.shape[0]
    TX, TY = np.meshgrid(np.floor(lon).astype(int), np.floor(lat).astype(int))
    for tx in np.unique(TX):
        for ty in np.unique(TY):
            r = roles[(TX == tx) & (TY == ty) & np.isfinite(roles)]
            if r.size == 0:
                continue
            r = ROLE_TRAIN if np.all((r == ROLE_TRAIN) | (r == ROLE_BUFFER)) else int(np.max(r[r != ROLE_BUFFER]))
            bx.add_patch(Rectangle((tx, ty), 1, 1, facecolor=TILE_BG[r], alpha=0.16, edgecolor="none", zorder=0.5))
    h2, w2 = (roles.shape[0] // 2) * 2, (roles.shape[1] // 2) * 2
    blk = roles[:h2, :w2].reshape(h2 // 2, 2, w2 // 2, 2)
    pooled = np.max(np.where(np.isnan(blk), -np.inf, blk), axis=(1, 3))
    pooled = np.where(np.isinf(pooled), np.nan, pooled)
    ext2 = [ext[0], ext[0] + w2 * (ext[1] - ext[0]) / roles.shape[1],
            ext[3] - h2 * (ext[3] - ext[2]) / roles.shape[0], ext[3]]
    bx.imshow(pooled, extent=ext2, cmap=ListedColormap(ROLE_COLORS), vmin=-0.5, vmax=3.5, interpolation="nearest", zorder=2)
    for x in range(24, 30):
        bx.axvline(x, color="0.55", lw=0.4, zorder=3)
    for y in range(35, 41):
        bx.axhline(y, color="0.55", lw=0.4, zorder=3)
    fig.legend(handles=[Patch(color=c, label=n) for c, n in zip(ROLE_COLORS, ("Train", "Validation", "Test", "Buffer"))],
               loc="upper center", bbox_to_anchor=((L + 1.5 * MW + GAP + 0.03) / W, 0.50 / H), ncol=2, frameon=False,
               fontsize=LEG, handlelength=0.8, handleheight=0.65, labelspacing=0.3, columnspacing=0.6, handletextpad=0.35,
               borderaxespad=0)
    for a, title in ((ax, "(a) Survey depth"), (bx, "(b) Tile split, seed 0")):
        a.set_xlim(ext[0], ext[1]), a.set_ylim(ext[2], ext[3])
        a.set_xticks([24, 26, 28], ["24°E", "26°E", "28°E"]), a.set_yticks([35, 37, 39, 41])
        a.tick_params(length=2, width=0.6, pad=1.5, labelsize=TICK)
        a.set_title(title, loc="left", fontsize=TITLE, pad=2.5)
    ax.set_yticklabels(["35°N", "37°N", "39°N", "41°N"]), bx.set_yticklabels([])
    bx.tick_params(axis="y", length=0)

    data = [json.loads((RESULTS / f"{n}.json").read_text())["rmse"] for n in ("aegean_fewshot", "aegean_fewshot_tracks")]
    ref = np.mean(data[0]["ridge from scratch"]["all"])
    X0, R, G2 = 3.14, 0.03, 0.10
    PW = (W - X0 - R - G2) / 2
    axs = [box(X0 + i * (PW + G2), BOT, PW, MH) for i in range(2)]
    for a, d, title in zip(axs, data, ("(c) Random cells", "(d) Clustered cells")):
        a.axhline(ref, color="0.4", lw=0.8, ls=(0, (4, 2)), zorder=1)
        for k, (key, _, c, m, ls) in enumerate(M):
            ns = [n for n in ("100", "1000", "10000") if n in d[key]]
            v = np.array([d[key][n] for n in ns], float)
            x = np.array([{"100": 0, "1000": 1, "10000": 2}[n] for n in ns]) + (k - 2) * 0.12
            a.plot(x, v.mean(1), ls=ls, marker=m, ms=3.4, lw=1.0, color=c, mew=0, zorder=3)
            a.vlines(x, v.min(1), v.max(1), color=c, lw=0.8, zorder=2)
        a.set_yscale("log"), a.set_ylim(270, 50000), a.set_xlim(-0.42, 2.42), a.minorticks_off()
        a.set_xticks([0, 1, 2], ["100", "1k", "10k"]), a.set_yticks([300, 1000, 3000, 10000, 30000])
        a.set_title(title, loc="left", fontsize=TITLE, pad=2.5)
        a.tick_params(length=2, width=0.6, pad=1.5, labelsize=TICK)
        a.grid(axis="y", color="0.85", lw=0.5), a.set_axisbelow(True)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
        a.set_xlabel("Local training cells", fontsize=LABEL, labelpad=1)
    axs[0].set_yticklabels(["300", "1,000", "3,000", "10,000", "30,000"]), axs[1].set_yticklabels([])
    axs[0].set_ylabel("Test RMSE (m)", fontsize=LABEL, labelpad=1.5)
    h = [Line2D([], [], color=c, marker=m, ls=ls, ms=3.4, lw=1.0, mew=0, label=l) for _, l, c, m, ls in M]
    h.append(Line2D([], [], color="0.4", lw=0.8, ls=(0, (4, 2)), label="All local cells"))
    fig.legend(handles=h, loc="upper right", bbox_to_anchor=((W - 0.0) / W, 0.352 / H), ncol=3, frameon=False,
               fontsize=LEG, handlelength=1.7, columnspacing=0.8, handletextpad=0.35, labelspacing=0.25, borderaxespad=0)
    out = sys.argv[1] if len(sys.argv) > 1 else "figures/aegean_figure_v14.png"
    fig.savefig(out, dpi=600, facecolor="white")
    print("saved", out, f"{W} x {H:.3f} in")


if __name__ == "__main__":
    main()
