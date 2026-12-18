"""Full-width first-page figure: multibeam depth, gravity, sediment and the tile split of seed 0.

Replaces the separate data overview and split figures of the report. Run from the repo root:
    python experiments/teaser_figure.py [out.png]
"""
import os
import sys

sys.path.insert(0, os.getcwd())

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch, Rectangle

from src.split import BUFFER_KM, ROLE_BUFFER, ROLE_OF, ROLE_TEST, ROLE_TRAIN, ROLE_VAL, TILE_DEG, load_roles, read_tiles

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
                     "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7})
TEXTWIDTH_IN = 6.75
OUT = sys.argv[1] if len(sys.argv) > 1 else "figures/teaser_overview.png"
STEP = 4
SEED = 0
ROLE_COLORS = ["#2f6fd0", "#f0a202", "#d62828", "#111111"]  # train, val, test, removed
TILE_BG = {ROLE_TRAIN: "#4c9be8", ROLE_VAL: "#f2b134", ROLE_TEST: "#e4572e"}


def read(name):
    with rasterio.open("data/" + name) as src:
        return src.read(1).astype("float32"), src.bounds


def pooled(grid, step, nan_max=True):
    """Max-pool so thin ship tracks stay visible after downsampling."""
    h, w = (grid.shape[0] // step) * step, (grid.shape[1] // step) * step
    blk = grid[:h, :w].reshape(h // step, step, w // step, step)
    out = np.nanmax(np.where(np.isnan(blk), -np.inf, blk), axis=(1, 3)) if nan_max else blk[:, 0, :, 0]
    return np.where(np.isinf(out), np.nan, out)


land_full, b = read("land_mask_480m.tif")
ext = [b.left, b.right, b.bottom, b.top]
land = land_full[::STEP, ::STEP] > 0.5
depth, _ = read("depth_480m.tif")
vf, _ = read("validfrac_480m.tif")
depth[~(np.nan_to_num(vf) >= 0.5)] = np.nan
depth_s = -pooled(-depth, STEP)            # keep the deepest value so tracks stay visible
grav = read("grav_480m.tif")[0][::STEP, ::STEP]
sed = read("sed_480m.tif")[0][::STEP, ::STEP]
roles = load_roles(SEED).astype("float32")
n_lab = np.isfinite(depth).sum()
roles[roles < 0] = np.nan
roles_s = pooled(roles, STEP)
tiles = read_tiles()
nr, nc = depth_s.shape                      # pooled grids drop the last partial block; crop the rest to match
land, grav, sed = land[:nr, :nc], grav[:nr, :nc], sed[:nr, :nc]
ext = [b.left, b.left + nc * STEP * (b.right - b.left) / land_full.shape[1],
       b.top - nr * STEP * (b.top - b.bottom) / land_full.shape[0], b.top]

# four equal map panels with a horizontal colour bar or legend underneath; all sizes in inches
L_IN, R_IN, GAP_IN, TOP_IN, BOT_IN = 0.36, 0.04, 0.13, 0.17, 0.66
pw_in = (TEXTWIDTH_IN - L_IN - R_IN - 3 * GAP_IN) / 4
map_h_in = pw_in * 25 / 21
H = BOT_IN + map_h_in + TOP_IN
fig = plt.figure(figsize=(TEXTWIDTH_IN, H))
axes = [fig.add_axes([(L_IN + i * (pw_in + GAP_IN)) / TEXTWIDTH_IN, BOT_IN / H, pw_in / TEXTWIDTH_IN, map_h_in / H])
        for i in range(4)]

panels = [
    ("(a) Multibeam depth", depth_s, "Blues_r", np.nanpercentile(depth_s, 1), np.nanpercentile(depth_s, 99), "Depth (m)"),
    ("(b) Free-air gravity anomaly", grav, "RdBu_r", -75, 75, "Gravity (mGal)"),
    ("(c) Sediment thickness", sed, "YlOrBr", 0, np.nanpercentile(np.where(land, np.nan, sed), 99), "Thickness (m)"),
]
for ax, (title, a, cmap, vmin, vmax, unit) in zip(axes, panels):
    a = np.where(land, np.nan, a)
    ax.set_facecolor("#e3e3e3" if title.startswith("(a)") else "white")
    ax.imshow(np.where(land, 1.0, np.nan), extent=ext, cmap="Greys", vmin=0, vmax=3, interpolation="nearest")
    im = ax.imshow(a, extent=ext, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_title(title, loc="left", pad=3)
    pos = ax.get_position()
    cax = fig.add_axes([pos.x0 + 0.08 * pos.width, 0.30 / H, 0.84 * pos.width, 0.07 / H])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label(unit, labelpad=1)
    cb.ax.tick_params(labelsize=6.5, pad=1)
    cb.ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))

ax = axes[3]
ax.set_facecolor("white")
for tile in tiles:
    r = ROLE_OF[tile[f"seed{SEED}"]]
    ax.add_patch(Rectangle((int(tile["lon_min"]), int(tile["lat_min"])), TILE_DEG, TILE_DEG,
                           facecolor=TILE_BG[r], alpha=0.18, edgecolor="none"))
ax.imshow(np.where(land, 1.0, np.nan), extent=ext, cmap="Greys", vmin=0, vmax=3, interpolation="nearest")
ax.imshow(roles_s, extent=ext, cmap=ListedColormap(ROLE_COLORS), vmin=-0.5, vmax=3.5, interpolation="nearest")
for x in np.arange(-30, -8, TILE_DEG):
    ax.axvline(x, color="0.6", lw=0.3)
for y in np.arange(8, 36, TILE_DEG):
    ax.axhline(y, color="0.6", lw=0.3)
ax.set_title(f"(d) Tile split (seed {SEED})", loc="left", pad=3)
counts = [(roles == r).sum() for r in (ROLE_TRAIN, ROLE_VAL, ROLE_TEST, ROLE_BUFFER)]
names = ["training", "validation", "test", f"removed by {BUFFER_KM:.0f} km buffer"]
pos = ax.get_position()
fig.legend(handles=[Patch(color=c, label=f"{n} ({k / n_lab:.0%})") for c, n, k in zip(ROLE_COLORS, names, counts)],
           loc="upper center", bbox_to_anchor=(pos.x0 + pos.width / 2, (BOT_IN - 0.15) / H), ncol=1, frameon=False,
           fontsize=6.5, handlelength=0.9, handleheight=0.6, handletextpad=0.4, labelspacing=0.15, borderaxespad=0.0)

for i, ax in enumerate(axes):
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.set_xticks([-25, -15])
    ax.set_yticks([10, 15, 20, 25, 30])
    ax.tick_params(length=2, pad=1.5)
    ax.set_xticklabels(["25°W", "15°W"])
    if i == 0:
        ax.set_yticklabels(["10°N", "15°N", "20°N", "25°N", "30°N"])
    else:
        ax.set_yticklabels([])
fig.savefig(OUT, dpi=300, facecolor="white")
print("saved", OUT, "map height in", round(map_h_in, 2), [f"{k / n_lab:.1%}" for k in counts])
