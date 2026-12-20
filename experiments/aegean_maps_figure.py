"""Single-column figure of the Aegean data: (a) labelled multibeam depth, (b) the 1x1 degree tile split of Aegean
seed 0, drawn like figures/split_seed0_column.png. Both maps have the same size and position. Run from repo root."""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch, Rectangle

from experiments.aegean_prepare import AEG
from experiments.aegean_transfer import aegean_roles
from src.split import BUFFER_KM, ROLE_BUFFER, ROLE_TEST, ROLE_TRAIN, ROLE_VAL

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
                     "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7})
OUT = sys.argv[1] if len(sys.argv) > 1 else "figures/aegean_maps_column.png"
ROLE_COLORS = ["#2f6fd0", "#f0a202", "#d62828", "#111111"]   # train, val, test, removed (as in Figure 2)
TILE_BG = {ROLE_TRAIN: "#4c9be8", ROLE_VAL: "#f2b134", ROLE_TEST: "#e4572e"}


def read(name):
    with rasterio.open(AEG / name) as s:
        b = s.bounds
        return s.read(1).astype("float64"), [b.left, b.right, b.bottom, b.top]


depth, ext = read("depth_480m.tif")
frac, _ = read("validfrac_480m.tif")
land = read("land_mask_480m.tif")[0] > 0.5
labelled = (frac >= 0.5) & np.isfinite(depth)
roles = aegean_roles(depth, labelled, 0).astype("float32")
roles[roles < 0] = np.nan
shown = np.where(labelled & ~land, depth, np.nan) / 1000

# geometry in inches: two equal maps, equal outer margins
W = 3.25
ratio = (ext[3] - ext[2]) / (ext[1] - ext[0])
L, GAP, R = 0.29, 0.06, 0.29            # equal outer margins, so the maps sit in the middle
mw = (W - L - GAP - R) / 2
mh = mw * ratio
BOT, TOP = 0.66, 0.17
H = BOT + mh + TOP
fig = plt.figure(figsize=(W, H))
box = lambda x, y, w, h: [x / W, y / H, w / W, h / H]
ax = fig.add_axes(box(L, BOT, mw, mh))
bx = fig.add_axes(box(L + mw + GAP, BOT, mw, mh))

ax.imshow(np.where(land, 1.0, np.nan), extent=ext, cmap="Greys", vmin=0, vmax=3)
im = ax.imshow(shown, extent=ext, cmap="YlGnBu_r", vmin=-4, vmax=0, interpolation="nearest")
ax.set_title("(a) Multibeam depth", loc="left", pad=3)
cax = fig.add_axes(box(L + 0.06 * mw, 0.30, 0.88 * mw, 0.07))
cb = fig.colorbar(im, cax=cax, orientation="horizontal")
cb.set_ticks([0, -1, -2, -3, -4])
cb.ax.tick_params(labelsize=7, length=2, pad=1)
cb.set_label("Depth (km)", labelpad=1)

# tile shading by the role of its labelled cells (buffer cells belong to training tiles)
lon = ext[0] + (np.arange(depth.shape[1]) + 0.5) * (ext[1] - ext[0]) / depth.shape[1]
lat = ext[3] - (np.arange(depth.shape[0]) + 0.5) * (ext[3] - ext[2]) / depth.shape[0]
TX, TY = np.meshgrid(np.floor(lon).astype(int), np.floor(lat).astype(int))
for tx in np.unique(TX):
    for ty in np.unique(TY):
        r = roles[(TX == tx) & (TY == ty) & np.isfinite(roles)]
        if r.size == 0:
            continue
        r = ROLE_TRAIN if np.all((r == ROLE_TRAIN) | (r == ROLE_BUFFER)) else int(np.max(r[r != ROLE_BUFFER]))
        bx.add_patch(Rectangle((tx, ty), 1, 1, facecolor=TILE_BG[r], alpha=0.18, edgecolor="none"))
bx.imshow(np.where(land, 1.0, np.nan), extent=ext, cmap="Greys", vmin=0, vmax=3)
step = 2
h2, w2 = (roles.shape[0] // step) * step, (roles.shape[1] // step) * step
blk = roles[:h2, :w2].reshape(h2 // step, step, w2 // step, step)
pooled = np.nanmax(np.where(np.isnan(blk), -np.inf, blk), axis=(1, 3))
pooled = np.where(np.isinf(pooled), np.nan, pooled)
ext2 = [ext[0], ext[0] + w2 * (ext[1] - ext[0]) / roles.shape[1], ext[3] - h2 * (ext[3] - ext[2]) / roles.shape[0], ext[3]]
bx.imshow(pooled, extent=ext2, cmap=ListedColormap(ROLE_COLORS), vmin=-0.5, vmax=3.5, interpolation="nearest")
for x in range(24, 30):
    bx.axvline(x, color="0.6", lw=0.4)
for y in range(35, 41):
    bx.axhline(y, color="0.6", lw=0.4)
bx.set_title("(b) Tile split, seed 0", loc="left", pad=3)
n = np.isfinite(roles).sum()
counts = [(roles == r).sum() for r in (ROLE_TRAIN, ROLE_VAL, ROLE_TEST, ROLE_BUFFER)]
names = ["training", "validation", "test", f"{BUFFER_KM:.0f} km buffer"]
fig.legend(handles=[Patch(color=c, label=f"{nm} ({k / n:.0%})") for c, nm, k in zip(ROLE_COLORS, names, counts)],
           loc="upper center", bbox_to_anchor=((L + 1.5 * mw + GAP) / W, (BOT - 0.15) / H), ncol=1, frameon=False,
           handlelength=0.9, handleheight=0.6, labelspacing=0.2, columnspacing=0.6, handletextpad=0.3, borderaxespad=0.0)

for a in (ax, bx):
    a.set_xlim(ext[0], ext[1])
    a.set_ylim(ext[2], ext[3])
    a.set_xticks([24, 26, 28], ["24°E", "26°E", "28°E"])
    a.set_yticks([35, 37, 39, 41])
    a.tick_params(length=2, pad=1.5)
ax.set_yticklabels(["35°N", "37°N", "39°N", "41°N"])
bx.yaxis.tick_right()                       # latitude labels on both outer sides keep the two maps balanced
bx.set_yticklabels(["35°N", "37°N", "39°N", "41°N"])
fig.savefig(OUT, dpi=300, facecolor="white")
print("saved", OUT, [f"{k / n:.1%}" for k in counts])
