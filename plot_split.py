"""
Map of the frozen tile split (splits/tiles.csv) with the buffer, for slides / report.

Run from the repo root:
    uv run python plot_split.py            # seed 0 -> figures/split_seed0.png
    uv run python plot_split.py 3          # another seed
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch, Rectangle

from src.split import (BUFFER_KM, ROLE_BUFFER, ROLE_OF, ROLE_TEST, ROLE_TRAIN, ROLE_VAL, TILE_DEG,
                       load_labels, load_roles, read_tiles)

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
STEP = 3  # draw every 3rd cell, max-pooled so thin ship tracks stay visible

depth, labelled, t = load_labels()
role = load_roles(seed).astype("float32")
role[role < 0] = np.nan
h, w = (role.shape[0] // STEP) * STEP, (role.shape[1] // STEP) * STEP
blk = role[:h, :w].reshape(h // STEP, STEP, w // STEP, STEP)
img = np.nanmax(np.where(np.isnan(blk), -1, blk), axis=(1, 3))
img = np.where(img < 0, np.nan, img)
ext = [t.c, t.c + w * t.a, t.f + h * t.e, t.f]

colors = ["#2f6fd0", "#f0a202", "#d62828", "#111111"]
tile_bg = {ROLE_TRAIN: "#4c9be8", ROLE_VAL: "#f2b134", ROLE_TEST: "#e4572e"}

fig, ax = plt.subplots(figsize=(8.5, 9.5), constrained_layout=True)
ax.set_facecolor("#f4f4f4")
for tile in read_tiles():
    r = ROLE_OF[tile[f"seed{seed}"]]
    ax.add_patch(Rectangle((int(tile["lon_min"]), int(tile["lat_min"])), TILE_DEG, TILE_DEG,
                           facecolor=tile_bg[r], alpha=0.18, edgecolor="none"))
for x in np.arange(-30, -8, TILE_DEG):
    ax.axvline(x, color="0.55", lw=0.6)
for y in np.arange(8, 36, TILE_DEG):
    ax.axhline(y, color="0.55", lw=0.6)
ax.imshow(img, extent=ext, cmap=ListedColormap(colors), vmin=-0.5, vmax=3.5, interpolation="nearest")
ax.set_xlim(ext[0], ext[1])
ax.set_ylim(ext[2], ext[3])
ax.set_xlabel("Longitude (°)")
ax.set_ylabel("Latitude (°)")

n = labelled.sum()
counts = [(role == r).sum() for r in (ROLE_TRAIN, ROLE_VAL, ROLE_TEST, ROLE_BUFFER)]
labels = ["train", "validation", "test", f"dropped ({BUFFER_KM:.0f} km buffer)"]
ax.legend(handles=[Patch(color=c, label=f"{lab}: {k:,} cells ({k / n:.1%})")
                   for c, lab, k in zip(colors, labels, counts)], loc="upper left", fontsize=9)
ax.set_title(f"Geographic split, {TILE_DEG}°×{TILE_DEG}° tiles, seed {seed}", loc="left")
out = Path("figures") / f"split_seed{seed}.png"
fig.savefig(out, dpi=150)
print("saved", out)
