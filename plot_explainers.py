"""
Explainer figures for the report (frozen split, seed 0):

    figures/data_and_split_overview.png   labelled cells (left) and the 2x2 degree tile split (right)
    figures/buffer_16km_vs_32km.png       the same zoomed area with a 16 km and a 32 km buffer

Run from the repo root:
    uv run python plot_explainers.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch, Rectangle

from src.split import (BUFFER_KM, ROLE_BUFFER, ROLE_OF, ROLE_TEST, ROLE_TRAIN, ROLE_VAL, TILE_DEG,
                       load_labels, load_roles, read_tiles)

FIGS = Path("figures")
SEED = 0
EXAMPLE = (-20.582, 23.608)  # lon, lat of a labelled cell used as an example in the text
ZOOM = ((-26.5, -18.5), (11.5, 19.5))
ROLE_COLORS = ["#2f6fd0", "#f0a202", "#d62828", "#111111"]  # train, val, test, dropped
TILE_BG = {ROLE_TRAIN: "#4c9be8", ROLE_VAL: "#f2b134", ROLE_TEST: "#e4572e"}

depth, labelled, t = load_labels()
tiles = read_tiles()
n_lab = labelled.sum()


def pooled(grid, step):
    """Downsample with max-pooling so thin ship tracks stay visible."""
    h, w = (grid.shape[0] // step) * step, (grid.shape[1] // step) * step
    blk = grid[:h, :w].reshape(h // step, step, w // step, step)
    out = np.nanmax(np.where(np.isnan(blk), -np.inf, blk), axis=(1, 3))
    return np.where(np.isinf(out), np.nan, out), [t.c, t.c + w * t.a, t.f + h * t.e, t.f]


def tile_background(ax, alpha=0.18):
    for tile in tiles:
        r = ROLE_OF[tile[f"seed{SEED}"]]
        ax.add_patch(Rectangle((int(tile["lon_min"]), int(tile["lat_min"])), TILE_DEG, TILE_DEG,
                               facecolor=TILE_BG[r], alpha=alpha, edgecolor="none"))
    for x in np.arange(-30, -8, TILE_DEG):
        ax.axvline(x, color="0.55", lw=0.6)
    for y in np.arange(8, 36, TILE_DEG):
        ax.axhline(y, color="0.55", lw=0.6)


def axes_style(ax, xlim, ylim):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xlabel("Longitude (°)")
    ax.set_ylabel("Latitude (°)")


full = ((t.c, t.c + depth.shape[1] * t.a), (t.f + depth.shape[0] * t.e, t.f))
roles = load_roles(SEED).astype("float32")
roles[roles < 0] = np.nan
role_cmap = ListedColormap(ROLE_COLORS)

# ------------------------------------------------------------------ overview
fig, axes = plt.subplots(1, 2, figsize=(15.5, 8.6), constrained_layout=True)

ax = axes[0]
ax.set_facecolor("#ececec")
dimg, ext = pooled(np.where(labelled, -depth, np.nan), 4)  # positive depth for max-pooling
im = ax.imshow(-dimg, extent=ext, cmap="Blues_r", interpolation="nearest")
fig.colorbar(im, ax=ax, shrink=0.75, label="Multibeam depth (m)")
ax.plot(*EXAMPLE, marker="*", color="red", ms=16, mec="k")
ax.annotate("example cell", EXAMPLE, (EXAMPLE[0] + 1.3, EXAMPLE[1] + 1.3),
            arrowprops=dict(arrowstyle="->"), fontsize=10)
axes_style(ax, *full)
ax.set_title(f"(a) Labelled cells: {n_lab:,} cells ({n_lab / labelled.size:.1%}) along ship tracks\n"
             "grey = no label; satellite gravity covers every cell", loc="left", fontsize=11)

ax = axes[1]
ax.set_facecolor("#f4f4f4")
tile_background(ax)
rimg, ext = pooled(roles, 3)
ax.imshow(rimg, extent=ext, cmap=role_cmap, vmin=-0.5, vmax=3.5, interpolation="nearest")
axes_style(ax, *full)
counts = [(roles == r).sum() for r in (ROLE_TRAIN, ROLE_VAL, ROLE_TEST, ROLE_BUFFER)]
labels = ["train", "validation", "test", f"dropped ({BUFFER_KM:.0f} km buffer)"]
ax.legend(handles=[Patch(color=c, label=f"{lab}: {k / n_lab:.1%} of labelled cells")
                   for c, lab, k in zip(ROLE_COLORS, labels, counts)], loc="upper left", fontsize=9)
ax.set_title(f"(b) Geographic split: every {TILE_DEG}°×{TILE_DEG}° tile goes to one set as a whole\n"
             f"{len(tiles)} labelled tiles, frozen split, seed {SEED}", loc="left", fontsize=11)
fig.savefig(FIGS / "data_and_split_overview.png", dpi=150)
print("saved", FIGS / "data_and_split_overview.png")

# ------------------------------------------------------------- buffer compare
fig, axes = plt.subplots(1, 2, figsize=(15, 7.6), constrained_layout=True)
for ax, km in zip(axes, (16.0, 32.0)):
    r = load_roles(SEED, buffer_km=km).astype("float32")
    r[r < 0] = np.nan
    dropped = (r == ROLE_BUFFER).sum()
    train_before = dropped + (r == ROLE_TRAIN).sum()
    ax.set_facecolor("#f4f4f4")
    tile_background(ax)
    ax.imshow(r, extent=[*full[0], *full[1]], cmap=role_cmap, vmin=-0.5, vmax=3.5, interpolation="nearest")
    axes_style(ax, *ZOOM)
    tag = " (used)" if km == BUFFER_KM else ""
    ax.set_title(f"{km:.0f} km buffer{tag}: {dropped:,} train cells dropped "
                 f"({dropped / train_before:.0%} of train)", loc="left", fontsize=11)
fig.legend(handles=[Patch(color=c, label=lab) for c, lab in
                    zip(ROLE_COLORS, ["train", "validation", "test", "dropped (buffer)"])],
           loc="lower center", ncol=4, fontsize=10, bbox_to_anchor=(0.5, -0.05))
fig.suptitle("Train cells closer than the buffer distance to a validation or test tile are dropped "
             f"(zoom, seed {SEED})", fontsize=12)
fig.savefig(FIGS / "buffer_16km_vs_32km.png", dpi=150, bbox_inches="tight")
print("saved", FIGS / "buffer_16km_vs_32km.png")
