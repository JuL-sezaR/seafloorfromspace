import os, sys
sys.path.insert(0, os.getcwd())
"""Single-column figure from the seed-0 test predictions.
(a) measured depth, (b) ridge + MLP prediction, (c) error on the labelled test cells of tile 20-18 W, 14-16 N
(ridge + MLP RMSE close to the seed-0 mean); (d) a gap-free depth profile along one row of test tile 28-26 W, 14-16 N
that crosses small seamounts.
Run from the repo root:  python <this file> figures/tile_example_column.png"""
import sys

sys.path.insert(0, ".")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.split import load_labels

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
                     "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7})
for _k in ["font.size","axes.titlesize","axes.labelsize","xtick.labelsize","ytick.labelsize","legend.fontsize"]:
    if isinstance(plt.rcParams[_k], (int, float)): plt.rcParams[_k] = plt.rcParams[_k] * 1.1

OUT = sys.argv[1] if len(sys.argv) > 1 else "figures/tile_example_column.png"
MAP_TILE = (-20, 14)            # lon0, lat0 of the map tile
PROF_TILE, PROW = (-28, 14), 4298

depth, _, t = load_labels()
h, w = depth.shape
a = np.load("results/main_preds.npz")
b = np.load("results/context_vs_pointwise_preds.npz")
flat = a["s0_flat"]
assert np.array_equal(flat, b["s0_flat"])
R, C = np.divmod(flat, w)
LON = t.c + t.a * (C + 0.5)
LAT = t.f + t.e * (R + 0.5)
PRED = {"Smith & Sandwell*": a["s0_linear"], "Ridge": a["s0_ridge"], "LightGBM": a["s0_lgbm"],
        "Ridge + MLP": b["s0_pointwise"]}


def in_tile(lon0, lat0):
    return (LON >= lon0) & (LON < lon0 + 2) & (LAT >= lat0) & (LAT < lat0 + 2)


# ---- map tile
lon0, lat0 = MAP_TILE
s = in_tile(lon0, lat0)
r, c = R[s], C[s]
truth = depth[r, c].astype("float64")
mlp = PRED["Ridge + MLP"][s]
rmse = np.sqrt(np.mean((mlp - truth) ** 2))
g_r0 = int(round((t.f - (lat0 + 2)) / -t.e))
g_c0 = int(round((lon0 - t.c) / t.a))
n = int(round(2 / t.a))


def grid(v):
    g = np.full((n, n), np.nan)
    g[r - g_r0, c - g_c0] = v
    return g


ext = [lon0, lon0 + 2, lat0, lat0 + 2]

# ---- profile tile: longest gap-free run of labelled test cells in row PROW
sp = in_tile(*PROF_TILE) & (R == PROW)
idx = np.flatnonzero(sp)
idx = idx[np.argsort(C[idx])]
runs = np.split(idx, np.flatnonzero(np.diff(C[idx]) > 1) + 1)
run = max(runs, key=len)
plon = LON[run]
plat = LAT[run[0]]
ptruth = depth[R[run], C[run]].astype("float64")

# ---- layout in inches
W, H = 3.25, 2.77
fig = plt.figure(figsize=(W, H))


def ax_in(x, y, wd, ht):
    return fig.add_axes([x / W, y / H, wd / W, ht / H])


mw, gap, left = 0.86, 0.09, 0.36
my = H - 0.17 - mw
axs = [ax_in(left + i * (mw + gap), my, mw, mw) for i in range(3)]
lo, hi = np.floor(truth.min() / 250) * 0.25, np.ceil(truth.max() / 250) * 0.25
panels = [("(a) Measured", grid(truth) / 1000, "viridis", lo, hi),
          ("(b) Ridge + MLP", grid(mlp) / 1000, "viridis", lo, hi),
          ("(c) Error", grid(mlp - truth) / 1000, "RdBu_r", -0.6, 0.6)]
ims = []
for ax, (title, g, cmap, vlo, vhi) in zip(axs, panels):
    ax.set_facecolor("0.93")
    ims.append(ax.imshow(g, extent=ext, cmap=cmap, vmin=vlo, vmax=vhi, interpolation="nearest"))
    ax.set_title(title, loc="left", pad=2)
    ax.set_xticks([lon0 + 0.5, lon0 + 1.5])
    ax.set_xticklabels([f"{abs(v):.1f}°W" for v in (lon0 + 0.5, lon0 + 1.5)])
    ax.set_yticks([lat0, lat0 + 1, lat0 + 2])
    ax.set_yticklabels([f"{v}°N" for v in (lat0, lat0 + 1, lat0 + 2)])
    ax.tick_params(length=2, pad=1)
for ax in axs[1:]:
    ax.set_yticklabels([])

cy = my - 0.30
cb1 = fig.colorbar(ims[0], cax=ax_in(left, cy, 2 * mw + gap, 0.06), orientation="horizontal")
cb1.set_label("Depth (km)", labelpad=1, fontsize=8.40)
cb1.set_ticks(np.arange(lo, hi - 0.01, 0.5))
cb2 = fig.colorbar(ims[2], cax=ax_in(left + 2 * (mw + gap), cy, mw, 0.06), orientation="horizontal")
cb2.set_label("Error (km)", labelpad=1, fontsize=8.40)
cb2.set_ticks([-0.4, 0, 0.4])
for cb in (cb1, cb2):
    cb.ax.tick_params(labelsize=6.5, length=2, pad=1)

# ---- profile
py, ph = 0.19, 0.67
px = ax_in(left, py, 3 * mw + 2 * gap, ph)
px.plot(plon, ptruth / 1000, color="k", lw=1.2, label="Measured")
styles = {"Smith & Sandwell*": ("0.55", (0, (1.5, 1))), "Ridge": ("#2f6fd0", "-"), "LightGBM": ("#d62828", "-"),
          "Ridge + MLP": ("#1a9e77", "-")}
for name, (col, ls) in styles.items():
    px.plot(plon, PRED[name][run] / 1000, color=col, lw=0.9, ls=ls, label=name.replace("Smith & Sandwell*", "S&S*"))
px.set_xlim(plon.min(), plon.max())
xt = px.get_xticks()
px.set_xticks([-27.5, -27.0, -26.5])
px.set_xticklabels([f"{abs(v):.1f}°W" for v in px.get_xticks()])
px.set_ylabel("Depth (km)", labelpad=1)
px.set_title(f"(d) Profile along {plat:.2f}°N", loc="left", pad=2)
px.tick_params(length=2, pad=1)
px.grid(color="0.9", lw=0.4)
for k in ("top", "right"):
    px.spines[k].set_visible(False)
fig.legend(*px.get_legend_handles_labels(), ncol=5, frameon=False, loc="center",
           bbox_to_anchor=(0.5, (py + ph + 0.215) / H), handlelength=1.5, columnspacing=0.8, handletextpad=0.3,
           fontsize=7.1)
fig.savefig(OUT, dpi=300, facecolor="white")
pr = {k: np.sqrt(np.mean((v[run] - ptruth) ** 2)) for k, v in PRED.items()}
print("saved", OUT, f"map tile cells {s.sum()}, ridge+MLP RMSE {rmse:.0f} m; profile {run.size} cells at "
      f"{plat:.3f}N, relief {np.ptp(ptruth):.0f} m, RMSE", {k: round(v) for k, v in pr.items()})

for k, v in PRED.items():
    d = v[run] - ptruth
    print(k, "bias along the track %.0f m, share of cells too shallow %.3f, min %.0f max %.0f" % (d.mean(), (d > 0).mean(), d.min(), d.max()))
