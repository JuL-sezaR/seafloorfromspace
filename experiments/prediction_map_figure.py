"""Single-column report figure: (a) ridge prediction over the whole study area (trained on a sample of all labelled
cells) and (b) its difference to GEBCO_2026. Same model and features as experiments/prediction_map.py.
Run from the repo root:  python experiments/prediction_map_figure.py [out.png]"""
import os
import sys

sys.path.insert(0, os.getcwd())

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.dataset import FEATURES, SMOOTH_KM, _at_cells, _gradients, _load_crop, _smooth, load_cells
from src.features import bandpass
from src.linear_baseline import read
from src.split import load_labels
from src.tabular_models import TRAIN_SAMPLE, make_ridge, sample

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
                     "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7})
OUT = sys.argv[1] if len(sys.argv) > 1 else "figures/prediction_map_column.png"
STEP = 4

depth, labelled, t = load_labels()
land = read("land_mask_480m.tif") > 0.5
gebco = read("gebco_480m.tif")
R, C = np.meshgrid(np.arange(0, depth.shape[0], STEP), np.arange(0, depth.shape[1], STEP), indexing="ij")
ocean = ~land[R, C]
r, c = R[ocean], C[ocean]
lon, lat = t.c + t.a * (c + 0.5), t.f + t.e * (r + 0.5)

f = {}
grav, vgg = _load_crop("grav"), _load_crop("vgg")
f["grav"] = _at_cells(grav, lon, lat)
f["grav_bp"] = _at_cells(bandpass(grav), lon, lat)
for k in SMOOTH_KM:
    f[f"grav_s{k}"] = _at_cells(_smooth(grav, k), lon, lat)
gx, gy = _gradients(grav)
f["grav_dx"], f["grav_dy"] = _at_cells(gx, lon, lat), _at_cells(gy, lon, lat)
f["vgg"] = _at_cells(vgg, lon, lat)
f["vgg_s20"] = _at_cells(_smooth(vgg, 20), lon, lat)
for name, tif in (("sed", "sed_480m.tif"), ("age", "age_480m.tif"), ("dist_coast", "dist_coast_km_480m.tif")):
    f[name] = read(tif)[r, c].astype("float32")
Xmap = np.column_stack([f[k] for k in FEATURES]).astype("float32")

cells = load_cells()
X = np.column_stack([cells[k] for k in FEATURES]).astype("float32")
y = cells["depth"].astype("float64")
tr = sample(np.arange(y.size), TRAIN_SAMPLE, np.random.default_rng(0))
model = make_ridge(0.01).fit(X[tr], y[tr])
ok = np.isfinite(Xmap[:, [FEATURES.index(k) for k in FEATURES if k not in ("sed", "age")]]).all(1)
pred = np.full(r.size, np.nan)
pred[ok] = model.predict(Xmap[ok])

gp, gg = np.full(R.shape, np.nan), np.full(R.shape, np.nan)
gp[ocean], gg[ocean] = pred, gebco[r, c]
lab = labelled[R, C].astype(float)
landg = np.where(land[R, C], 1.0, np.nan)
ext = [t.c, t.c + t.a * depth.shape[1], t.f + t.e * depth.shape[0], t.f]

# fixed, left-right symmetric layout (inches); latitude labels on both outer sides, as in the Aegean figure
W = 3.25
SIDE, GAP = 0.29, 0.06
pw = (W - 2 * SIDE - GAP) / 2
ph = pw * 25 / 21                         # 21 deg lon x 25 deg lat at equal aspect
TOP, XLAB, CB_H, CB_LAB = 0.17, 0.20, 0.07, 0.30
H = TOP + ph + XLAB + CB_H + CB_LAB
fig = plt.figure(figsize=(W, H))
y0 = (XLAB + CB_H + CB_LAB) / H
axs = [fig.add_axes([SIDE / W, y0, pw / W, ph / H]),
       fig.add_axes([(SIDE + pw + GAP) / W, y0, pw / W, ph / H])]
diff = gp - gg
panels = ((axs[0], gp, "(a) Ridge prediction", "Blues_r", -6000, 0, "Depth (m)"),
          (axs[1], diff, "(b) Ridge minus GEBCO", "RdBu_r", -1000, 1000, "Difference (m)"))
for ax, g, title, cmap, vlo, vhi, unit in panels:
    ax.imshow(landg, extent=ext, cmap="Greys", vmin=0, vmax=4.5, interpolation="nearest")
    im = ax.imshow(g, extent=ext, cmap=cmap, vmin=vlo, vmax=vhi, interpolation="nearest")
    ax.set_title(title, loc="left", pad=2)
    ax.set_xticks([-25, -15], ["25°W", "15°W"])
    ax.set_yticks([10, 15, 20, 25, 30], ["10°N", "15°N", "20°N", "25°N", "30°N"])
    ax.tick_params(length=2, pad=1.5)
    pos = ax.get_position()
    cax = fig.add_axes([pos.x0 + 0.06 * pos.width, CB_LAB / H, 0.88 * pos.width, CB_H / H])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label(unit, labelpad=1)
    cb.ax.tick_params(labelsize=7, length=2, pad=1)
    cb.ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))
axs[1].yaxis.tick_right()
axs[1].set_yticks([10, 15, 20, 25, 30], ["10°N", "15°N", "20°N", "25°N", "30°N"])
axs[0].contour(np.flipud(lab), levels=[0.5], colors="#d0d0d0", linewidths=0.12, alpha=0.6, extent=ext, origin="lower")
fig.savefig(OUT, dpi=300, facecolor="white")
ok2 = np.isfinite(diff)
print("saved", OUT, "rms difference to GEBCO, all ocean cells:", round(float(np.sqrt(np.nanmean(diff[ok2] ** 2))), 1))
