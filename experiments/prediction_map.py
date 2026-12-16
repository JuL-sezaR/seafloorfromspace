"""
E36. A predicted bathymetry map of the whole study area (for the presentation; descriptive). Ridge with all 12
features, trained on 600,000 cells sampled from ALL labelled cells (no held-out tiles: this is a product map, not
an evaluation), applied to every 4th row and column of the ocean cells (~1.9 km spacing), next to GEBCO_2026.
Agreement with GEBCO is shown but is not accuracy: GEBCO itself is gravity-predicted away from soundings.

    python -m experiments.prediction_map     # -> results/prediction_map.json, figures/prediction_map.png
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.dataset import FEATURES, SMOOTH_KM, _at_cells, _gradients, _load_crop, _smooth, load_cells
from src.evaluate import RESULTS
from src.features import bandpass
from src.linear_baseline import read
from src.split import load_labels
from src.tabular_models import TRAIN_SAMPLE, make_ridge, sample

STEP = 4


def main():
    depth, labelled, t = load_labels()
    land = read("land_mask_480m.tif") > 0.5
    gebco = read("gebco_480m.tif")
    rows = np.arange(0, depth.shape[0], STEP)
    cols = np.arange(0, depth.shape[1], STEP)
    R, C = np.meshgrid(rows, cols, indexing="ij")
    ocean = ~land[R, C]
    r, c = R[ocean], C[ocean]
    lon = t.c + t.a * (c + 0.5)
    lat = t.f + t.e * (r + 0.5)
    print(f"map points: {r.size:,} ocean cells at {STEP}-cell spacing")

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
    ok = np.isfinite(Xmap[:, :9]).all(1) & np.isfinite(Xmap[:, 11])   # gravity, VGG and distance needed
    pred = np.full(r.size, np.nan)
    pred[ok] = model.predict(Xmap[ok])

    grid = {k: np.full(R.shape, np.nan) for k in ("pred", "gebco", "lab")}
    grid["pred"][ocean] = pred
    grid["gebco"][ocean] = gebco[r, c]
    grid["lab"] = labelled[R, C]
    ext = [t.c, t.c + t.a * depth.shape[1], t.f + t.e * depth.shape[0], t.f]
    np.savez_compressed(RESULTS / "prediction_map_grid.npz", pred=grid["pred"], extent=ext)  # not committed
    lab_pts, unl_pts = labelled[r, c] & ok, ~labelled[r, c] & ok
    diff = pred - gebco[r, c]
    stats = {"rmse_vs_multibeam_on_labelled_points (in-sample)":
             float(np.sqrt(np.nanmean((pred[lab_pts] - depth[r, c][lab_pts]) ** 2))),
             "rms_difference_vs_gebco_labelled": float(np.sqrt(np.nanmean(diff[lab_pts] ** 2))),
             "rms_difference_vs_gebco_unlabelled": float(np.sqrt(np.nanmean(diff[unl_pts] ** 2))),
             "mean_difference_vs_gebco_unlabelled": float(np.nanmean(diff[unl_pts])),
             "points": int(ok.sum()), "labelled_points": int(lab_pts.sum())}
    for k, v in stats.items():
        print(f"  {k}: {v:.1f}" if isinstance(v, float) else f"  {k}: {v:,}")

    fig, axs = plt.subplots(1, 3, figsize=(15, 6.2), constrained_layout=True, sharey=True)
    vmin, vmax = -6000, 0
    im = axs[0].imshow(grid["gebco"], extent=ext, cmap="viridis", vmin=vmin, vmax=vmax)
    axs[0].set_title("GEBCO_2026 (reference)", loc="left", fontsize=10)
    axs[1].imshow(grid["pred"], extent=ext, cmap="viridis", vmin=vmin, vmax=vmax)
    axs[1].contour(np.flipud(grid["lab"].astype(float)), levels=[0.5], colors="white", linewidths=0.3,
                   extent=ext, origin="lower")
    axs[1].set_title("Ridge prediction (white: multibeam coverage)", loc="left", fontsize=10)
    fig.colorbar(im, ax=axs[:2], shrink=0.7, label="Depth (m)")
    im2 = axs[2].imshow(grid["pred"] - grid["gebco"], extent=ext, cmap="RdBu", vmin=-1000, vmax=1000)
    axs[2].set_title("Ridge − GEBCO (red: ridge deeper)", loc="left", fontsize=10)
    fig.colorbar(im2, ax=axs[2], shrink=0.7, label="Difference (m)")
    for ax in axs:
        ax.set_xlabel("Longitude (°)")
    axs[0].set_ylabel("Latitude (°)")
    fig.suptitle("Predicted bathymetry off NW Africa: ridge on all labelled cells, every 4th cell (~1.9 km); "
                 "agreement with GEBCO is not accuracy", fontsize=10, x=0.01, ha="left")
    fig.savefig("figures/prediction_map.png", dpi=130)
    (RESULTS / "prediction_map.json").write_text(json.dumps(stats, indent=1))
    print("saved results/prediction_map.json, figures/prediction_map.png")


if __name__ == "__main__":
    main()
