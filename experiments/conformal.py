"""
E41. Conformal prediction intervals for ridge (90%). Plan: docs/report_notes.md 7.30, committed before running.

Split conformal with spatially held-out calibration: per seed, ridge is fitted on the training cells (as in
src/tabular_models.py), the absolute residuals on the VALIDATION tiles calibrate the interval half-width
q = the ceil((n + 1)(1 - alpha)) / n quantile, and coverage is measured on the TEST tiles. Two versions:
    global     one q for all cells
    Mondrian   one q per distance band to the nearest training cell (16-30, 30-50, 50-100, >= 100 km, as E34);
               a band with < 1,000 validation cells falls back to the global q
Claims CF1 (global) and CF2 (Mondrian): test coverage within 85-95% in >= 8 of 10 seeds.
Validation tiles are held out like test tiles, so this is the spatial analogue of exchangeability; it is not
guaranteed, because tiles differ.
Also: a map of the Mondrian interval width for the product map (E36), from each point's distance to the nearest
labelled cell and the half-widths averaged over seeds 0-9.

    python -m experiments.conformal     # -> results/conformal.json, figures/conformal_width_map.png
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import distance_transform_edt

from src.dataset import FEATURES, load_cells
from src.evaluate import RESULTS
from src.linear_baseline import read
from src.split import CONFIRM_SEEDS, ROLE_TEST, ROLE_TRAIN, ROLE_VAL, SEEDS, load_labels, load_roles
from src.tabular_models import TRAIN_SAMPLE, VAL_SAMPLE, make_ridge, sample

ALPHA = 0.10
BINS = [(16, 30), (30, 50), (50, 100), (100, 1e9)]
CELL_KM = 0.4787
SAMPLING = (CELL_KM, CELL_KM * np.cos(np.radians(21.5)))


def qhat(res):
    n = res.size
    return float(np.quantile(res, min(1.0, np.ceil((n + 1) * (1 - ALPHA)) / n)))


def band_of(d):
    b = np.full(d.shape, -1)
    for i, (lo, hi) in enumerate(BINS):
        b[(d >= lo) & (d < hi)] = i
    return b


def ok_cov(c):
    return 0.85 <= c <= 0.95


def main():
    depth, labelled, t = load_labels()
    cells = load_cells()
    row, col = cells["row"], cells["col"]
    y = cells["depth"].astype("float64")
    X = np.column_stack([cells[f] for f in FEATURES]).astype("float32")
    rows, qband_all = [], []
    for seed in list(SEEDS) + list(CONFIRM_SEEDS):
        role_grid = load_roles(seed)
        role = role_grid[row, col]
        rng = np.random.default_rng(seed)
        tr = sample(np.flatnonzero(role == ROLE_TRAIN), TRAIN_SAMPLE, rng)
        sample(np.flatnonzero(role == ROLE_VAL), VAL_SAMPLE, rng)   # keep the RNG stream as in tabular_models
        model = make_ridge(0.01).fit(X[tr], y[tr])
        va, te = np.flatnonzero(role == ROLE_VAL), np.flatnonzero(role == ROLE_TEST)
        rv, rt = np.abs(model.predict(X[va]) - y[va]), np.abs(model.predict(X[te]) - y[te])
        dist = distance_transform_edt(role_grid != ROLE_TRAIN, sampling=SAMPLING)
        bv, bt = band_of(dist[row[va], col[va]]), band_of(dist[row[te], col[te]])
        qg = qhat(rv)
        qb = [qhat(rv[bv == i]) if (bv == i).sum() >= 1000 else qg for i in range(len(BINS))]
        qband_all.append(qb)
        half = np.array([qb[i] if i >= 0 else qg for i in bt])
        cov_g, cov_m = float(np.mean(rt <= qg)), float(np.mean(rt <= half))
        cov_band = [float(np.mean(rt[bt == i] <= qb[i])) if (bt == i).any() else None for i in range(len(BINS))]
        rows.append(dict(seed=seed, q_global=qg, q_band=qb, coverage_global=cov_g, coverage_mondrian=cov_m,
                         coverage_by_band=cov_band, mean_width_global=2 * qg, mean_width_mondrian=float(2 * half.mean())))
        print(f"seed {seed}: global half-width {qg:.0f} m, coverage {cov_g:.1%}; Mondrian half-widths "
              + "/".join(f"{q:.0f}" for q in qb) + f" m, coverage {cov_m:.1%} (by band "
              + " ".join("-" if c is None else f"{c:.0%}" for c in cov_band) + ")", flush=True)
    cg = np.array([r["coverage_global"] for r in rows])
    cm = np.array([r["coverage_mondrian"] for r in rows])
    v1 = "met" if sum(ok_cov(c) for c in cg) >= 8 else "not met"
    v2 = "met" if sum(ok_cov(c) for c in cm) >= 8 else "not met"
    print(f"CF1 global: coverage {cg.mean():.1%} (range {cg.min():.1%}-{cg.max():.1%}), within 85-95% in "
          f"{sum(ok_cov(c) for c in cg)}/10 -> {v1.upper()}")
    print(f"CF2 Mondrian: coverage {cm.mean():.1%} (range {cm.min():.1%}-{cm.max():.1%}), within 85-95% in "
          f"{sum(ok_cov(c) for c in cm)}/10 -> {v2.upper()}")

    # width map: distance to the nearest labelled cell -> band -> mean Mondrian half-width over seeds
    qmean = np.array(qband_all).mean(0)
    land = read("land_mask_480m.tif") > 0.5
    dist_lab = distance_transform_edt(~labelled, sampling=SAMPLING)
    step = 4
    dl = dist_lab[::step, ::step]
    width = np.full(dl.shape, np.nan)
    b = band_of(np.maximum(dl, 16.0))           # cells closer than 16 km use the nearest band
    for i in range(len(BINS)):
        width[b == i] = 2 * qmean[i]
    width[land[::step, ::step]] = np.nan
    ext = [t.c, t.c + t.a * depth.shape[1], t.f + t.e * depth.shape[0], t.f]
    fig, ax = plt.subplots(figsize=(6.5, 6.2), constrained_layout=True)
    im = ax.imshow(width, extent=ext, cmap="viridis")
    fig.colorbar(im, ax=ax, shrink=0.7, label="width of the 90% interval (m)")
    ax.set_title("Ridge 90% conformal interval width by distance to surveys", loc="left", fontsize=10)
    ax.set_xlabel("Longitude (°)")
    ax.set_ylabel("Latitude (°)")
    fig.savefig("figures/conformal_width_map.png", dpi=130)
    out = {"alpha": ALPHA, "seeds": rows, "CF1_global": {"coverage": cg.round(4).tolist(), "verdict": v1},
           "CF2_mondrian": {"coverage": cm.round(4).tolist(), "verdict": v2},
           "mean_half_width_by_band": dict(zip(["16-30", "30-50", "50-100", ">=100"], qmean.round(1).tolist()))}
    (RESULTS / "conformal.json").write_text(json.dumps(out, indent=1))
    print("half-width by band (mean over seeds): " + ", ".join(f"{k} km {v:.0f} m" for k, v in out["mean_half_width_by_band"].items()))
    print("saved results/conformal.json, figures/conformal_width_map.png")


if __name__ == "__main__":
    main()
