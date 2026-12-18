"""
E64. Classical method with an out-of-tile regional map when fitting a and k (third external review, 19 Dec 2026).

The published baseline fits d - T = a + k * g_bp on the training cells with the T built from those same cells
(in-sample T). Ridge with T as an input (E59) used a cross-fitted T instead. Here a and k are fitted on the
training cells with the cross-fitted T of E59 (per training tile, T rebuilt without that tile and 16 km around
it); test cells use the usual T from all training cells, as before. Seeds 0-9, test cells.
Reading fixed before running: the classical baseline is "underfitted by the in-sample T" if the cross-fitted fit
is better in at least 8 of 10 seeds with mean gain larger than its sample std.

    python -m experiments.review3_classical_cv      # -> results/review3_classical_cv.json
"""
import json
import time

import numpy as np

from experiments.regional_trend_input import trend_feature
from src.dataset import load_cells
from src.evaluate import RESULTS
from src.linear_baseline import add_gravity, read, sounding_trend
from src.split import CONFIRM_SEEDS, ROLE_TEST, ROLE_TRAIN, SEEDS, cell_lonlat, load_labels, load_roles, tile_corner


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def main():
    cells = load_cells()
    row, col = cells["row"], cells["col"]
    depth, _, transform = load_labels()
    depth = depth.astype("float64")
    g = read("grav_bp_480m.tif")
    lon, lat = cell_lonlat(transform, depth.shape)
    lo0, la0 = tile_corner(lon, lat)
    res = {"in-sample T (published)": [], "cross-fitted T": []}
    coef = {"in-sample T (published)": [], "cross-fitted T": []}
    for seed in list(SEEDS) + list(CONFIRM_SEEDS):
        t0 = time.time()
        role_grid = load_roles(seed)
        role = role_grid[row, col]
        tr, te = role == ROLE_TRAIN, role == ROLE_TEST
        trend = sounding_trend(depth, role_grid, transform)
        lin, c0 = add_gravity(depth, role_grid, trend, g)
        y = depth[row, col]
        res["in-sample T (published)"].append(rmse(lin[row[te], col[te]], y[te]))
        coef["in-sample T (published)"].append([float(c0[0]), float(c0[1])])
        T_cv = trend_feature(depth, role_grid, transform, lon, lat, lo0, la0, row, col)
        gc = g[row, col]
        X = np.column_stack([np.ones(tr.sum()), gc[tr]])
        c1, *_ = np.linalg.lstsq(X, y[tr] - T_cv[tr], rcond=None)
        pred = trend[row[te], col[te]] + c1[0] + c1[1] * gc[te]
        res["cross-fitted T"].append(rmse(pred, y[te]))
        coef["cross-fitted T"].append([float(c1[0]), float(c1[1])])
        print(f"seed {seed}: in-sample {res['in-sample T (published)'][-1]:.1f} m (k {c0[1]:.1f}), "
              f"cross-fitted {res['cross-fitted T'][-1]:.1f} m (k {c1[1]:.1f})  ({time.time() - t0:.0f} s)", flush=True)
    d = np.array(res["in-sample T (published)"]) - np.array(res["cross-fitted T"])
    wins = int((d > 0).sum())
    verdict = "supported" if wins >= 8 and d.mean() > d.std(ddof=1) else "not supported"
    for k, v in res.items():
        print(f"  {k:26s} {np.mean(v):6.1f} +/- {np.std(v, ddof=1):5.1f}")
    print(f"gain of the cross-fitted fit {d.mean():+.1f} +/- {d.std(ddof=1):.1f} m, positive in {wins}/10: {verdict}")
    (RESULTS / "review3_classical_cv.json").write_text(json.dumps(
        {"per_seed": res, "coef_a_k": coef, "gain": {"mean": float(d.mean()), "std": float(d.std(ddof=1)),
                                                      "wins": wins, "verdict": verdict},
         "seeds": list(SEEDS) + list(CONFIRM_SEEDS)}, indent=1))
    print("saved results/review3_classical_cv.json")


if __name__ == "__main__":
    main()
