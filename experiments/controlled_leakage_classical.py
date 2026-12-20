"""
E48b. Classical method in the controlled distance test without subsampling (plan: docs/report_notes.md 7.57).

Same draws, test cells, d values and validation draws as experiments.controlled_leakage (E48). The classical
method (sounding trend + k * g_bp) is fitted on ALL training cells of the pool at each d instead of the equal-size
sample: the sounding trend needs a minimum smoothed count of training cells, which the 13% sample of E48 misses
along thin ship tracks. Ridge and LightGBM are not rerun.

    python -m experiments.controlled_leakage_classical   # -> results/controlled_leakage_classical.json
"""
import json
import time
import warnings

import numpy as np
from scipy.spatial import cKDTree

from experiments.controlled_leakage import D_KM, DRAWS, VAL_SHARE, draw_test, km_xy, rmse
from src.dataset import load_cells
from src.evaluate import RESULTS
from src.linear_baseline import fit_predict as linear_fit_predict
from src.linear_baseline import read
from src.split import ROLE_BUFFER, ROLE_TEST, ROLE_TRAIN, ROLE_VAL, load_labels


def main():
    warnings.filterwarnings("ignore")
    cells = load_cells()
    row, col = cells["row"], cells["col"]
    y = cells["depth"].astype("float64")
    xy = km_xy(cells["lon"].astype("float64"), cells["lat"].astype("float64"))
    depth, _, t = load_labels()
    d64 = depth.astype("float64")
    g_bp = read("grav_bp_480m.tif")
    res = {str(d): [] for d in D_KM}
    n_train = {str(d): [] for d in D_KM}
    for draw in range(DRAWS):
        t0 = time.time()
        rng = np.random.default_rng(500 + draw)          # same test cells as E48
        te = draw_test(xy, rng)
        dist, _ = cKDTree(xy[te]).query(xy)
        not_test = np.ones(y.size, bool)
        not_test[te] = False
        for d in D_KM:
            pool = np.flatnonzero(not_test & (dist >= d))
            r = np.random.default_rng(10_000 * draw + int(d * 10))   # same validation draw as E48
            is_val = r.random(pool.size) < VAL_SHARE
            tr, va = pool[~is_val], pool[is_val]
            role = np.full(depth.shape, ROLE_BUFFER, dtype="int8")
            role[row[tr], col[tr]] = ROLE_TRAIN
            role[row[va], col[va]] = ROLE_VAL
            role[row[te], col[te]] = ROLE_TEST
            base = linear_fit_predict(d64, role, t, g_bp)["sounding trend + k * g_bp"]
            res[str(d)].append(rmse(base[row[te], col[te]], y[te]))
            n_train[str(d)].append(int(tr.size))
        print(f"draw {draw}: " + ", ".join(f"{d:g} km {res[str(d)][-1]:.0f}" for d in D_KM)
              + f" ({time.time() - t0:.0f} s)", flush=True)
    print("\nclassical, all training cells of the pool: test RMSE (m), mean +/- std over draws")
    for d in D_KM:
        v = np.array(res[str(d)])
        print(f"  d {d:5g} km: {v.mean():6.0f} +/- {v.std(ddof=1):4.0f}  (train cells {np.mean(n_train[str(d)]):,.0f})")
    (RESULTS / "controlled_leakage_classical.json").write_text(
        json.dumps({"rmse": res, "n_train": n_train, "d_km": D_KM}, indent=1))
    print("saved results/controlled_leakage_classical.json")


if __name__ == "__main__":
    main()
