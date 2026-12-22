"""
E73 (ninth external review, post hoc): experiments/controlled_leakage.py with larger exclusion radii
(0, 64, 100, 150 and 220 km) on test cells at least 440 km apart, 12 draws; the training sample size is the
minimum over these pools. Output
results/review9_gap_size.json.

E48. Controlled spatial leakage (plan in docs/report_notes.md 7.41, written before running; descriptive).

Deviations from the plan, decided before any result: 8 draws instead of 5 (more test cells), and the training
sample is the smallest pool over d (not always 600,000) so that its size is equal at every d.

Fixed test cells: DRAWS draws of isolated single labelled cells, chosen greedily at random with at least SPACING_KM
between any two. For each exclusion distance d, training = every other labelled cell at least d km from every test
cell (a random 15% of them is validation, for early stopping). The training sample has the SAME size at every d
within a draw: the smallest pool over d (capped at 600,000), so only the distance to the test cells changes.
Models: classical (sounding trend + k * g_bp from the training cells), ridge, LightGBM (all 12 inputs).

    python -m experiments.controlled_leakage           # -> results/controlled_leakage.json
    python -m experiments.controlled_leakage --check   # pool sizes only, no training
"""
import json
import sys
import time
import warnings

import lightgbm as lgb
import numpy as np
from scipy.spatial import cKDTree

from src.dataset import FEATURES, load_cells
from src.evaluate import RESULTS
from src.linear_baseline import fit_predict as linear_fit_predict
from src.linear_baseline import read
from src.split import ROLE_BUFFER, ROLE_TEST, ROLE_TRAIN, ROLE_VAL, load_labels
from src.tabular_models import LGB_PARAMS, TRAIN_SAMPLE, VAL_SAMPLE, make_ridge, sample

D_KM = [0, 64, 100, 150, 220]
DRAWS = 12
SPACING_KM = 440.0  # twice the largest radius, so exclusion zones do not cover the whole area
VAL_SHARE = 0.15


EARTH_KM = 6371.0


def km_xy(lon, lat):
    """3-D points on a sphere of the Earth's radius (km). The straight-line (chord) distance between two points
    equals the great-circle distance to within 0.01% at 100 km. (A first run used lon * cos(lat) of each point
    as x, which adds a spurious east-west distance between points at different latitudes; discarded.)"""
    la, lo = np.radians(lat), np.radians(lon)
    return EARTH_KM * np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])


def draw_test(xy, rng, n_candidates=300_000):
    cand = rng.choice(xy.shape[0], min(n_candidates, xy.shape[0]), replace=False)
    chosen, pts = [], np.empty((0, 3))
    for i in cand:
        if pts.shape[0] == 0 or np.min(np.linalg.norm(pts - xy[i], axis=1)) >= SPACING_KM:
            chosen.append(i)
            pts = np.vstack([pts, xy[i]])
    return np.array(chosen)


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def main():
    warnings.filterwarnings("ignore")
    check = "--check" in sys.argv
    cells = load_cells()
    row, col = cells["row"], cells["col"]
    y = cells["depth"].astype("float64")
    X = np.column_stack([cells[f] for f in FEATURES]).astype("float32")
    xy = km_xy(cells["lon"].astype("float64"), cells["lat"].astype("float64"))
    depth, _, t = load_labels()
    d64 = depth.astype("float64")
    g_bp = read("grav_bp_480m.tif")

    res = {m: {str(d): [] for d in D_KM} for m in ("classical", "ridge", "lgbm")}
    info = []
    for draw in range(DRAWS):
        t0 = time.time()
        rng = np.random.default_rng(500 + draw)
        te = draw_test(xy, rng)
        dist, _ = cKDTree(xy[te]).query(xy)
        not_test = np.ones(y.size, bool)
        not_test[te] = False
        pools = {d: np.flatnonzero(not_test & (dist >= d)) for d in D_KM}
        n_train = min(TRAIN_SAMPLE, int(min(p.size for p in pools.values()) * (1 - VAL_SHARE)))
        info.append({"draw": draw, "n_test": int(te.size), "n_train": n_train,
                     "pool_sizes": {str(d): int(p.size) for d, p in pools.items()}})
        print(f"draw {draw}: {te.size} test cells, training sample {n_train:,}, pool at 64 km "
              f"{pools[64].size:,}", flush=True)
        if check:
            continue
        for d in D_KM:
            r = np.random.default_rng(10_000 * draw + int(d * 10))
            pool = pools[d]
            is_val = r.random(pool.size) < VAL_SHARE
            tr = sample(pool[~is_val], n_train, r)
            va = sample(pool[is_val], VAL_SAMPLE, r)
            role = np.full(depth.shape, ROLE_BUFFER, dtype="int8")
            role[row[tr], col[tr]] = ROLE_TRAIN
            role[row[va], col[va]] = ROLE_VAL
            role[row[te], col[te]] = ROLE_TEST
            base = linear_fit_predict(d64, role, t, g_bp)["sounding trend + k * g_bp"]
            res["classical"][str(d)].append(rmse(base[row[te], col[te]], y[te]))
            res["ridge"][str(d)].append(rmse(make_ridge(0.01).fit(X[tr], y[tr]).predict(X[te]), y[te]))
            gbm = lgb.LGBMRegressor(random_state=draw, **LGB_PARAMS)
            gbm.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], callbacks=[lgb.early_stopping(100, verbose=False)])
            res["lgbm"][str(d)].append(rmse(gbm.predict(X[te]), y[te]))
            print(f"   d {d:>4} km: classical {res['classical'][str(d)][-1]:6.0f}  ridge {res['ridge'][str(d)][-1]:5.0f}"
                  f"  LightGBM {res['lgbm'][str(d)][-1]:5.0f}", flush=True)
        print(f"draw {draw} done ({time.time() - t0:.0f} s)", flush=True)
    if check:
        return

    print("\ntest RMSE (m), mean ± std over draws (same test cells at every d)")
    print(f"  {'d (km)':>7s} {'classical':>14s} {'ridge':>14s} {'LightGBM':>14s}   LightGBM - ridge (draws LightGBM better)")
    for d in D_KM:
        v = {m: np.array(res[m][str(d)]) for m in res}
        diff = v["lgbm"] - v["ridge"]
        print(f"  {d:7.1f} " + " ".join(f"{v[m].mean():7.0f} ± {v[m].std(ddof=1):4.0f}" for m in res)
              + f"   {diff.mean():+6.0f} ({(diff < 0).sum()}/{diff.size})")
    (RESULTS / "review9_gap_size.json").write_text(json.dumps({"rmse": res, "draws": info, "d_km": D_KM,
                                                                 "spacing_km": SPACING_KM}, indent=1))
    print("saved results/review9_gap_size.json")


if __name__ == "__main__":
    main()
