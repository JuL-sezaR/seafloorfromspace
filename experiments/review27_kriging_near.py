"""
Review 27 (post hoc, 22 Dec 2026). Ordinary kriging where ships are near.

The report calls LightGBM the best of three models under a random split and close to training data (Figure 2), but the usual method for
short gaps, kriging, was tested only on held-out tiles (experiments/review6_kriging.py). Here it gets the same training cells and the
same test cells as ridge regression and LightGBM:
    random   random cell split, seeds 0-4 (sample of 600,000 training cells, all test cells)
    tiles    held-out tiles, seeds 0-14; also ridge regression plus kriging of its training residuals
    band     the three latitude bands of experiments/leave_region_out.py (0-2)
    remove   removal test of experiments/controlled_leakage.py (Figure 2b): 8 draws, 9 distances
Variogram: power model with a nugget, gamma(h) = n + c * h^a, fitted on training cells with logarithmic distance bins from 0.4 to 300 km,
so that short distances count as well (review6 used 15 km bins and one exponential model). A first try with two nested exponential
models ended at its parameter bounds, where it is a linear variogram, and gave nearly the same errors (26.2 m on the random split and
695 m on the tiles of seed 0). The power model has no such bounds. It fits the variogram well at short distances and is too high beyond
150 km. 32 nearest training cells. Nothing is tuned on test cells. The ridge regression error is recomputed as a check that samples and test cells are the same as in the stored runs.

    python -m experiments.review27_kriging_near random 0      # one seed (0-4)
    python -m experiments.review27_kriging_near tiles 0       # one seed (0-14), band 0 (0-2)
    python -m experiments.review27_kriging_near remove 0      # one draw (0-7)
    python -m experiments.review27_kriging_near merge         # -> results/review27_kriging_near.json
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from experiments.controlled_leakage import D_KM, VAL_SHARE, draw_test, km_xy
from src.dataset import FEATURES, load_cells
from src.evaluate import RESULTS
from src.split import ROLE_TEST, ROLE_TRAIN, load_roles, random_roles
from src.tabular_models import TRAIN_SAMPLE, make_ridge, sample

K, CHUNK = 32, 10_000
TMP = Path(os.environ.get("TMP26", "."))


def model(p, h):
    n, c, a = p
    return n + c * h ** a


def fit_variogram(xy, v, rng):
    """Semivariogram from near pairs (64 nearest cells of 20,000 cells) and random pairs, fitted in relative terms."""
    a = rng.choice(v.size, min(v.size, 20_000), replace=False)
    d, i = cKDTree(xy).query(xy[a], k=65, workers=2)
    h, g = [d[:, 1:].ravel()], [0.5 * (v[a][:, None] - v[i[:, 1:]]).ravel() ** 2]
    p, q = rng.integers(0, v.size, 2_000_000), rng.integers(0, v.size, 2_000_000)
    h.append(np.linalg.norm(xy[p] - xy[q], axis=1)); g.append(0.5 * (v[p] - v[q]) ** 2)
    h, g = np.concatenate(h), np.concatenate(g)
    e = np.geomspace(0.4, 300, 26)
    k = np.digitize(h, e) - 1
    ok = [j for j in range(e.size - 1) if (k == j).sum() >= 200]
    hb, gb = np.array([h[k == j].mean() for j in ok]), np.array([g[k == j].mean() for j in ok])
    f = lambda x: np.log(model((np.exp(x[0]), np.exp(x[1]), x[2]), hb) / gb)
    r = least_squares(f, [np.log(gb[0] / 2), np.log(gb[0]), 1.0], bounds=([np.log(1e-3), np.log(1e-3), 0.1], [np.log(gb[3]), np.log(gb.max()), 1.95]))
    return np.array([np.exp(r.x[0]), np.exp(r.x[1]), r.x[2]]), float(np.sqrt(np.mean(r.fun ** 2)))


def krige(xy, v, q_xy, p):
    scale = model(p, 10.0)                                                   # only for the numerical condition of the system
    tree, out = cKDTree(xy), np.empty(q_xy.shape[0])
    for s in range(0, q_xy.shape[0], CHUNK):
        q = q_xy[s:s + CHUNK]
        d0, i = tree.query(q, k=K, workers=2)
        nb = xy[i]
        c = np.einsum("nki,nki->nk", nb, nb)
        d2 = c[:, :, None] + c[:, None, :] - 2 * np.einsum("nki,nli->nkl", nb, nb)
        A = np.ones((q.shape[0], K + 1, K + 1))
        A[:, :K, :K] = model(p, np.sqrt(np.maximum(d2, 0))) / scale * (1 - np.eye(K))
        A[:, K, K] = 0.0
        b = np.ones((q.shape[0], K + 1)); b[:, :K] = model(p, d0) / scale
        out[s:s + CHUNK] = (np.linalg.solve(A, b[..., None])[..., 0][:, :K] * v[i]).sum(1)
    return out


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def main():
    what = sys.argv[1]
    if what == "merge":
        out = {k: {} for k in ("random", "tiles", "band", "remove")}
        for k in out:
            for f in sorted(TMP.glob(f"r27_{k}_*.json")):
                out[k][f.stem.split("_")[-1]] = json.loads(f.read_text())
            print(k, sorted(out[k]))
        (RESULTS / "review27_kriging_near.json").write_text(json.dumps(out, indent=1))
        return
    n = int(sys.argv[2])
    t0 = time.time()
    c = load_cells()
    y = c["depth"].astype("float64")
    xy = km_xy(c["lon"].astype("float64"), c["lat"].astype("float64"))
    xy = xy - xy.mean(0)
    X = np.column_stack([c[f] for f in FEATURES]).astype("float32")
    row, col = c["row"], c["col"]
    del c
    res = {}
    if what != "remove":
        if what == "band":
            from experiments.leave_region_out import FOLDS, band_roles
            from src.split import load_labels
            depth, labelled, t = load_labels()
            role = band_roles(depth, labelled, t, list(FOLDS.values())[n], seed=n)[row, col]
        else:
            role = (random_roles if what == "random" else load_roles)(n)[row, col]
        rng = np.random.default_rng(n)
        tr = sample(np.flatnonzero(role == ROLE_TRAIN), TRAIN_SAMPLE, rng)
        te = np.flatnonzero(role == ROLE_TEST)
        p, dev = fit_variogram(xy[tr], y[tr], np.random.default_rng(90 + n))
        ridge = make_ridge(0.01).fit(X[tr], y[tr])
        pr = ridge.predict(X[te])
        res = {"n_test": int(te.size), "ridge": rmse(pr, y[te]),
               "kriging": rmse(krige(xy[tr], y[tr], xy[te], p), y[te]), "variogram": p.tolist(), "relative misfit": dev}
        e = y[tr] - ridge.predict(X[tr])
        pe, de = fit_variogram(xy[tr], e, np.random.default_rng(90 + n))
        res["ridge + kriged residuals"] = rmse(pr + krige(xy[tr], e, xy[te], pe), y[te])
        res["residual variogram"], res["residual misfit"] = pe.tolist(), de
        print(what, n, {k: (round(v, 1) if isinstance(v, float) else v) for k, v in res.items() if "variogram" not in k}, f"({time.time() - t0:.0f} s)")
    else:
        te = draw_test(km_xy_raw(row, col), np.random.default_rng(500 + n))
        dist, _ = cKDTree(xy[te]).query(xy)
        not_test = np.ones(y.size, bool); not_test[te] = False
        pools = {d: np.flatnonzero(not_test & (dist >= d)) for d in D_KM}
        n_train = min(TRAIN_SAMPLE, int(min(q.size for q in pools.values()) * (1 - VAL_SHARE)))
        for d in D_KM:
            r = np.random.default_rng(10_000 * n + int(d * 10))
            pool = pools[d]
            tr = sample(pool[~(r.random(pool.size) < VAL_SHARE)], n_train, r)
            p, dev = fit_variogram(xy[tr], y[tr], np.random.default_rng(90 + n))
            res[str(d)] = {"n_test": int(te.size), "ridge": rmse(make_ridge(0.01).fit(X[tr], y[tr]).predict(X[te]), y[te]) if d in (0, 64) else None,
                           "kriging": rmse(krige(xy[tr], y[tr], xy[te], p), y[te]), "variogram": p.tolist(), "relative misfit": dev}
            print(what, n, d, res[str(d)]["ridge"], round(res[str(d)]["kriging"], 1), f"({time.time() - t0:.0f} s)", flush=True)
    (TMP / f"r27_{what}_{n}.json").write_text(json.dumps(res))


def km_xy_raw(row, col):
    c = load_cells()
    return km_xy(c["lon"].astype("float64"), c["lat"].astype("float64"))


if __name__ == "__main__":
    main()
