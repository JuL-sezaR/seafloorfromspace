"""
E70. Kriging baselines on the held-out tiles (sixth external review, post hoc).

Two geostatistical baselines on the development seeds 0-9, scored on the same test cells as the main results:
    ordinary kriging (OK)    of the measured depth itself, from the training cells around each test cell
    regression kriging (RK)  ridge regression (12 inputs, alpha 0.01, as experiments/main_preds.py) plus
                             ordinary kriging of its training residuals
Kriging: exponential variogram with nugget, fitted by least squares to the empirical semivariogram of a random
subsample of training cells (15 km bins up to 300 km); each test cell uses its 32 nearest training cells (from a
random pool of 300,000 training cells) in an ordinary kriging system. Distances in km at 21.5 N (as E67).
Nothing here is tuned on test data.

    python -m experiments.review6_kriging      # -> results/review6_kriging.json
"""
import json
import time

import numpy as np
from scipy.optimize import curve_fit
from scipy.spatial import cKDTree

from src.dataset import FEATURES, load_cells
from src.evaluate import RESULTS
from src.split import CONFIRM_SEEDS, ROLE_TEST, ROLE_TRAIN, SEEDS, load_labels, load_roles
from src.tabular_models import TRAIN_SAMPLE, make_ridge, sample

MEAN_LAT = 21.5
POOL, K, CHUNK = 300_000, 32, 20_000
BIN_KM, MAX_KM = 15.0, 300.0


def expo(h, nugget, sill, rng_km):
    return nugget + sill * (1.0 - np.exp(-3.0 * h / rng_km))


def fit_variogram(xy, v, rng):
    i = rng.choice(v.size, min(v.size, 30_000), replace=False)
    a, b = rng.integers(0, i.size, 3_000_000), rng.integers(0, i.size, 3_000_000)
    h = np.hypot(*(xy[i[a]] - xy[i[b]]).T)
    g = 0.5 * (v[i[a]] - v[i[b]]) ** 2
    edges = np.arange(0.0, MAX_KM + BIN_KM, BIN_KM)
    k = np.digitize(h, edges) - 1
    ok = (k >= 0) & (k < edges.size - 1) & (h > 0)
    hb = np.array([h[ok & (k == j)].mean() for j in range(edges.size - 1)])
    gb = np.array([g[ok & (k == j)].mean() for j in range(edges.size - 1)])
    var = float(v.var())
    p, _ = curve_fit(expo, hb, gb, p0=[0.1 * var, 0.9 * var, 100.0],
                     bounds=([0.0, 1e-6, 1.0], [10 * var, 10 * var, 5000.0]), maxfev=20_000)
    return [float(x) for x in p]


def ok_predict(pool_xy, pool_v, q_xy, params):
    nugget, sill, rng_km = params
    cov = lambda h: sill * np.exp(-3.0 * h / rng_km)
    tree = cKDTree(pool_xy)
    out = np.empty(q_xy.shape[0])
    for s in range(0, q_xy.shape[0], CHUNK):
        q = q_xy[s:s + CHUNK]
        d0, idx = tree.query(q, k=K)
        nb = pool_xy[idx]                                            # (n, K, 2)
        dij = np.linalg.norm(nb[:, :, None, :] - nb[:, None, :, :], axis=-1)
        n = q.shape[0]
        A = np.ones((n, K + 1, K + 1))
        A[:, :K, :K] = cov(dij) + nugget * np.eye(K)
        A[:, K, K] = 0.0
        rhs = np.ones((n, K + 1))
        rhs[:, :K] = cov(d0)
        w = np.linalg.solve(A, rhs[..., None])[..., 0][:, :K]
        out[s:s + CHUNK] = (w * pool_v[idx]).sum(1)
    return out


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def main():
    cells = load_cells()
    row, col = cells["row"], cells["col"]
    y = cells["depth"].astype("float64")
    X = np.column_stack([cells[f] for f in FEATURES]).astype("float32")
    _, _, t = load_labels()
    lon, lat = t.c + t.a * (col + 0.5), t.f + t.e * (row + 0.5)
    xy = np.column_stack([lon * 111.32 * np.cos(np.radians(MEAN_LAT)), lat * 110.57])
    seeds = list(SEEDS) + list(CONFIRM_SEEDS)
    out = {"seeds": seeds, "runs": {"ridge": [], "ordinary kriging": [], "regression kriging": []},
           "variograms": {"depth": [], "ridge residual": []}}
    for seed in seeds:
        t0 = time.time()
        role = load_roles(seed)[row, col]
        rng = np.random.default_rng(seed)
        tr_all = np.flatnonzero(role == ROLE_TRAIN)
        tr = sample(tr_all, TRAIN_SAMPLE, rng)
        te = np.flatnonzero(role == ROLE_TEST)
        ridge = make_ridge(0.01).fit(X[tr], y[tr])
        pool = sample(tr_all, POOL, rng)
        res_pool = y[pool] - ridge.predict(X[pool])
        p_ridge = ridge.predict(X[te])
        vg_d = fit_variogram(xy[pool], y[pool], rng)
        vg_r = fit_variogram(xy[pool], res_pool, rng)
        p_ok = ok_predict(xy[pool], y[pool], xy[te], vg_d)
        p_rk = p_ridge + ok_predict(xy[pool], res_pool, xy[te], vg_r)
        for k, p in (("ridge", p_ridge), ("ordinary kriging", p_ok), ("regression kriging", p_rk)):
            out["runs"][k].append({"n": int(te.size), "rmse": rmse(y[te], p)})
        out["variograms"]["depth"].append(vg_d)
        out["variograms"]["ridge residual"].append(vg_r)
        print(f"seed {seed}: ridge {out['runs']['ridge'][-1]['rmse']:.0f}, OK {out['runs']['ordinary kriging'][-1]['rmse']:.0f}, "
              f"RK {out['runs']['regression kriging'][-1]['rmse']:.0f} m; residual range {vg_r[2]:.0f} km "
              f"({time.time() - t0:.0f} s)", flush=True)
    r = {k: np.array([x["rmse"] for x in v]) for k, v in out["runs"].items()}
    out["summary"] = {k: {"mean": float(v.mean()), "sd": float(v.std(ddof=1))} for k, v in r.items()}
    out["summary"]["RK wins over ridge"] = int((r["regression kriging"] < r["ridge"]).sum())
    out["summary"]["RK gain over ridge, mean and sd"] = [float((r["ridge"] - r["regression kriging"]).mean()),
                                                         float((r["ridge"] - r["regression kriging"]).std(ddof=1))]
    print(json.dumps(out["summary"], indent=1))
    (RESULTS / "review6_kriging.json").write_text(json.dumps(out, indent=1))
    print("saved results/review6_kriging.json")


if __name__ == "__main__":
    main()
