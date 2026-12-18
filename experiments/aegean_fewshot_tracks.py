"""
E57. Aegean few-shot adaptation with clustered, track-like local samples (plan: docs/report_notes.md 7.50,
written before running).

E51 (experiments/aegean_fewshot.py) unchanged except the sampling: the n local cells come in segments of
SEGMENT neighbouring labelled training cells (a random training cell and its SEGMENT - 1 nearest training cells
in grid distance), so n = 100 is two short surveys instead of 100 scattered cells. Aegean seeds 0-4, three
draws per n, transfer models from NW Africa seeds 0-4.

    python -m experiments.aegean_fewshot_tracks     # -> results/aegean_fewshot_tracks.json
"""
import json
import time
import warnings

import lightgbm as lgb
import numpy as np
from scipy.spatial import cKDTree

from experiments.aegean_fewshot import DRAWS, NW_SEEDS, rmse, verdict
from experiments.aegean_prepare import AEG
from experiments.aegean_transfer import AEG_SEEDS, aegean_roles, fit_tabular
from experiments.aegean_transfer import read as aread
from src.dataset import FEATURES, load_cells
from src.evaluate import RESULTS
from src.split import ROLE_TEST, ROLE_TRAIN, ROLE_VAL
from src.split import load_roles as nwa_roles
from src.tabular_models import LGB_PARAMS, TRAIN_SAMPLE, VAL_SAMPLE, make_ridge, sample

N_LIST = [100, 1000, 10000]
SEGMENT = 50


def track_sample(pool, tree, coords, n, rng):
    """n cells as segments of SEGMENT neighbouring pool cells around random starting cells."""
    chosen = []
    seen = set()
    while len(chosen) < n:
        start = rng.integers(pool.size)
        _, nb = tree.query(coords[start], k=SEGMENT)
        for j in np.atleast_1d(nb):
            if j not in seen and len(chosen) < n:
                seen.add(j)
                chosen.append(pool[j])
    return np.array(chosen)


def main():
    warnings.filterwarnings("ignore")
    nw = load_cells()
    Xnw = np.column_stack([nw[f] for f in FEATURES]).astype("float32")
    transfer = []
    for nws in NW_SEEDS:
        nw_role = nwa_roles(nws)[nw["row"], nw["col"]]
        rng = np.random.default_rng(nws)
        tr = sample(np.flatnonzero(nw_role == ROLE_TRAIN), TRAIN_SAMPLE, rng)
        va = sample(np.flatnonzero(nw_role == ROLE_VAL), VAL_SAMPLE, rng)
        transfer.append(fit_tabular(Xnw, nw["depth"].astype("float64"), tr, va, nws))

    ae = dict(np.load(AEG / "cells.npz"))
    depth = aread(AEG, "depth_480m.tif")
    labelled = (aread(AEG, "validfrac_480m.tif") >= 0.5) & np.isfinite(depth)
    y = ae["depth"].astype("float64")
    X = np.column_stack([ae[f] for f in FEATURES]).astype("float32")
    row, col = ae["row"], ae["col"]
    PR = [m[0].predict(X) for m in transfer]

    res, spread = {}, {}
    for seed in AEG_SEEDS:
        t0 = time.time()
        rc = aegean_roles(depth, labelled, seed)[row, col]
        te = np.flatnonzero(rc == ROLE_TEST)
        pool = np.flatnonzero(rc == ROLE_TRAIN)
        coords = np.column_stack([row[pool], col[pool]]).astype("float64")
        tree = cKDTree(coords)
        for n in N_LIST:
            vals = {}
            for k in range(DRAWS):
                r = np.random.default_rng(1000 * seed + k + n)
                idx = track_sample(pool, tree, coords, n, r)
                spread.setdefault(str(n), []).append(float(np.ptp(row[idx]) + np.ptp(col[idx])))
                for p in PR:
                    b = np.mean(y[idx] - p[idx])
                    vals.setdefault("transfer ridge + bias", []).append(rmse(p[te] + b, y[te]))
                    A = np.column_stack([p[idx], np.ones(len(idx))])
                    (a1, a0), *_ = np.linalg.lstsq(A, y[idx], rcond=None)
                    vals.setdefault("transfer ridge + affine", []).append(rmse(a1 * p[te] + a0, y[te]))
                    loc = make_ridge(1.0).fit(X[idx], y[idx] - p[idx])
                    vals.setdefault("transfer ridge + local residual ridge", []).append(
                        rmse(p[te] + loc.predict(X[te]), y[te]))
                scratch = make_ridge(0.01).fit(X[idx], y[idx])
                vals.setdefault("ridge from scratch", []).append(rmse(scratch.predict(X[te]), y[te]))
                if n >= 1000:
                    stop = r.random(len(idx)) < 0.2
                    gbm = lgb.LGBMRegressor(random_state=seed, **LGB_PARAMS)
                    gbm.fit(X[idx[~stop]], y[idx[~stop]], eval_set=[(X[idx[stop]], y[idx[stop]])],
                            callbacks=[lgb.early_stopping(100, verbose=False)])
                    vals.setdefault("LightGBM from scratch", []).append(rmse(gbm.predict(X[te]), y[te]))
            for method, v in vals.items():
                res.setdefault(method, {}).setdefault(str(n), []).append(float(np.mean(v)))
        print(f"Aegean seed {seed} done ({time.time() - t0:.0f} s)", flush=True)

    scattered = json.load(open(RESULTS / "aegean_fewshot.json"))["rmse"]
    print("\ntest RMSE (m), mean over Aegean seeds 0-4; track-like samples (scattered E51 in brackets)")
    print(f"  {'method':40s} " + " ".join(f"{n:>14d}" for n in N_LIST))
    for m in res:
        print(f"  {m:40s} " + " ".join(
            f"{np.mean(res[m][str(n)]):6.0f} ({np.mean(scattered[m][str(n)]):5.0f})" if str(n) in res[m] else f"{'-':>14s}"
            for n in N_LIST))
    claims = {}
    d = np.array(res["ridge from scratch"]["100"]) - np.array(res["transfer ridge + local residual ridge"]["100"])
    claims["T1 transfer + local residual < ridge from scratch (n=100, tracks)"] = {
        "diffs": d.round(1).tolist(), "mean": float(d.mean()), "verdict": verdict(d)}
    print(f"T1 transfer + local residual better than scratch at n=100: gain {d.mean():+.0f} m, per seed "
          + " ".join(f"{x:+.0f}" for x in d) + f" -> {verdict(d).upper()}")
    print("mean extent of a sample (rows + cols, cells): "
          + ", ".join(f"n={n}: {np.mean(v):.0f}" for n, v in spread.items()))
    (RESULTS / "aegean_fewshot_tracks.json").write_text(json.dumps(
        {"rmse": res, "claims": claims, "segment": SEGMENT, "n": N_LIST, "seeds": list(AEG_SEEDS),
         "extent_cells": {n: float(np.mean(v)) for n, v in spread.items()}}, indent=1))
    print("saved results/aegean_fewshot_tracks.json")


if __name__ == "__main__":
    main()
