"""
E72. Why ridge regression from scratch fails on 100 clustered Aegean measurements (eighth external review,
diagnostic, post hoc). Same Aegean seeds 0-4, same three clustered draws per seed and same sampling as
experiments/aegean_fewshot_tracks.py (n = 100, two segments of 50 neighbouring cells); only the ridge penalty
changes. The scattered draws of experiments/aegean_fewshot.py (100 random training cells) are scored the same way
for comparison. Reports per-draw RMSE (mean, median, maximum) and the largest absolute standardised coefficient.

    python -m experiments.review8_aegean_penalty     # -> results/review8_aegean_penalty.json
"""
import json

import numpy as np
from scipy.spatial import cKDTree

from experiments.aegean_fewshot import DRAWS
from experiments.aegean_fewshot_tracks import track_sample
from experiments.aegean_prepare import AEG
from experiments.aegean_transfer import AEG_SEEDS, aegean_roles
from experiments.aegean_transfer import read as aread
from src.dataset import FEATURES
from src.evaluate import RESULTS
from src.split import ROLE_TEST, ROLE_TRAIN
from src.tabular_models import make_ridge

N = 100
ALPHAS = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def main():
    ae = dict(np.load(AEG / "cells.npz"))
    depth = aread(AEG, "depth_480m.tif")
    labelled = (aread(AEG, "validfrac_480m.tif") >= 0.5) & np.isfinite(depth)
    y = ae["depth"].astype("float64")
    X = np.column_stack([ae[f] for f in FEATURES]).astype("float32")
    row, col = ae["row"], ae["col"]
    out = {str(a): {"draws": [], "max_coef": []} for a in ALPHAS}
    scat = {str(a): [] for a in ALPHAS}
    for seed in AEG_SEEDS:
        rc = aegean_roles(depth, labelled, seed)[row, col]
        te = np.flatnonzero(rc == ROLE_TEST)
        pool = np.flatnonzero(rc == ROLE_TRAIN)
        coords = np.column_stack([row[pool], col[pool]]).astype("float64")
        tree = cKDTree(coords)
        for k in range(DRAWS):
            rs = np.random.default_rng(1000 * seed + k + N)
            idx_s = rs.choice(pool, min(N, pool.size), replace=False)
            for a in ALPHAS:
                scat[str(a)].append(rmse(make_ridge(a).fit(X[idx_s], y[idx_s]).predict(X[te]), y[te]))
            r = np.random.default_rng(1000 * seed + k + N)
            idx = track_sample(pool, tree, coords, N, r)
            for a in ALPHAS:
                m = make_ridge(a).fit(X[idx], y[idx])
                out[str(a)]["draws"].append(rmse(m.predict(X[te]), y[te]))
                coef = m[-1].coef_ if hasattr(m, "__getitem__") else m.coef_
                out[str(a)]["max_coef"].append(float(np.max(np.abs(coef))))
        print(f"seed {seed}: " + ", ".join(f"a={a}: {np.mean(out[str(a)]['draws'][-DRAWS:]):.0f}" for a in ALPHAS), flush=True)
    summary, summary_scat = {}, {}
    for a in ALPHAS:
        d = np.array(scat[str(a)])
        ps = d.reshape(len(AEG_SEEDS), DRAWS).mean(1)
        summary_scat[str(a)] = {"mean_of_seed_means": float(ps.mean()), "median_draw": float(np.median(d)),
                                "max_draw": float(d.max())}
        print(f"scattered alpha {a:>7}: mean {ps.mean():8.0f}  median draw {np.median(d):7.0f}  max draw {d.max():9.0f}")
    for a in ALPHAS:
        d = np.array(out[str(a)]["draws"])
        per_seed = d.reshape(len(AEG_SEEDS), DRAWS).mean(1)
        summary[str(a)] = {"mean_of_seed_means": float(per_seed.mean()), "median_draw": float(np.median(d)),
                           "max_draw": float(d.max()), "max_abs_coef_median": float(np.median(out[str(a)]["max_coef"]))}
        print(f"alpha {a:>7}: mean {per_seed.mean():8.0f}  median draw {np.median(d):7.0f}  max draw {d.max():9.0f}  "
              f"median max|coef| {np.median(out[str(a)]['max_coef']):9.0f}")
    (RESULTS / "review8_aegean_penalty.json").write_text(json.dumps({"alphas": ALPHAS, "n": N, "runs": out,
                                                                      "summary": summary, "scattered": scat, "summary_scattered": summary_scat}, indent=1))
    print("saved results/review8_aegean_penalty.json")


if __name__ == "__main__":
    main()
