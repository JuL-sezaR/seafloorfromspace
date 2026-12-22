"""
Review 29 (post hoc). Penalty of the local Aegean ridge models chosen WITHOUT test cells.

experiments/review8_aegean_penalty.py compared six penalties on the test cells, so its best values (522 m for 100
random cells, 1,151 m for 100 cells in two patches) are too optimistic. Here the penalty is chosen from the same six
values by cross-validation on the n local cells alone. Random cells: five random folds. Patches: all cells of a patch
stay in the same fold (one patch at a time for n = 100, five folds of patches for larger n), because the cells of a
patch are almost copies of each other. The chosen model is then fitted to all n cells and scored on the test cells.
The residual fit on top of the transferred ridge model gets the same treatment, so both sides are tuned in the same way.

Same seeds, draws and samples as experiments/aegean_fewshot.py and aegean_fewshot_tracks.py; with the fixed penalties
(0.01 for local ridge, 1 for the residual fit) the script must reproduce their results.

    python -m experiments.review29_local_penalty_cv     # -> results/review29_local_penalty_cv.json
"""
import json
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.spatial import cKDTree

from experiments.aegean_fewshot import DRAWS, NW_SEEDS, rmse
from experiments.aegean_fewshot_tracks import SEGMENT, track_sample
from experiments.aegean_prepare import AEG
from experiments.aegean_transfer import AEG_SEEDS, aegean_roles
from experiments.aegean_transfer import read as aread
from experiments.review8_aegean_penalty import ALPHAS
from src.dataset import FEATURES, load_cells
from src.evaluate import RESULTS
from src.split import ROLE_TEST, ROLE_TRAIN
from src.split import load_roles as nwa_roles
from src.tabular_models import TRAIN_SAMPLE, make_ridge, sample

N_LIST = [100, 1000, 10000]
FOLDS = 5
KEYS = ("local, fixed", "local, chosen", "residual fit, fixed", "residual fit, chosen")


def patch_ids(pool, tree, coords, n, rng):
    """track_sample again with the same random numbers, but also returning the patch of every cell (a patch that
    overlaps an earlier one adds fewer than SEGMENT cells, so the patches cannot be read from the order alone)"""
    chosen, patch, seen, k = [], [], set(), 0
    while len(chosen) < n:
        _, nb = tree.query(coords[rng.integers(pool.size)], k=SEGMENT)
        for j in np.atleast_1d(nb):
            if j not in seen and len(chosen) < n:
                seen.add(j)
                chosen.append(pool[j])
                patch.append(k)
        k += 1
    return np.array(chosen), np.unique(patch, return_inverse=True)[1]


def folds_of(unit, rng):
    """fold number of every local cell; cells of the same unit (a single cell or a patch) are never divided"""
    m = int(unit.max()) + 1
    return (rng.permutation(m) % min(FOLDS, m))[unit]


def choose(X, t, fold):
    """penalty with the lowest cross-validated RMSE on the local cells"""
    score = {}
    for a in ALPHAS:
        sse = 0.0
        for f in np.unique(fold):
            out = fold == f
            sse += float(((make_ridge(a).fit(X[~out], t[~out]).predict(X[out]) - t[out]) ** 2).sum())
        score[a] = (sse / t.size) ** 0.5
    return min(score, key=score.get)


def one_split(args):
    """all draws of one Aegean split -> RMSE per draw and chosen penalties"""
    warnings.filterwarnings("ignore")
    seed, X, y, row, col, PR, depth, labelled = args
    res = {lay: {str(n): {} for n in N_LIST} for lay in ("random", "patches")}
    picked = {lay: {str(n): {"local": [], "residual fit": []} for n in N_LIST} for lay in ("random", "patches")}
    rc = aegean_roles(depth, labelled, seed)[row, col]
    te, pool = np.flatnonzero(rc == ROLE_TEST), np.flatnonzero(rc == ROLE_TRAIN)
    coords = np.column_stack([row[pool], col[pool]]).astype("float64")
    tree = cKDTree(coords)
    for lay in res:
        for n in N_LIST:
            v = {q: [] for q in KEYS}
            for k in range(DRAWS):
                r = np.random.default_rng(1000 * seed + k + n)
                if lay == "random":
                    idx = r.choice(pool, min(n, pool.size), replace=False)
                    unit = np.arange(idx.size)
                else:
                    idx, unit = patch_ids(pool, tree, coords, n, r)
                    assert np.array_equal(idx, track_sample(pool, tree, coords, n, np.random.default_rng(1000 * seed + k + n)))
                fold = folds_of(unit, np.random.default_rng(k))
                v["local, fixed"].append(rmse(make_ridge(0.01).fit(X[idx], y[idx]).predict(X[te]), y[te]))
                a = choose(X[idx], y[idx], fold)
                picked[lay][str(n)]["local"].append(a)
                v["local, chosen"].append(rmse(make_ridge(a).fit(X[idx], y[idx]).predict(X[te]), y[te]))
                fx, ch = [], []
                for p in PR:
                    e = y[idx] - p[idx]
                    fx.append(rmse(p[te] + make_ridge(1.0).fit(X[idx], e).predict(X[te]), y[te]))
                    a = choose(X[idx], e, fold)
                    picked[lay][str(n)]["residual fit"].append(a)
                    ch.append(rmse(p[te] + make_ridge(a).fit(X[idx], e).predict(X[te]), y[te]))
                v["residual fit, fixed"].append(float(np.mean(fx)))
                v["residual fit, chosen"].append(float(np.mean(ch)))
            for q in KEYS:
                res[lay][str(n)][q] = v[q]
    return res, picked


def main():
    t0 = time.time()
    nw = load_cells()
    Xnw = np.column_stack([nw[f] for f in FEATURES]).astype("float32")
    ynw = nw["depth"].astype("float64")
    ae = dict(np.load(AEG / "cells.npz"))
    X = np.column_stack([ae[f] for f in FEATURES]).astype("float32")
    y, row, col = ae["depth"].astype("float64"), ae["row"], ae["col"]
    PR = []
    for s in NW_SEEDS:
        role = nwa_roles(s)[nw["row"], nw["col"]]
        tr = sample(np.flatnonzero(role == ROLE_TRAIN), TRAIN_SAMPLE, np.random.default_rng(s))
        PR.append(make_ridge(0.01).fit(Xnw[tr], ynw[tr]).predict(X))
    depth = aread(AEG, "depth_480m.tif")
    labelled = (aread(AEG, "validfrac_480m.tif") >= 0.5) & np.isfinite(depth)

    res = {lay: {str(n): {k: [] for k in KEYS} for n in N_LIST} for lay in ("random", "patches")}
    draws = {lay: {str(n): {k: [] for k in KEYS} for n in N_LIST} for lay in ("random", "patches")}
    picked = {lay: {str(n): {"local": [], "residual fit": []} for n in N_LIST} for lay in ("random", "patches")}
    with ProcessPoolExecutor(max_workers=5) as ex:
        parts = list(ex.map(one_split, [(s, X, y, row, col, PR, depth, labelled) for s in AEG_SEEDS]))
    for r_, p_ in parts:
        for lay in res:
            for n in map(str, N_LIST):
                for q in KEYS:
                    res[lay][n][q].append(float(np.mean(r_[lay][n][q])))
                    draws[lay][n][q] += r_[lay][n][q]
                for g in ("local", "residual fit"):
                    picked[lay][n][g] += p_[lay][n][g]
    print(f"five splits done ({time.time() - t0:.0f} s)", flush=True)

    saved = {"random": json.loads((RESULTS / "aegean_fewshot.json").read_text())["rmse"],
             "patches": json.loads((RESULTS / "aegean_fewshot_tracks.json").read_text())["rmse"]}
    check = max(abs(np.array(res[lay][str(n)][q]) - np.array(saved[lay][m][str(n)])).max() for lay in res for n in N_LIST
                for q, m in (("local, fixed", "ridge from scratch"),
                             ("residual fit, fixed", "transfer ridge + local residual ridge")))
    summary = {}
    for lay in res:
        for n in map(str, N_LIST):
            s = {q: {"mean": float(np.mean(res[lay][n][q])), "median_draw": float(np.median(draws[lay][n][q])),
                     "max_draw": float(np.max(draws[lay][n][q]))} for q in KEYS}
            affine = np.array(saved[lay]["transfer ridge + affine"][n])
            loc, rfit = np.array(res[lay][n]["local, chosen"]), np.array(res[lay][n]["residual fit, chosen"])
            s["scale and offset"] = float(affine.mean())
            s["local, chosen, better than scale and offset in"] = int((loc < affine).sum())
            s["local, chosen, better than residual fit, chosen in"] = int((loc < rfit).sum())
            for g in ("local", "residual fit"):
                u, c = np.unique(picked[lay][n][g], return_counts=True)
                s[f"penalties, {g}"] = {str(a): int(b) for a, b in zip(u, c)}
            summary.setdefault(lay, {})[n] = s
            print(f"\n{lay}, n = {n}: " + ", ".join(f"{q} {s[q]['mean']:.0f} (median {s[q]['median_draw']:.0f}, max "
                                                    f"{s[q]['max_draw']:.0f})" for q in KEYS))
            print(f"   scale and offset {s['scale and offset']:.0f}; local with chosen penalty better than it in "
                  f"{s['local, chosen, better than scale and offset in']}/5, than the residual fit in "
                  f"{s['local, chosen, better than residual fit, chosen in']}/5")
            print("   chosen penalties: local", s["penalties, local"], "| residual fit", s["penalties, residual fit"])
    print(f"\nlargest difference to the saved results at the fixed penalties: {check:.4f} m")
    (RESULTS / "review29_local_penalty_cv.json").write_text(json.dumps(
        {"alphas": ALPHAS, "folds": FOLDS, "n": N_LIST, "seeds": list(AEG_SEEDS), "per_seed": res, "per_draw": draws,
         "picked": picked, "summary": summary, "max_abs_diff_to_saved_m": float(check)}, indent=1))
    print("saved results/review29_local_penalty_cv.json")


if __name__ == "__main__":
    main()
