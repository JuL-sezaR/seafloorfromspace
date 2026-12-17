"""
E51. Few-shot adaptation in the Aegean (plan in docs/report_notes.md 7.41, written before running).

Aegean seeds 0-4, test cells fixed per seed. n local soundings drawn at random from the seed's Aegean TRAINING cells
(n = 10, 100, 1000, 10000, all; three draws, one for "all"). Transfer models are trained once on NW Africa seed 0
(as in experiments/aegean_transfer.py). Methods:
    transfer ridge / LightGBM unchanged
    transfer + bias      mean residual on the n cells
    transfer + affine    least squares a * pred + b on the n cells (n >= 100)
    transfer ridge + local ridge on its residual (alpha 1, fixed in advance; n >= 100)
    ridge from scratch on the n cells (alpha 0.01; n >= 100)
    LightGBM from scratch (n >= 1000; early stopping on Aegean validation cells)
Random cells are an optimistic, scattered sample (S4).

Revised 17 Dec after an external review (before the results were looked at again): (i) LightGBM from scratch
now does early stopping on a random 20% of its own n cells, so every method uses exactly n Aegean labels (the
first run used extra Aegean validation cells); (ii) transfer models come from NW Africa seeds 0-4 (first run:
seed 0 only), and transfer results are averaged over them. Seed-0-only transfer numbers are saved as well.

    python -m experiments.aegean_fewshot     # -> results/aegean_fewshot.json
"""
import json
import time
import warnings

import lightgbm as lgb
import numpy as np

from experiments.aegean_prepare import AEG
from experiments.aegean_transfer import AEG_SEEDS, aegean_roles, fit_tabular
from experiments.aegean_transfer import read as aread
from src.dataset import FEATURES, load_cells
from src.evaluate import RESULTS
from src.split import ROLE_TEST, ROLE_TRAIN, ROLE_VAL
from src.split import load_roles as nwa_roles
from src.tabular_models import LGB_PARAMS, TRAIN_SAMPLE, VAL_SAMPLE, make_ridge, sample

N_LIST = [10, 100, 1000, 10000, "all"]
NW_SEEDS = range(5)
DRAWS = 3


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def verdict(d):  # d > 0: the claim holds in that seed (5 seeds)
    wins = int((d > 0).sum())
    if wins == d.size:
        return "confirmed"
    if wins >= d.size - 1 and d.mean() > d.std(ddof=1):
        return "supported"
    return "not confirmed"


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
    PG = [m[1].predict(X) for m in transfer]

    res = {}  # method -> n -> list over seeds of (mean over draws) rmse
    def add(method, n, seed_vals):
        res.setdefault(method, {}).setdefault(str(n), []).append(float(np.mean(seed_vals)))

    for seed in AEG_SEEDS:
        t0 = time.time()
        rc = aegean_roles(depth, labelled, seed)[row, col]
        te = np.flatnonzero(rc == ROLE_TEST)
        pool = np.flatnonzero(rc == ROLE_TRAIN)
        add("transfer ridge", 0, [rmse(pr[te], y[te]) for pr in PR])
        add("transfer LightGBM", 0, [rmse(pg[te], y[te]) for pg in PG])
        add("transfer ridge (NW seed 0 only)", 0, [rmse(PR[0][te], y[te])])
        for n in N_LIST:
            draws = 1 if n == "all" else DRAWS
            vals = {}
            for k in range(draws):
                r = np.random.default_rng(1000 * seed + k + (0 if n == "all" else n))
                idx = sample(pool, TRAIN_SAMPLE, r) if n == "all" else r.choice(pool, min(n, pool.size), replace=False)
                for name, P in (("ridge", PR), ("LightGBM", PG)):
                    for p in P:  # every NW Africa training split
                        b = np.mean(y[idx] - p[idx])
                        vals.setdefault(f"transfer {name} + bias", []).append(rmse(p[te] + b, y[te]))
                        if len(idx) >= 100:
                            A = np.column_stack([p[idx], np.ones(len(idx))])
                            (a1, a0), *_ = np.linalg.lstsq(A, y[idx], rcond=None)
                            vals.setdefault(f"transfer {name} + affine", []).append(rmse(a1 * p[te] + a0, y[te]))
                if len(idx) >= 100:
                    for pr in PR:
                        loc = make_ridge(1.0).fit(X[idx], y[idx] - pr[idx])
                        vals.setdefault("transfer ridge + local residual ridge", []).append(
                            rmse(pr[te] + loc.predict(X[te]), y[te]))
                    scratch = make_ridge(0.01).fit(X[idx], y[idx])
                    vals.setdefault("ridge from scratch", []).append(rmse(scratch.predict(X[te]), y[te]))
                if len(idx) >= 1000:
                    stop = r.random(len(idx)) < 0.2  # early stopping on 20% of the same n cells
                    gbm = lgb.LGBMRegressor(random_state=seed, **LGB_PARAMS)
                    gbm.fit(X[idx[~stop]], y[idx[~stop]], eval_set=[(X[idx[stop]], y[idx[stop]])],
                            callbacks=[lgb.early_stopping(100, verbose=False)])
                    vals.setdefault("LightGBM from scratch", []).append(rmse(gbm.predict(X[te]), y[te]))
            for method, v in vals.items():
                add(method, n, v)
        print(f"Aegean seed {seed} done ({time.time() - t0:.0f} s)", flush=True)

    methods = list(res)
    cols = ["0"] + [str(n) for n in N_LIST]
    print("\ntest RMSE (m), mean over Aegean seeds 0-4 (each seed: mean over draws); columns = n local soundings")
    print(f"  {'method':40s} " + " ".join(f"{c:>7s}" for c in cols))
    for m in methods:
        print(f"  {m:40s} " + " ".join(f"{np.mean(res[m][c]):7.0f}" if c in res[m] else f"{'—':>7s}" for c in cols))

    claims = {}
    a1 = np.array(res["transfer ridge"]["0"]) - np.array(res["transfer ridge + bias"]["100"])
    a2 = np.array(res["ridge from scratch"]["100"]) - np.array(res["transfer ridge + bias"]["100"])
    for name, d in (("A1 transfer ridge + bias < transfer ridge (n=100)", a1),
                    ("A2 transfer ridge + bias < ridge from scratch (n=100)", a2)):
        claims[name] = {"diffs": d.round(1).tolist(), "mean": float(d.mean()), "verdict": verdict(d)}
        print(f"{name}: gain {d.mean():+.0f} m, per seed {' '.join(f'{x:+.0f}' for x in d)} -> {verdict(d).upper()}")
    (RESULTS / "aegean_fewshot.json").write_text(json.dumps({"rmse": res, "claims": claims, "n": cols,
                                                             "seeds": list(AEG_SEEDS)}, indent=1))
    print("saved results/aegean_fewshot.json")


if __name__ == "__main__":
    main()
