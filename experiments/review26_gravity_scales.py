"""
Review 26 (post hoc, 22 Dec 2026). Which part of gravity adds to geology, and can geology serve as the regional depth?

A reviewer noted that "gravity shows the local features, geology the regional depth" is not shown directly: gravity alone
has 1,030 m, geology alone 635 m and both together 328 m, which could also be an interaction. Two tests:

1. Geology plus only the short or only the long wavelengths of gravity. Free-air gravity g is split with a Gaussian filter:
       long = G_sigma(g),  short = g - G_sigma(g),  sigma = 50 km (half response at 267 km, about one tile) or 20 km (107 km).
2. The classical formula depth = T + a + k * g_bp with T from geology instead of ships:
       T = ridge regression on sediment thickness, crustal age and distance to the coast (training cells only).
   src/linear_baseline.py already tried a T from the standard cooling curve of oceanic crust and sediment (697 m against 653 m on
   seeds 0-4). Here all three geological inputs are used and the relation is learned; review28_regional_map.py shows what makes the difference.

Reading fixed before running. The statement holds if, for ridge regression on the development seeds,
   (a) geology + short gravity recovers more than half of the gain that all gravity inputs add to geology,
   (b) geology + long gravity recovers less than half of it, and
   (c) geology + short gravity beats geology + long gravity in at least 8 of 10 seeds.
All results are reported whatever the outcome. Protocol of experiments/coords_baseline.py (same samples, alpha 0.01).

    python -m experiments.review26_gravity_scales            # ridge and classical, seeds 0-14
    python -m experiments.review26_gravity_scales --lgbm     # also LightGBM on seeds 0-9 for the main sets
"""
import json
import sys
import time

import lightgbm as lgb
import numpy as np

from src.dataset import FEATURES, load_cells
from src.evaluate import RESULTS
from src.split import ROLE_TEST, ROLE_TRAIN, ROLE_VAL, load_roles
from src.tabular_models import LGB_PARAMS, TRAIN_SAMPLE, VAL_SAMPLE, make_ridge, sample

GEO = ["dist_coast", "sed", "age"]
GRAV = [f for f in FEATURES if f not in GEO]
OUT = RESULTS / "review26_gravity_scales.json"


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def main():
    cells = load_cells()
    row, col = cells["row"], cells["col"]
    y = cells["depth"].astype("float64")
    V = {f: cells[f].astype("float32") for f in FEATURES}
    del cells
    for s in (20, 50):
        V[f"short{s}"] = V["grav"] - V[f"grav_s{s}"]
        V[f"long{s}"] = V[f"grav_s{s}"]
    sets = {"geology": GEO, "geology + all gravity": GRAV + GEO, "geology + g": GEO + ["grav"], "geology + g filtered 15-160 km": GEO + ["grav_bp"],
            "geology + long (50 km)": GEO + ["long50"], "geology + short (50 km)": GEO + ["short50"],
            "geology + long (20 km)": GEO + ["long20"], "geology + short (20 km)": GEO + ["short20"],
            "geology + short (50 km) and gradient": GEO + ["short50", "vgg"], "short (50 km)": ["short50"], "long (50 km)": ["long50"]}
    out = json.loads(OUT.read_text()) if OUT.exists() else {}
    do_lgbm = "--lgbm" in sys.argv
    if do_lgbm:
        keys = ["geology", "geology + all gravity", "geology + long (50 km)", "geology + short (50 km)"]
        res = {k: [] for k in keys}
        for seed in range(10):
            t0 = time.time()
            role = load_roles(seed)[row, col]
            rng = np.random.default_rng(seed)
            tr = sample(np.flatnonzero(role == ROLE_TRAIN), TRAIN_SAMPLE, rng)
            va = sample(np.flatnonzero(role == ROLE_VAL), VAL_SAMPLE, rng)
            te = np.flatnonzero(role == ROLE_TEST)
            for k in keys:
                X = lambda i: np.column_stack([V[f][i] for f in sets[k]])
                m = lgb.LGBMRegressor(random_state=seed, **LGB_PARAMS)
                m.fit(X(tr), y[tr], eval_set=[(X(va), y[va])], callbacks=[lgb.early_stopping(100, verbose=False)])
                res[k].append(rmse(m.predict(X(te)), y[te]))
            print(f"seed {seed}: " + " | ".join(f"{k} {res[k][-1]:.0f}" for k in keys) + f" ({time.time() - t0:.0f} s)", flush=True)
        out["lgbm"] = res
        for k in keys:
            print(f"LightGBM {k:28s} {np.mean(res[k]):6.0f} +/- {np.std(res[k], ddof=1):4.0f}")
    else:
        res = {k: [] for k in sets}
        res["T from geology"], res["T from geology + k g"] = [], []
        for seed in range(15):
            role = load_roles(seed)[row, col]
            rng = np.random.default_rng(seed)
            tr = sample(np.flatnonzero(role == ROLE_TRAIN), TRAIN_SAMPLE, rng)
            te = np.flatnonzero(role == ROLE_TEST)
            for k, f in sets.items():
                m = make_ridge(0.01).fit(np.column_stack([V[x][tr] for x in f]), y[tr])
                p = m.predict(np.column_stack([V[x][te] for x in f]))
                res[k].append(rmse(p, y[te]))
                if k == "geology":                                          # classical formula on top of the learned regional depth
                    r = y[tr] - m.predict(np.column_stack([V[x][tr] for x in f]))
                    A = np.column_stack([np.ones(tr.size), V["grav_bp"][tr]])
                    c = np.linalg.lstsq(A, r, rcond=None)[0]
                    res["T from geology"].append(rmse(p, y[te]))
                    res["T from geology + k g"].append(rmse(p + c[0] + c[1] * V["grav_bp"][te], y[te]))
            print(f"seed {seed}: " + " | ".join(f"{k} {res[k][-1]:.0f}" for k in ("geology", "geology + long (50 km)", "geology + short (50 km)", "geology + all gravity", "T from geology + k g")), flush=True)
        out["ridge"] = res
        d = {k: np.array(v) for k, v in res.items()}
        for name, s in (("development", slice(0, 10)), ("holdout", slice(10, 15))):
            full = d["geology"][s].mean() - d["geology + all gravity"][s].mean()
            print(f"\n{name}: gain of all gravity over geology {full:.0f} m")
            for k in d:
                print(f"  {k:38s} {d[k][s].mean():6.0f} +/- {d[k][s].std(ddof=1):4.0f}   share of the gain {(d['geology'][s].mean() - d[k][s].mean()) / full:5.0%}")
            print("  short beats long in", int((d["geology + short (50 km)"][s] < d["geology + long (50 km)"][s]).sum()), "(50 km),",
                  int((d["geology + short (20 km)"][s] < d["geology + long (20 km)"][s]).sum()), "(20 km)")
    OUT.write_text(json.dumps(out, indent=1))
    print("saved", OUT.name)


if __name__ == "__main__":
    main()
