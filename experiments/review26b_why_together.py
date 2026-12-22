"""
Review 26b (post hoc, 22 Dec 2026). Why do gravity and geology need each other?

experiments/review26_gravity_scales.py contradicted our explanation: added to geology, the LONG wavelengths of gravity bring most
of the gain (64% against 26% for the short ones, ridge regression). This script looks for the reason. Ridge regression only.

    prepare   cell values to a temporary folder (TMP26), so that the two parts can run at the same time
    tiles     (a) correlation of gravity with depth, and with the part of depth that geology does not explain (residual of ridge
                  regression on geology, all labelled cells), between tile means and within tiles; tiles and rule of review24;
              (b) test error of each input set split into the tile means and the rest (seeds 0-9)
    checks    (c) the same input sets on the three latitude bands; (d) geology plus a synthetic long-wavelength gravity map with the same
                  spectrum and random phases (review4_surrogate_geology.surrogate), 3 realisations, seeds 0-9
    lgbm      (e) LightGBM on geology plus long or short wavelengths, seeds a to b-1 or the bands (a = "bands"); samples and settings of
                  review26_gravity_scales.py; "lgbm merge" writes results/review26b_lgbm.json
    swell     (f) mean residual of ridge regression on geology and mean long-wavelength gravity in the tiles around the Cape Verde Islands
                  (14-20N, 26-20W), and the correlation of (a) without the wider area (12-20N, 28-18W)

    TMP26=<folder> python -m experiments.review26b_why_together prepare | tiles | checks | lgbm <a> <b> | lgbm bands | lgbm merge | swell
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

from src.evaluate import RESULTS
from src.split import ROLE_TEST, ROLE_TRAIN, load_labels, load_roles
from src.tabular_models import TRAIN_SAMPLE, make_ridge, sample

TMP = Path(os.environ["TMP26"])
GEO = ["dist_coast", "sed", "age"]
KEEP = GEO + ["grav", "grav_bp", "grav_s5", "grav_s20", "grav_s50", "grav_dx", "grav_dy", "vgg", "vgg_s20"]


def rmse(e):
    return float(np.sqrt(np.mean(np.square(e))))


def save(key, value):
    p = RESULTS / f"review26b_{key}.json"
    p.write_text(json.dumps(value, indent=1))
    print("saved", p.name)


def sets():
    grav = [f for f in KEEP if f not in GEO]
    return {"geology": GEO, "geology + long": GEO + ["long"], "geology + short": GEO + ["short"], "all": grav + GEO, "gravity": grav}


def load():
    V = {f: np.load(TMP / f"{f}.npy", mmap_mode="r") for f in KEEP + ["row", "col", "y", "lon", "lat"]}
    V["long"] = np.asarray(V["grav_s50"])
    V["short"] = np.asarray(V["grav"]) - V["long"]
    return V


def fit(V, names, tr, te, y):
    X = lambda i: np.column_stack([V[f][i] for f in names])
    return make_ridge(0.01).fit(X(tr), y[tr]).predict(X(te))


def tiles(V):
    y = np.asarray(V["y"], dtype="float64")
    lon, lat = np.asarray(V["lon"], dtype="float64"), np.asarray(V["lat"], dtype="float64")
    tile = (np.floor((lat - 8) / 2) * 1000 + np.floor((lon + 40) / 2)).astype(int)
    ids, inv, n = np.unique(tile, return_inverse=True, return_counts=True)
    big = n >= 2000
    all_i = np.arange(y.size)
    tr = sample(all_i, TRAIN_SAMPLE, np.random.default_rng(0))
    res = y - fit(V, GEO, tr, all_i, y)
    out = {"tiles": int(big.sum()), "correlation": {}, "error": {}}
    m = lambda v: np.bincount(inv, v, minlength=ids.size) / n
    ins = big[inv]
    for k in ("grav", "long", "short", "grav_bp", "vgg"):
        v = np.asarray(V[k], dtype="float64")
        mv = m(v)
        for name, t in (("depth", y), ("depth left by geology", res)):
            mt = m(t)
            out["correlation"][f"{k} | {name}"] = {"between tile means": float(np.corrcoef(mv[big], mt[big])[0, 1]),
                                                  "within tiles": float(np.corrcoef(v[ins] - mv[inv[ins]], t[ins] - mt[inv[ins]])[0, 1])}
            print(f"{k:8s} with {name:22s} between {out['correlation'][f'{k} | {name}']['between tile means']:+.2f}  within {out['correlation'][f'{k} | {name}']['within tiles']:+.2f}", flush=True)
    E = {k: {"total": [], "tile means": [], "inside tiles": []} for k in sets()}
    row, col = np.asarray(V["row"]), np.asarray(V["col"])
    for seed in range(10):
        role = load_roles(seed)[row, col]
        tr = sample(np.flatnonzero(role == ROLE_TRAIN), TRAIN_SAMPLE, np.random.default_rng(seed))
        te = np.flatnonzero(role == ROLE_TEST)
        _, ti, tn = np.unique(tile[te], return_inverse=True, return_counts=True)
        for k, f in sets().items():
            e = fit(V, f, tr, te, y) - y[te]
            mean = np.bincount(ti, e) / tn
            E[k]["total"].append(rmse(e)); E[k]["tile means"].append(rmse(mean[ti])); E[k]["inside tiles"].append(rmse(e - mean[ti]))
    out["error"] = E
    print("\nRMSE (m), mean over seeds 0-9: total | tile means | inside tiles")
    for k, v in E.items():
        print(f"  {k:16s} " + " | ".join(f"{np.mean(v[a]):5.0f}" for a in v))
    save("tiles", out)


def checks(V):
    from experiments.leave_region_out import FOLDS, band_roles
    from experiments.review4_surrogate_geology import surrogate
    from src.features import gaussian_lowpass_km
    from src.linear_baseline import read
    y = np.asarray(V["y"], dtype="float64")
    row, col = np.asarray(V["row"]), np.asarray(V["col"])
    depth, labelled, t = load_labels()
    out = {"bands": {k: [] for k in sets()}, "synthetic long gravity": []}
    for s, b in enumerate(FOLDS.values()):
        role = band_roles(depth, labelled, t, b, seed=s)[row, col]
        tr = sample(np.flatnonzero(role == ROLE_TRAIN), TRAIN_SAMPLE, np.random.default_rng(s))
        te = np.flatnonzero(role == ROLE_TEST)
        for k, f in sets().items():
            out["bands"][k].append(rmse(fit(V, f, tr, te, y) - y[te]))
    print("bands:", {k: [round(x) for x in v] + [round(float(np.mean(v)))] for k, v in out["bands"].items()}, flush=True)
    lats = t.f + t.e * (np.arange(depth.shape[0]) + 0.5)
    g = gaussian_lowpass_km(read("grav_480m.tif"), 50.0, lats, abs(t.e), t.a)
    print("grid against stored input, largest difference (mGal):", round(float(np.nanmax(np.abs(g[row, col] - V["long"]))), 3), flush=True)
    for r in range(3):
        V["fake"] = surrogate(g, np.random.default_rng(2000 + r))[row, col]
        one = []
        for seed in range(10):
            role = load_roles(seed)[row, col]
            tr = sample(np.flatnonzero(role == ROLE_TRAIN), TRAIN_SAMPLE, np.random.default_rng(seed))
            te = np.flatnonzero(role == ROLE_TEST)
            one.append(rmse(fit(V, GEO + ["fake"], tr, te, y) - y[te]))
        out["synthetic long gravity"].append(one)
        print(f"realisation {r}: {np.mean(one):.0f} m", flush=True)
    save("checks", out)


def swell(V):
    y = np.asarray(V["y"], dtype="float64")
    lon, lat = np.asarray(V["lon"], dtype="float64"), np.asarray(V["lat"], dtype="float64")
    tile = (np.floor((lat - 8) / 2) * 1000 + np.floor((lon + 40) / 2)).astype(int)
    ids, inv, n = np.unique(tile, return_inverse=True, return_counts=True)
    all_i = np.arange(y.size)
    res = y - fit(V, GEO, sample(all_i, TRAIN_SAMPLE, np.random.default_rng(0)), all_i, y)
    m = lambda v: np.bincount(inv, v, minlength=ids.size) / n
    left, long_g, grav = m(res), m(np.asarray(V["long"], dtype="float64")), m(np.asarray(V["grav"], dtype="float64"))
    south, west = 8 + 2 * (ids // 1000), -40 + 2 * (ids % 1000)
    box = lambda s0, n0, w0, e0: (n >= 2000) & (south >= s0) & (south + 2 <= n0) & (west >= w0) & (west + 2 <= e0)
    a, wide, big = box(14, 20, -26, -20), box(12, 20, -28, -18), n >= 2000
    out = {"tiles": int(a.sum()), "depth minus geology (m)": left[a].tolist(), "mean depth minus geology (m)": float(left[a].mean()),
           "mean long gravity (mGal)": float(long_g[a].mean()), "mean long gravity, other tiles (mGal)": float(long_g[big & ~a].mean()),
           "correlation of gravity with depth left by geology, all tiles": float(np.corrcoef(grav[big], left[big])[0, 1]),
           "the same without 12-20N, 28-18W": float(np.corrcoef(grav[big & ~wide], left[big & ~wide])[0, 1])}
    print(json.dumps(out, indent=1))
    save("swell", out)


def merge_lgbm():
    d = {k: {} for k in ("geology + long", "geology + short")}
    for part in ("0_5", "5_10"):
        for k, v in json.loads((TMP / f"r26b_lgbm_{part}.json").read_text()).items():
            d[k].update(v)
    b = json.loads((TMP / "r26b_lgbm_bands.json").read_text())
    save("lgbm", {"tiles": {k: [v[str(s)] for s in range(10)] for k, v in d.items()}, "bands": {k: [v[str(s)] for s in range(3)] for k, v in b.items()}})


def lgbm(V, args):
    import lightgbm as lgb
    from src.split import ROLE_VAL
    from src.tabular_models import LGB_PARAMS, VAL_SAMPLE
    y = np.asarray(V["y"], dtype="float64")
    row, col = np.asarray(V["row"]), np.asarray(V["col"])
    if args[0] == "bands":
        from experiments.leave_region_out import FOLDS, band_roles
        depth, labelled, t = load_labels()
        jobs = [(s, band_roles(depth, labelled, t, b, seed=s)[row, col]) for s, b in enumerate(FOLDS.values())]
    else:
        jobs = [(s, None) for s in range(int(args[0]), int(args[1]))]
    res = {k: {} for k in ("geology + long", "geology + short")}
    for seed, role in jobs:
        role = load_roles(seed)[row, col] if role is None else role
        rng = np.random.default_rng(seed)
        tr = sample(np.flatnonzero(role == ROLE_TRAIN), TRAIN_SAMPLE, rng)
        va = sample(np.flatnonzero(role == ROLE_VAL), VAL_SAMPLE, rng)
        te = np.flatnonzero(role == ROLE_TEST)
        for k in res:
            X = lambda i: np.column_stack([V[f][i] for f in sets()[k]])
            m = lgb.LGBMRegressor(random_state=seed, **{**LGB_PARAMS, "n_jobs": int(os.environ.get("JOBS", 4))})
            m.fit(X(tr), y[tr], eval_set=[(X(va), y[va])], callbacks=[lgb.early_stopping(100, verbose=False)])
            res[k][str(seed)] = rmse(m.predict(X(te)) - y[te])
        print(args[0], seed, {k: round(v[str(seed)]) for k, v in res.items()}, flush=True)
    (TMP / f"r26b_lgbm_{'_'.join(args)}.json").write_text(json.dumps(res))


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        from src.dataset import load_cells
        c = load_cells()
        TMP.mkdir(parents=True, exist_ok=True)
        for f in KEEP + ["lon", "lat"]:
            np.save(TMP / f"{f}.npy", c[f].astype("float32"))
        np.save(TMP / "row.npy", c["row"]); np.save(TMP / "col.npy", c["col"]); np.save(TMP / "y.npy", c["depth"].astype("float32"))
        print("cells", c["depth"].size)
    elif sys.argv[1:3] == ["lgbm", "merge"]:
        merge_lgbm()
    elif sys.argv[1] == "lgbm":
        lgbm(load(), sys.argv[2:])
    else:
        {"tiles": tiles, "checks": checks, "swell": swell}[sys.argv[1]](load())
