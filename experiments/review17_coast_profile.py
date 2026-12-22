"""
Review 17 (post hoc, 21 Dec 2026). Does geology stand in for the geometry of the margin?

A reviewer noted that phase-randomised maps (review 4) also destroy structure parallel to the coast, so they do not
rule out that sediment and age only tell the model how far down the margin a cell lies. Here sediment and age are
replaced by maps that keep this structure and nothing else:
  profile       mean sediment / age of all sea cells at the same distance to the coast (5 km bins)
  profile_lat   the same, but the profile changes smoothly along the margin (Gaussian in latitude, sigma 2 degrees)
Both variants also get the real distance to the coast. Missing ages are left out of the means, so the replaced age
has no missing values. Further rows: gravity + gradient (grav), + distance to the coast (coast), + the departure of
real sediment and age from profile_lat, without distance to the coast (departure), and all inputs (all).
Ridge (alpha 0.01) and LightGBM (LGB_PARAMS), usual samples, seeds 0-9.

Reading fixed before running. Share = (grav - variant) / (grav - all), on mean RMSE.
  * all better than profile_lat in 10/10 seeds and share < 0.5: geology carries much more than margin geometry.
  * share >= 0.5: a large part of the gain may come from margin geometry; the claims in the report are softened.
  * otherwise: report as undecided.

    python -m experiments.review17_coast_profile ridge   # -> results/review17_coast_profile_ridge.json
    python -m experiments.review17_coast_profile lgbm    # -> results/review17_coast_profile_lgbm.json
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import lightgbm as lgb
import numpy as np
import rasterio
from scipy.ndimage import gaussian_filter1d

from src.dataset import FEATURES, load_cells
from src.evaluate import RESULTS
from src.split import CONFIRM_SEEDS, ROLE_TEST, ROLE_TRAIN, ROLE_VAL, SEEDS, load_roles
from src.tabular_models import LGB_PARAMS, TRAIN_SAMPLE, VAL_SAMPLE, make_ridge, sample

GEO = ["sed", "age", "dist_coast"]
GRAV = [f for f in FEATURES if f not in GEO]
BIN_KM, BIN_LAT, SIGMA_LAT = 5.0, 0.25, 2.0
VARIANTS = ["grav", "coast", "profile", "profile_lat", "departure", "all"]


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def read(name):
    with rasterio.open(f"data/{name}") as src:
        return src.read(1).astype("float64"), src.transform, src.crs


def profiles(cells):
    """Profile maps of sediment and age at the labelled cells, from all sea cells of the grid."""
    dist, tr, crs = read("dist_coast_km_480m.tif")
    land = read("land_mask_480m.tif")[0] > 0
    rows = np.arange(dist.shape[0])
    if crs is not None and crs.is_projected:
        from rasterio.warp import transform
        x = np.full(rows.size, tr.c + tr.a * dist.shape[1] / 2)
        lat_row = np.array(transform(crs, "EPSG:4326", x, tr.f + tr.e * (rows + 0.5))[1])
    else:
        lat_row = tr.f + tr.e * (rows + 0.5)
    lat0 = lat_row.min()
    ib = np.clip(np.nan_to_num(dist) / BIN_KM, 0, None).astype(int)
    jb = np.broadcast_to(((lat_row - lat0) / BIN_LAT).astype(int)[:, None], dist.shape)
    nd, nl = ib.max() + 1, jb.max() + 1
    cd = np.clip(cells["dist_coast"] / BIN_KM, 0, nd - 1).astype(int)
    cl = np.clip((lat_row[cells["row"]] - lat0) / BIN_LAT, 0, nl - 1).astype(int)
    out = {}
    for k, f in (("sed", "sed_480m.tif"), ("age", "age_480m.tif")):
        g = read(f)[0]
        ok = np.isfinite(g) & np.isfinite(dist) & ~land
        flat = ib[ok] * nl + jb[ok]
        s = np.bincount(flat, g[ok], nd * nl).reshape(nd, nl)
        n = np.bincount(flat, minlength=nd * nl).reshape(nd, nl).astype(float)
        p1 = s.sum(1) / np.maximum(n.sum(1), 1)
        have = n.sum(1) > 0
        p1 = np.interp(np.arange(nd), np.flatnonzero(have), p1[have])
        ss, nn = (gaussian_filter1d(a, SIGMA_LAT / BIN_LAT, axis=1, mode="constant", truncate=6) for a in (s, n))
        p2 = np.where(nn > 1e-6, ss / np.maximum(nn, 1e-6), p1[:, None])
        out[k] = (p1[cd], p2[cd, cl])
    return out


def one_seed(args):
    seed, model = args
    cells = load_cells()
    y = cells["depth"].astype("float64")
    Xg = np.column_stack([cells[f] for f in GRAV])
    P = profiles(cells)
    d = cells["dist_coast"]
    med = {k: np.nan_to_num(cells[k] - P[k][1], nan=0.0) for k in P}   # missing age: no departure
    sets = {"grav": [], "coast": [d], "profile": [P["sed"][0], P["age"][0], d],
            "profile_lat": [P["sed"][1], P["age"][1], d], "departure": [med["sed"], med["age"]],
            "all": [cells["sed"], cells["age"], d]}
    role = load_roles(seed)[cells["row"], cells["col"]]
    rng = np.random.default_rng(seed)
    tr = sample(np.flatnonzero(role == ROLE_TRAIN), TRAIN_SAMPLE, rng)
    va = sample(np.flatnonzero(role == ROLE_VAL), VAL_SAMPLE, rng)
    te = np.flatnonzero(role == ROLE_TEST)
    res = {}
    for name in VARIANTS:
        X = np.column_stack([Xg] + sets[name]).astype("float32")
        if model == "ridge":
            m = make_ridge(0.01).fit(X[tr], y[tr])
        else:
            m = lgb.LGBMRegressor(random_state=seed, **{**LGB_PARAMS, "n_jobs": 4})
            m.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], callbacks=[lgb.early_stopping(100, verbose=False)])
        res[name] = rmse(m.predict(X[te]), y[te])
    return seed, res


def main():
    model = sys.argv[1]
    t0 = time.time()
    seeds = list(SEEDS) + list(CONFIRM_SEEDS)
    cells = load_cells()
    P = profiles(cells)
    corr = {}
    for k in P:
        ok = np.isfinite(cells[k])
        corr[k] = [float(np.corrcoef(cells[k][ok], p[ok])[0, 1]) for p in P[k]]
    print("correlation with the real map at labelled cells [profile, profile_lat]:", corr, flush=True)
    with ProcessPoolExecutor(3) as ex:
        res = dict(ex.map(one_seed, [(s, model) for s in seeds]))
    v = {n: np.array([res[s][n] for s in seeds]) for n in VARIANTS}
    summary = {}
    for n in VARIANTS:
        summary[n] = {"mean": float(v[n].mean()), "sd": float(v[n].std(ddof=1)),
                      "all better in": int((v["all"] < v[n]).sum()),
                      "share of the gain": float((v["grav"] - v[n]).mean() / (v["grav"] - v["all"]).mean())}
        print(f"{model} {n:12s} {summary[n]['mean']:7.1f} +/- {summary[n]['sd']:5.1f}  all inputs better in "
              f"{summary[n]['all better in']}/10  share {summary[n]['share of the gain']:.2f}")
    (RESULTS / f"review17_coast_profile_{model}.json").write_text(json.dumps(
        {"per_seed": {n: v[n].tolist() for n in VARIANTS}, "summary": summary, "correlation": corr}, indent=1))
    print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
