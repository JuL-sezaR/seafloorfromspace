"""
Transfer to a second region: models trained off NW Africa, tested in the Aegean (experiment log E20; plan
in docs/report_notes.md 7.18, committed before this ran). Needs `python -m experiments.aegean_prepare`.

Aegean split (in-region reference): 1x1 degree tiles (the Aegean is too small for 2-degree tiles),
70/15/15 of labelled cells (+-2%), 16 km buffer around validation/test tiles, seeds 0-4.

On the test cells of every Aegean seed we score:
  transfer  (trained ONCE on NW Africa, seed-0 train/validation tiles; never sees Aegean labels)
            ridge (all features), LightGBM (all), ridge/LightGBM on gravity + VGG + distance to coast only,
            U-Net residual + geology, constant = NW Africa mean depth
  in-region (trained on the Aegean train tiles of that seed)
            Baseline 1, ridge (all), LightGBM (all), U-Net residual + geology, constant = Aegean train mean

    python -m experiments.aegean_transfer     # -> results/aegean_transfer.json
"""
import time

import lightgbm as lgb
import numpy as np
import rasterio
import torch

import src.cnn as cnn
from experiments.aegean_prepare import AEG, CELL, NORTH, WEST
from src.ablation import GRAVITY
from src.dataset import FEATURES, load_cells
from src.evaluate import metrics, print_table, save_runs, summarize_runs
from src.linear_baseline import fit_predict as linear_fit_predict
from src.split import BUFFER_KM, DATA, ROLE_BUFFER, ROLE_TEST, ROLE_TRAIN, ROLE_VAL
from src.split import load_roles as nwa_roles
from src.tabular_models import LGB_PARAMS, TRAIN_SAMPLE, VAL_SAMPLE, make_ridge, sample

AEG_SEEDS = range(5)
AEG_TILE = 1
TARGET = {"train": 0.70, "val": 0.15, "test": 0.15}
FRAC_TOL = 0.02
SIMPLE = GRAVITY + ["vgg", "vgg_s20", "dist_coast"]
CHANNELS = ("grav_480m.tif", "vgg_480m.tif", "dist_coast_km_480m.tif", "sed_480m.tif", "age_480m.tif")
MASKED = ("sed_480m.tif", "age_480m.tif")  # always add a 0/1 'missing' channel for these, in this order


def load_stack(folder):
    """U-Net input channels in a fixed order, identical for both regions (no data-dependent mask channels)."""
    arrs = []
    for n in CHANNELS:
        with rasterio.open(folder / n) as s:
            arrs.append(s.read(1).astype("float32"))
    masks = [np.isnan(arrs[CHANNELS.index(n)]).astype("float32") for n in MASKED]
    return np.stack(arrs + masks)


def aegean_roles(depth, labelled, seed, max_tries=200_000):
    h, w = depth.shape
    lon = WEST + CELL * (np.arange(w) + 0.5)
    lat = NORTH - CELL * (np.arange(h) + 0.5)
    LON, LAT = np.meshgrid(lon, lat)
    tx, ty = np.floor(LON / AEG_TILE).astype(int), np.floor(LAT / AEG_TILE).astype(int)
    keys, inv, counts = np.unique(np.stack([tx[labelled], ty[labelled]], 1), axis=0, return_inverse=True,
                                  return_counts=True)
    inv = inv.ravel()
    N = counts.sum()
    rng = np.random.default_rng(seed)
    for _ in range(max_tries):
        perm = rng.permutation(len(keys))
        split = np.zeros(len(keys), int)
        k = 0
        for which, name in ((ROLE_TEST, "test"), (ROLE_VAL, "val")):
            got = 0.0
            while got < TARGET[name] - FRAC_TOL / 2 and k < len(perm):
                split[perm[k]] = which
                got += counts[perm[k]] / N
                k += 1
        fr = [counts[split == r].sum() / N for r in (ROLE_TRAIN, ROLE_VAL, ROLE_TEST)]
        if max(abs(fr[0] - .70), abs(fr[1] - .15), abs(fr[2] - .15)) <= FRAC_TOL:
            break
    else:
        raise RuntimeError(f"Aegean seed {seed}: no valid assignment")
    role = np.full(depth.shape, -1, dtype="int8")
    role[labelled] = split[inv]
    held = [tuple(keys[i] * AEG_TILE) for i in np.flatnonzero(split != ROLE_TRAIN)]
    tr = role == ROLE_TRAIN
    near = np.zeros(tr.sum(), bool)
    lo, la = LON[tr], LAT[tr]
    for a, b in held:  # distance to a 1-degree tile rectangle (same formula as src.split._km_to_tile)
        dx = np.maximum(np.maximum(a - lo, lo - (a + AEG_TILE)), 0) * 111.32 * np.cos(np.radians(la))
        dy = np.maximum(np.maximum(b - la, la - (b + AEG_TILE)), 0) * 110.57
        near |= np.hypot(dx, dy) < BUFFER_KM
    role.flat[np.flatnonzero(tr)[near]] = ROLE_BUFFER
    return role


def read(folder, name):
    with rasterio.open(folder / name) as s:
        return s.read(1).astype("float64")


def fit_tabular(X, y, tr, va, seed):
    ridge = make_ridge(0.01).fit(X[tr], y[tr])
    gbm = lgb.LGBMRegressor(random_state=seed, **LGB_PARAMS)
    gbm.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], callbacks=[lgb.early_stopping(100, verbose=False)])
    return ridge, gbm


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---------------- NW Africa models (trained once)
    t0 = time.time()
    nw = load_cells()
    nw_role = nwa_roles(0)[nw["row"], nw["col"]]
    rng = np.random.default_rng(0)
    tr = sample(np.flatnonzero(nw_role == ROLE_TRAIN), TRAIN_SAMPLE, rng)
    va = sample(np.flatnonzero(nw_role == ROLE_VAL), VAL_SAMPLE, rng)
    ynw = nw["depth"].astype("float64")
    Xnw = np.column_stack([nw[f] for f in FEATURES]).astype("float32")
    Xnw_s = np.column_stack([nw[f] for f in SIMPLE]).astype("float32")
    nw_ridge, nw_gbm = fit_tabular(Xnw, ynw, tr, va, 0)
    nw_ridge_s, nw_gbm_s = fit_tabular(Xnw_s, ynw, tr, va, 0)
    nw_mean = float(ynw[nw_role == ROLE_TRAIN].mean())

    with rasterio.open(DATA / "depth_480m.tif") as s:
        nw_depth, nw_t = s.read(1).astype("float32"), s.transform
    nw_role_grid = nwa_roles(0)
    nw_ridge_grid = np.full(nw_depth.shape, np.nan, dtype="float32")
    nw_ridge_grid[nw["row"], nw["col"]] = nw_ridge.predict(Xnw)
    _, _, _, _, unet = cnn.train_one("residual", 0, load_stack(DATA), nw_depth, nw_role_grid, nw_ridge_grid, nw_t,
                                     device, cnn.MAX_EPOCHS, return_model=True)
    print(f"NW Africa models trained ({time.time() - t0:.0f} s)", flush=True)

    # ---------------- Aegean data
    ae = dict(np.load(AEG / "cells.npz"))
    depth = read(AEG, "depth_480m.tif")
    frac = read(AEG, "validfrac_480m.tif")
    labelled = (frac >= 0.5) & np.isfinite(depth)
    with rasterio.open(AEG / "depth_480m.tif") as s:
        ae_t = s.transform
    g_bp = read(AEG, "grav_bp_480m.tif")
    yae = ae["depth"].astype("float64")
    Xae = np.column_stack([ae[f] for f in FEATURES]).astype("float32")
    Xae_s = np.column_stack([ae[f] for f in SIMPLE]).astype("float32")
    x_ae = load_stack(AEG)
    row, col = ae["row"], ae["col"]

    # transfer predictions on all Aegean labelled cells (fixed)
    tp = {"T ridge (all)": nw_ridge.predict(Xae), "T LightGBM (all)": nw_gbm.predict(Xae),
          "T ridge (grav+VGG+coast)": nw_ridge_s.predict(Xae_s), "T LightGBM (grav+VGG+coast)": nw_gbm_s.predict(Xae_s),
          "T constant (NW Africa mean)": np.full(yae.size, nw_mean)}
    ridge_ae_grid = np.full(depth.shape, np.nan, dtype="float32")
    ridge_ae_grid[row, col] = tp["T ridge (all)"]
    tp["T U-Net residual + geology"] = cnn.apply_model(unet, x_ae, ridge_ae_grid, device)[row, col]

    runs = {}
    for seed in AEG_SEEDS:
        t0 = time.time()
        role = aegean_roles(depth, labelled, seed)
        rc = role[row, col]
        te = np.flatnonzero(rc == ROLE_TEST)
        for name, p in tp.items():
            runs.setdefault(name, []).append(metrics(yae[te], p[te]))

        # in-region models
        base = linear_fit_predict(depth, role, ae_t, g_bp)["sounding trend + k * g_bp"]
        runs.setdefault("R Baseline 1", []).append(metrics(yae[te], base[row[te], col[te]]))
        rng = np.random.default_rng(seed)
        atr = sample(np.flatnonzero(rc == ROLE_TRAIN), TRAIN_SAMPLE, rng)
        ava = sample(np.flatnonzero(rc == ROLE_VAL), VAL_SAMPLE, rng)
        r_ridge, r_gbm = fit_tabular(Xae, yae, atr, ava, seed)
        runs.setdefault("R ridge (all)", []).append(metrics(yae[te], r_ridge.predict(Xae[te])))
        runs.setdefault("R LightGBM (all)", []).append(metrics(yae[te], r_gbm.predict(Xae[te])))
        runs.setdefault("R constant (Aegean train mean)", []).append(
            metrics(yae[te], np.full(te.size, yae[rc == ROLE_TRAIN].mean())))
        rg = np.full(depth.shape, np.nan, dtype="float32")
        rg[row, col] = r_ridge.predict(Xae)
        orig = cnn.read_tiles
        cnn.read_tiles = lambda: []  # no NW Africa test tiles here; predict the Aegean grid with apply_model
        try:
            _, _, _, _, ru = cnn.train_one("residual", seed, x_ae, depth.astype("float32"), role, rg, ae_t, device,
                                           cnn.MAX_EPOCHS, return_model=True)
        finally:
            cnn.read_tiles = orig
        runs.setdefault("R U-Net residual + geology", []).append(
            metrics(yae[te], cnn.apply_model(ru, x_ae, rg, device)[row[te], col[te]]))
        print(f"Aegean seed {seed}: " + ", ".join(f"{k} {v[-1]['rmse']:.0f}" for k, v in runs.items())
              + f" ({time.time() - t0:.0f} s)", flush=True)

    print("\nTEST cells of the Aegean split, seeds 0-4 (T = trained on NW Africa only, R = trained in the Aegean)")
    print_table({k: summarize_runs(v) for k, v in runs.items()})

    def d(a, b):
        return np.array([x["rmse"] - z["rmse"] for x, z in zip(runs[a], runs[b])])

    def verdict(x):
        wins = int((x < 0).sum())
        if wins == x.size:
            return "confirmed"
        if wins == x.size - 1 and -x.mean() > x.std(ddof=1):
            return "supported"
        return "not confirmed"

    claims = {
        "A1 in-region ridge < transfer ridge": d("R ridge (all)", "T ridge (all)"),
        "A2 transfer ridge < constant NW Africa mean": d("T ridge (all)", "T constant (NW Africa mean)"),
        "A3 transfer ridge < constant Aegean train mean": d("T ridge (all)", "R constant (Aegean train mean)"),
        "A4 transfer U-Net < transfer ridge": d("T U-Net residual + geology", "T ridge (all)"),
        "A5 transfer gravity+VGG+coast ridge < transfer ridge (all)": d("T ridge (grav+VGG+coast)", "T ridge (all)"),
    }
    print("\nPre-registered claims (paired over Aegean seeds 0-4):")
    out = {}
    for k, x in claims.items():
        out[k] = {"diffs": x.round(1).tolist(), "verdict": verdict(x)}
        print(f"  {k}: mean {x.mean():+.1f} m, per seed {' '.join(f'{v:+.0f}' for v in x)} -> {verdict(x).upper()}")
    save_runs("aegean_transfer", runs, claims=out, seeds=list(AEG_SEEDS))


if __name__ == "__main__":
    main()
