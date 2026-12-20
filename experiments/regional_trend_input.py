"""
E59. Is sediment a proxy for regional depth? (plan: docs/report_notes.md 7.55, written before running)

The regional depth map T of the classical method (src.linear_baseline.sounding_trend, training cells only) is
given to ridge and LightGBM as an extra input. Validation and test cells get the T of the classical method.
Training cells get a cross-fitted T: per training tile, T rebuilt without the training cells in that tile and
within 16 km of it. Seeds 0-9, test cells; holdout seeds 10-14 are not used.

    python -m experiments.regional_trend_input      # -> results/regional_trend_input.json
"""
import json
import time

import lightgbm as lgb
import numpy as np

from src.dataset import FEATURES, load_cells
from src.evaluate import RESULTS
from src.linear_baseline import sounding_trend
from src.split import (BUFFER_KM, CONFIRM_SEEDS, ROLE_TEST, ROLE_TRAIN, ROLE_VAL, SEEDS, _km_to_tile,
                       cell_lonlat, load_labels, load_roles, tile_corner)
from src.tabular_models import LGB_PARAMS, TRAIN_SAMPLE, VAL_SAMPLE, make_ridge, sample

GEO = ["sed", "age", "dist_coast"]
GRAV = [f for f in FEATURES if f not in GEO]
SETS = {
    "all": FEATURES,
    "all - sed": [f for f in FEATURES if f != "sed"],
    "all + T": FEATURES + ["T"],
    "all - sed + T": [f for f in FEATURES if f != "sed"] + ["T"],
    "grav + T": GRAV + ["T"],
}


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def trend_feature(depth, role, transform, lon, lat, lo0, la0, row, col):
    """T at every labelled cell: classical T for val/test, cross-fitted T for training cells."""
    T = sounding_trend(depth, role, transform)[row, col]
    tr = role == ROLE_TRAIN
    tr_lon, tr_lat = lon[tr], lat[tr]
    tr_flat = np.flatnonzero(tr)
    pos = np.full(depth.size, -1, dtype="int64")
    pos[row * depth.shape[1] + col] = np.arange(row.size)
    for tlo, tla in sorted(set(zip(lo0[tr].tolist(), la0[tr].tolist()))):
        drop = _km_to_tile(tr_lon, tr_lat, tlo, tla) < BUFFER_KM   # the tile itself and 16 km around it
        r2 = role.copy()
        r2.flat[tr_flat[drop]] = -1
        Tk = sounding_trend(depth, r2, transform)
        inside = tr_flat[(lo0[tr] == tlo) & (la0[tr] == tla)]
        T[pos[inside]] = Tk.flat[inside]
    return T


def main():
    cells = load_cells()
    row, col = cells["row"], cells["col"]
    y = cells["depth"].astype("float64")
    depth, _, transform = load_labels()
    depth = depth.astype("float64")
    lon, lat = cell_lonlat(transform, depth.shape)
    lo0, la0 = tile_corner(lon, lat)
    res = {}
    for seed in list(SEEDS) + list(CONFIRM_SEEDS):
        t0 = time.time()
        role_grid = load_roles(seed)
        cols = dict(cells)
        cols["T"] = trend_feature(depth, role_grid, transform, lon, lat, lo0, la0, row, col)
        role = role_grid[row, col]
        rng = np.random.default_rng(seed)  # same draw as src.tabular_models
        tr = sample(np.flatnonzero(role == ROLE_TRAIN), TRAIN_SAMPLE, rng)
        va = sample(np.flatnonzero(role == ROLE_VAL), VAL_SAMPLE, rng)
        te = np.flatnonzero(role == ROLE_TEST)
        res.setdefault("mean depth", []).append(rmse(np.full(te.size, y[tr].mean()), y[te]))
        res.setdefault("T only (classical trend)", []).append(rmse(cols["T"][te], y[te]))
        for name, feats in SETS.items():
            X = np.column_stack([cols[f] for f in feats]).astype("float32")
            ridge = make_ridge(0.01).fit(X[tr], y[tr])
            res.setdefault(f"ridge {name}", []).append(rmse(ridge.predict(X[te]), y[te]))
            gbm = lgb.LGBMRegressor(random_state=seed, **LGB_PARAMS)
            gbm.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], callbacks=[lgb.early_stopping(100, verbose=False)])
            res.setdefault(f"lgbm {name}", []).append(rmse(gbm.predict(X[te]), y[te]))
        print(f"seed {seed}: " + ", ".join(f"{k} {v[-1]:.0f}" for k, v in res.items())
              + f" ({time.time() - t0:.0f} s)", flush=True)
    print("\ntest RMSE, seeds 0-9 (mean +/- std)")
    for k, v in res.items():
        print(f"  {k:28s} {np.mean(v):7.1f} +/- {np.std(v):5.1f}")
    pairs = {}
    for m in ("ridge", "lgbm"):
        for a, b in (("all - sed", "all"), ("all - sed + T", "all + T"), ("all", "all + T"),
                     ("grav + T", "all")):
            d = np.array(res[f"{m} {a}"]) - np.array(res[f"{m} {b}"])
            pairs[f"{m}: {a} minus {b}"] = {"mean": float(d.mean()), "std": float(d.std()),
                                           "seeds_positive": int((d > 0).sum())}
            print(f"  {m}: ({a}) - ({b}) = {d.mean():+.1f} +/- {d.std():.1f} m, positive in {(d > 0).sum()}/10")
    (RESULTS / "regional_trend_input.json").write_text(json.dumps({"per_seed": res, "pairs": pairs}, indent=1))
    print("saved results/regional_trend_input.json")


if __name__ == "__main__":
    main()
