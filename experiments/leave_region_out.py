"""
Stress test: leave a whole latitude band out (extrapolation instead of the scattered test tiles of the main
split). Descriptive; nothing here is used to choose a model.

Folds (labelled-cell shares): south 8-16N (35%), middle 16-24N (28%), north 24-34N (37%).
For each fold: test = every labelled cell in the band; validation = random 2x2 degree tiles of the remaining
area until they hold ~15% of all labelled cells; train = the rest, minus a 16 km buffer around the band and
the validation tiles. Same models and settings as the main experiments.

    python -m experiments.leave_region_out     # -> results/leave_region_out.json
"""
import time

import lightgbm as lgb
import numpy as np
import torch

from src.cnn import GEOLOGY, INPUTS, MAX_EPOCHS, load_inputs, ridge_grid, train_one
from src.dataset import FEATURES, load_cells
from src.evaluate import load_runs, metrics, print_table, save_runs, summarize_runs
from src.linear_baseline import fit_predict as linear_fit_predict
from src.linear_baseline import read
from src.split import (BUFFER_KM, ROLE_BUFFER, ROLE_TEST, ROLE_TRAIN, ROLE_VAL, TILE_DEG, _km_to_tile,
                       cell_lonlat, load_labels, tile_corner)
from src.tabular_models import LGB_PARAMS, TRAIN_SAMPLE, VAL_SAMPLE, sample

FOLDS = {"south 8-16N": (8, 16), "middle 16-24N": (16, 24), "north 24-34N": (24, 34)}
VAL_SHARE = 0.15


def band_roles(depth, labelled, transform, band, seed):
    lon, lat = cell_lonlat(transform, depth.shape)
    role = np.full(depth.shape, -1, dtype="int8")
    in_band = labelled & (lat >= band[0]) & (lat < band[1])
    role[in_band] = ROLE_TEST
    rest = labelled & ~in_band
    role[rest] = ROLE_TRAIN

    # validation: random whole tiles of the remaining area
    lo0, la0 = tile_corner(lon, lat)
    keys, counts = np.unique(np.stack([lo0[rest], la0[rest]], 1), axis=0, return_counts=True)
    rng = np.random.default_rng(seed)
    val_tiles, got = [], 0
    for i in rng.permutation(len(keys)):
        if got >= VAL_SHARE * labelled.sum():
            break
        val_tiles.append(tuple(keys[i]))
        got += counts[i]
    for a, b in val_tiles:
        role[rest & (lo0 == a) & (la0 == b)] = ROLE_VAL

    # buffer: train cells within BUFFER_KM of the band or of a validation tile
    tr = role == ROLE_TRAIN
    dy_band = np.minimum(np.abs(lat[tr] - band[0]), np.abs(lat[tr] - band[1])) * 110.57
    near = dy_band < BUFFER_KM
    for a, b in val_tiles:
        near |= _km_to_tile(lon[tr], lat[tr], a, b) < BUFFER_KM
    role.flat[np.flatnonzero(tr)[near]] = ROLE_BUFFER
    return role


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    depth, labelled, t = load_labels()
    d64, d32 = depth.astype("float64"), depth.astype("float32")
    g_bp = read("grav_bp_480m.tif")
    cells = load_cells()
    row, col = cells["row"], cells["col"]
    y = cells["depth"].astype("float64")
    X = np.column_stack([cells[f] for f in FEATURES]).astype("float32")
    x_geo = load_inputs(INPUTS + GEOLOGY)

    names = ["Baseline 1", "Ridge (all)", "LightGBM (all)", "U-Net residual + geology"]
    runs = {n: [] for n in names}
    for k, (fold, band) in enumerate(FOLDS.items()):
        t0 = time.time()
        role = band_roles(depth, labelled, t, band, seed=k)
        rc = role[row, col]
        test = role == ROLE_TEST
        n = labelled.sum()
        print(f"{fold}: train {(role == ROLE_TRAIN).sum() / n:.0%}, val {(role == ROLE_VAL).sum() / n:.0%}, "
              f"test {test.sum() / n:.0%}, buffer {(role == ROLE_BUFFER).sum() / n:.0%}", flush=True)

        base = linear_fit_predict(d64, role, t, g_bp)["sounding trend + k * g_bp"]
        runs["Baseline 1"].append(metrics(d64[test], base[test]))
        ridge = ridge_grid(cells, rc, k, depth.shape)
        runs["Ridge (all)"].append(metrics(d64[test], ridge[test]))

        rng = np.random.default_rng(k)
        tr = sample(np.flatnonzero(rc == ROLE_TRAIN), TRAIN_SAMPLE, rng)
        va = sample(np.flatnonzero(rc == ROLE_VAL), VAL_SAMPLE, rng)
        te = np.flatnonzero(rc == ROLE_TEST)
        gbm = lgb.LGBMRegressor(random_state=k, **LGB_PARAMS)
        gbm.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], callbacks=[lgb.early_stopping(100, verbose=False)])
        runs["LightGBM (all)"].append(metrics(y[te], gbm.predict(X[te])))

        # U-Net predicts whole test tiles; here the test area is the band, so predict every tile in it
        import src.cnn as cnn
        band_tiles = [(lo, la) for lo in range(-30, -8, TILE_DEG) for la in range(band[0], band[1], TILE_DEG)]
        orig = cnn.read_tiles
        cnn.read_tiles = lambda: [{"lon_min": lo, "lat_min": la, f"seed{k}": "test"} for lo, la in band_tiles]
        try:
            pred, *_ = train_one("residual", k, x_geo, d32, role, ridge, t, device, MAX_EPOCHS)
        finally:
            cnn.read_tiles = orig
        runs["U-Net residual + geology"].append(metrics(d64[test], pred[test]))
        print("   " + ", ".join(f"{m} {runs[m][-1]['rmse']:.0f}" for m in names) + f"  ({time.time() - t0:.0f} s)",
              flush=True)

    print("\nTEST RMSE per held-out band")
    print_table({f"{m} | {f}": runs[m][i] for m in names for i, f in enumerate(FOLDS)})
    print("\nmean over the 3 bands vs the main block split (seeds 0-4)")
    tab = load_runs("tabular_models")["runs"]
    geo = load_runs("cnn_geology")["runs"]["U-Net residual + geology channels"]
    main_split = {"Baseline 1": tab["Baseline 1: classical linear"], "Ridge (all)": tab["Ridge (all features)"],
                  "LightGBM (all)": tab["LightGBM (all features)"], "U-Net residual + geology": geo}
    for m in names:
        a = np.mean([r["rmse"] for r in runs[m]])
        b = np.mean([r["rmse"] for r in main_split[m]])
        print(f"  {m:26s} leave-band-out {a:6.0f} m   main split {b:6.0f} m   ratio {a / b:.2f}")
    save_runs("leave_region_out", runs, folds=list(FOLDS))


if __name__ == "__main__":
    main()
