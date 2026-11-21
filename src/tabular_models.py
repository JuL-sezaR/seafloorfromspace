"""
Baseline 2: ridge regression and gradient boosting (LightGBM) on the SAME engineered features
(src.dataset.FEATURES), so their difference measures nonlinearity alone (hypothesis 2).
Both are compared with Baseline 1 (src.linear_baseline, sounding trend + k * g_bp) per seed.

Choices made on VALIDATION cells only:
  * ridge alpha (seed 0);
  * LightGBM number of trees (early stopping on validation cells, per seed).
Training uses a random subsample of TRAIN_SAMPLE train cells per seed for speed (neighbouring cells are
nearly identical, so this loses little); evaluation always uses ALL test cells.

    python -m src.tabular_models            # needs data/cells_480m.npz (python -m src.dataset)
    python -m src.tabular_models --seed0    # quick check: seed 0 only, compared with results/tabular_models.json
                                            # (writes nothing)
"""
import json
import sys
import time

import lightgbm as lgb
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.dataset import FEATURES, load_cells
from src.evaluate import RESULTS, metrics, print_table, save_runs, summarize_runs
from src.linear_baseline import fit_predict as linear_fit_predict
from src.linear_baseline import read
from src.split import ROLE_TEST, ROLE_TRAIN, ROLE_VAL, SEEDS, load_labels, load_roles

TRAIN_SAMPLE = 600_000
VAL_SAMPLE = 200_000
RIDGE_ALPHAS = (0.01, 1.0, 100.0, 10_000.0)
LGB_PARAMS = dict(objective="regression", learning_rate=0.05, num_leaves=63, min_child_samples=200,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, n_estimators=3000,
                  n_jobs=-1, verbose=-1)


def make_ridge(alpha):
    # age is missing on the continental margin: fill with the train median and add a "missing" flag
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(), Ridge(alpha=alpha))


def sample(idx, n, rng):
    return idx if idx.size <= n else rng.choice(idx, n, replace=False)


def main():
    cells = load_cells()
    X = np.column_stack([cells[f] for f in FEATURES]).astype("float32")
    y = cells["depth"].astype("float64")
    row, col = cells["row"], cells["col"]

    depth_grid, _, transform = load_labels()
    depth_grid = depth_grid.astype("float64")
    g_bp = read("grav_bp_480m.tif")

    quick = "--seed0" in sys.argv
    seeds = [SEEDS[0]] if quick else list(SEEDS)
    runs = {"Baseline 1: classical linear": [], "Ridge (all features)": [], "LightGBM (all features)": []}
    alpha = None
    for seed in seeds:
        t0 = time.time()
        role_grid = load_roles(seed)
        role = role_grid[row, col]
        rng = np.random.default_rng(seed)
        tr = sample(np.flatnonzero(role == ROLE_TRAIN), TRAIN_SAMPLE, rng)
        va = sample(np.flatnonzero(role == ROLE_VAL), VAL_SAMPLE, rng)
        te = np.flatnonzero(role == ROLE_TEST)

        if alpha is None:  # pick ridge alpha on validation, seed 0 only
            val = {a: metrics(y[va], make_ridge(a).fit(X[tr], y[tr]).predict(X[va]))["rmse"] for a in RIDGE_ALPHAS}
            alpha = min(val, key=val.get)
            print("ridge validation RMSE by alpha:", {a: round(v, 1) for a, v in val.items()}, "-> alpha", alpha)

        ridge = make_ridge(alpha).fit(X[tr], y[tr])
        gbm = lgb.LGBMRegressor(random_state=seed, **LGB_PARAMS)
        gbm.fit(X[tr], y[tr], eval_set=[(X[va], y[va])],
                callbacks=[lgb.early_stopping(100, verbose=False)])

        base = linear_fit_predict(depth_grid, role_grid, transform, g_bp)["sounding trend + k * g_bp"]
        runs["Baseline 1: classical linear"].append(metrics(y[te], base[row[te], col[te]]))
        runs["Ridge (all features)"].append(metrics(y[te], ridge.predict(X[te])))
        runs["LightGBM (all features)"].append(metrics(y[te], gbm.predict(X[te])))

        if seed == SEEDS[0] and not quick:
            # seed-0 test predictions for the error maps / distance figure (indices into cells_480m.npz)
            np.savez(RESULTS / "predictions_seed0_test.npz", idx=te,
                     baseline1=base[row[te], col[te]].astype("float32"),
                     ridge=ridge.predict(X[te]).astype("float32"), lgbm=gbm.predict(X[te]).astype("float32"))
            print("\nseed 0, VALIDATION cells (all of them)")
            vall = np.flatnonzero(role == ROLE_VAL)
            print_table({"Ridge": metrics(y[vall], ridge.predict(X[vall])),
                         "LightGBM": metrics(y[vall], gbm.predict(X[vall]))})
            gain = gbm.booster_.feature_importance("gain")
            order = np.argsort(gain)[::-1]
            print("\nLightGBM feature importance (share of total gain), seed 0:")
            for i in order:
                print(f"  {FEATURES[i]:11s} {gain[i] / gain.sum():6.1%}")
        print(f"seed {seed}: trees {gbm.best_iteration_}, test RMSE "
              + ", ".join(f"{k.split(':')[0].split(' (')[0]} {v[-1]['rmse']:.0f}" for k, v in runs.items())
              + f"  ({time.time() - t0:.0f} s)", flush=True)

    if quick:
        saved = json.load(open(RESULTS / "tabular_models.json"))["runs"]
        print("\nseed 0 TEST cells; check against the saved results (results/tabular_models.json):")
        for k, v in runs.items():
            ok = abs(v[0]["rmse"] - saved[k][0]["rmse"]) < 0.05
            print(f"  {k:30s} RMSE {v[0]['rmse']:.1f} m, MAE {v[0]['mae']:.1f} m   saved RMSE "
                  f"{saved[k][0]['rmse']:.1f} m  -> {'MATCH' if ok else 'DIFFERENT'}")
        return
    print(f"\nTEST cells, seeds {SEEDS[0]}-{SEEDS[-1]} (mean +/- std)")
    print_table({k: summarize_runs(v) for k, v in runs.items()})
    save_runs("tabular_models", runs, seeds=list(SEEDS), ridge_alpha=alpha)

    def paired(a, b):
        d = np.array([x["rmse"] - z["rmse"] for x, z in zip(runs[a], runs[b])])
        return f"{d.mean():+.1f} m (per seed: {', '.join(f'{v:+.0f}' for v in d)})"

    names = list(runs)
    print("\npaired RMSE differences (negative = first one better):")
    print(f"  Ridge    - Baseline 1: {paired(names[1], names[0])}")
    print(f"  LightGBM - Baseline 1: {paired(names[2], names[0])}")
    print(f"  LightGBM - Ridge     : {paired(names[2], names[1])}")


if __name__ == "__main__":
    main()
