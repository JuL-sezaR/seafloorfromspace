"""
Hypothesis 4: random cell-level split vs geographic block split.

For each seed, the same models are trained and tested twice:
  * block:  frozen 2x2 degree tiles with 16 km buffer (src.split.load_roles)
  * random: labelled cells shuffled into 70/15/15, no buffer (src.split.random_roles)

Models: Baseline 1 (classical linear), ridge (all features), LightGBM (all features) and
LightGBM (gravity only, so the conclusion does not hang on sediment/age).
Same protocol as src.tabular_models (train subsample, early stopping on validation, all test cells).

    python -m src.split_comparison
"""
import time

import lightgbm as lgb
import numpy as np

from src.ablation import GRAVITY, RIDGE_ALPHA
from src.dataset import FEATURES, load_cells
from src.evaluate import metrics, print_table, save_runs, summarize_runs
from src.linear_baseline import fit_predict as linear_fit_predict
from src.linear_baseline import read
from src.split import ROLE_TEST, ROLE_TRAIN, ROLE_VAL, SEEDS, load_labels, load_roles, random_roles
from src.tabular_models import LGB_PARAMS, TRAIN_SAMPLE, VAL_SAMPLE, make_ridge, sample

MODELS = ["Baseline 1", "Ridge (all)", "LightGBM (all)", "LightGBM (gravity only)"]
SPLITS = {"block": load_roles, "random": random_roles}


def main():
    cells = load_cells()
    X_all = np.column_stack([cells[f] for f in FEATURES]).astype("float32")
    X_grav = np.column_stack([cells[f] for f in GRAVITY]).astype("float32")
    y = cells["depth"].astype("float64")
    row, col = cells["row"], cells["col"]
    depth_grid, _, transform = load_labels()
    depth_grid = depth_grid.astype("float64")
    g_bp = read("grav_bp_480m.tif")

    runs = {(s, m): [] for s in SPLITS for m in MODELS}
    for seed in SEEDS:
        for split, make_roles in SPLITS.items():
            t0 = time.time()
            role_grid = make_roles(seed)
            role = role_grid[row, col]
            rng = np.random.default_rng(seed)
            tr = sample(np.flatnonzero(role == ROLE_TRAIN), TRAIN_SAMPLE, rng)
            va = sample(np.flatnonzero(role == ROLE_VAL), VAL_SAMPLE, rng)
            te = np.flatnonzero(role == ROLE_TEST)

            base = linear_fit_predict(depth_grid, role_grid, transform, g_bp)["sounding trend + k * g_bp"]
            runs[(split, "Baseline 1")].append(metrics(y[te], base[row[te], col[te]]))
            ridge = make_ridge(RIDGE_ALPHA).fit(X_all[tr], y[tr])
            runs[(split, "Ridge (all)")].append(metrics(y[te], ridge.predict(X_all[te])))
            trees = []
            for name, X in [("LightGBM (all)", X_all), ("LightGBM (gravity only)", X_grav)]:
                gbm = lgb.LGBMRegressor(random_state=seed, **LGB_PARAMS)
                gbm.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], callbacks=[lgb.early_stopping(100, verbose=False)])
                runs[(split, name)].append(metrics(y[te], gbm.predict(X[te])))
                trees.append(gbm.best_iteration_)
            print(f"seed {seed} {split:6s}: " + ", ".join(f"{m} {runs[(split, m)][-1]['rmse']:.0f}" for m in MODELS)
                  + f"  | trees {trees} ({time.time() - t0:.0f} s)", flush=True)

    print(f"\nTEST cells, seeds {SEEDS[0]}-{SEEDS[-1]} (mean +/- std)")
    print_table({f"{m} | {s}": summarize_runs(runs[(s, m)]) for m in MODELS for s in SPLITS})
    save_runs("split_comparison", {f"{m} | {s}": runs[(s, m)] for m in MODELS for s in SPLITS},
              seeds=list(SEEDS))

    print("\nrandom - block, paired per seed (negative = random split looks better):")
    for m in MODELS:
        d = np.array([r["rmse"] - b["rmse"] for r, b in zip(runs[("random", m)], runs[("block", m)])])
        ratio = np.mean([b["rmse"] / r["rmse"] for r, b in zip(runs[("random", m)], runs[("block", m)])])
        print(f"  {m:24s}: {d.mean():+8.1f} m  (per seed {' '.join(f'{v:+6.0f}' for v in d)}), "
              f"block RMSE is {ratio:.1f}x the random one")

    print("\nmodel ranking (by mean RMSE) under each split:")
    for s in SPLITS:
        order = sorted(MODELS, key=lambda m: np.mean([r["rmse"] for r in runs[(s, m)]]))
        print(f"  {s:6s}: " + "  <  ".join(order))


if __name__ == "__main__":
    main()
