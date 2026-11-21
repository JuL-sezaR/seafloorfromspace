"""
Input ablation for ridge and LightGBM: add input groups one at a time (proposal, ablation 1).

    A  gravity only            grav, band-pass, smoothed 5/20/50 km, x/y gradients
    B  + VGG                   vgg, vgg smoothed 20 km
    C  + distance to coast
    D  + sediment thickness    (= all inputs except crustal age)
    E  + crustal age           (= all inputs, as in src.tabular_models)

Same protocol as src.tabular_models: train subsample per seed, LightGBM early stopping on validation
cells, ridge alpha from the seed-0 validation choice, evaluation on ALL test cells of seeds 0-4.

    python -m src.ablation
"""
import time

import lightgbm as lgb
import numpy as np

from src.dataset import load_cells
from src.evaluate import metrics, print_table, save_runs, summarize_runs
from src.split import ROLE_TEST, ROLE_TRAIN, ROLE_VAL, SEEDS, load_roles
from src.tabular_models import LGB_PARAMS, TRAIN_SAMPLE, VAL_SAMPLE, make_ridge, sample

RIDGE_ALPHA = 0.01  # chosen on seed-0 validation cells in src.tabular_models
GRAVITY = ["grav", "grav_bp", "grav_s5", "grav_s20", "grav_s50", "grav_dx", "grav_dy"]
SETS = {
    "A gravity": GRAVITY,
    "B + VGG": GRAVITY + ["vgg", "vgg_s20"],
    "C + dist_coast": GRAVITY + ["vgg", "vgg_s20", "dist_coast"],
    "D + sediment": GRAVITY + ["vgg", "vgg_s20", "dist_coast", "sed"],
    "E + age (all)": GRAVITY + ["vgg", "vgg_s20", "dist_coast", "sed", "age"],
}


def main():
    cells = load_cells()
    y = cells["depth"].astype("float64")
    row, col = cells["row"], cells["col"]
    runs = {(s, m): [] for s in SETS for m in ("ridge", "lgbm")}

    for seed in SEEDS:
        t0 = time.time()
        role = load_roles(seed)[row, col]
        rng = np.random.default_rng(seed)
        tr = sample(np.flatnonzero(role == ROLE_TRAIN), TRAIN_SAMPLE, rng)
        va = sample(np.flatnonzero(role == ROLE_VAL), VAL_SAMPLE, rng)
        te = np.flatnonzero(role == ROLE_TEST)
        for name, feats in SETS.items():
            X = np.column_stack([cells[f] for f in feats]).astype("float32")
            ridge = make_ridge(RIDGE_ALPHA).fit(X[tr], y[tr])
            gbm = lgb.LGBMRegressor(random_state=seed, **LGB_PARAMS)
            gbm.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], callbacks=[lgb.early_stopping(100, verbose=False)])
            runs[(name, "ridge")].append(metrics(y[te], ridge.predict(X[te])))
            runs[(name, "lgbm")].append(metrics(y[te], gbm.predict(X[te])))
        print(f"seed {seed} done ({time.time() - t0:.0f} s)", flush=True)

    print(f"\nTEST cells, seeds {SEEDS[0]}-{SEEDS[-1]} (mean +/- std)")
    print_table({f"{s} | {m}": summarize_runs(runs[(s, m)]) for s in SETS for m in ("ridge", "lgbm")})
    save_runs("ablation", {f"{s} | {m}": runs[(s, m)] for s in SETS for m in ("ridge", "lgbm")},
              seeds=list(SEEDS), sets=SETS)

    def d(a, b):
        x = np.array([p["rmse"] - q["rmse"] for p, q in zip(runs[a], runs[b])])
        return f"{x.mean():+7.1f} m  (per seed {' '.join(f'{v:+5.0f}' for v in x)})"

    names = list(SETS)
    print("\npaired RMSE change when adding each group (negative = helps):")
    for m in ("ridge", "lgbm"):
        for prev, cur in zip(names, names[1:]):
            print(f"  {m:5s} {cur:15s} vs {prev:15s}: {d((cur, m), (prev, m))}")
    print("\npaired LightGBM - ridge per input set (negative = LightGBM better):")
    for s in names:
        print(f"  {s:15s}: {d((s, 'lgbm'), (s, 'ridge'))}")


if __name__ == "__main__":
    main()
