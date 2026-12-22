"""
Review 13. MAE and share within 100 m for the two rows of Table 1 that only logged RMSE (post hoc, for the report).

Re-runs, unchanged, tuned LightGBM (selected setting of results/lgbm_tuning.json) and ridge + LightGBM on the ridge
residual (experiments/ridge_lgbm_residual.py) on the test cells of seeds 0-9, and scores them with
src.evaluate.metrics. The RMSE of each seed is checked against the saved runs, so the new metrics belong to the
same predictions.

    python -m experiments.review13_missing_metrics      # -> results/review13_missing_metrics.json
"""
import json
import time

import lightgbm as lgb
import numpy as np

from experiments.lgbm_tuning import fit, split
from src.dataset import FEATURES, load_cells
from src.evaluate import RESULTS, metrics
from src.split import CONFIRM_SEEDS, SEEDS
from src.tabular_models import LGB_PARAMS, make_ridge


def main():
    cells = load_cells()
    X = np.column_stack([cells[f] for f in FEATURES]).astype("float32")
    y = cells["depth"].astype("float64")
    seeds = list(SEEDS) + list(CONFIRM_SEEDS)
    tuning = json.load(open(RESULTS / "lgbm_tuning.json"))
    tuned = tuning["configs"][tuning["selected"]]
    saved_tuned = tuning["test"][f"lgbm {tuning['selected']}"]
    saved_two = json.load(open(RESULTS / "ridge_lgbm_residual.json"))["per_seed"]["ridge + lgbm"]

    runs = {"LightGBM (tuned)": [], "Ridge + LightGBM": []}
    for i, seed in enumerate(seeds):
        t0 = time.time()
        tr, va, _, te = split(cells, seed)
        runs["LightGBM (tuned)"].append(metrics(y[te], fit(tuned, X, y, tr, va, seed).predict(X[te])))
        ridge = make_ridge(0.01).fit(X[tr], y[tr])
        p_tr, p_va, p_te = ridge.predict(X[tr]), ridge.predict(X[va]), ridge.predict(X[te])
        gbm = lgb.LGBMRegressor(random_state=seed, **LGB_PARAMS)
        gbm.fit(X[tr], y[tr] - p_tr, eval_set=[(X[va], y[va] - p_va)],
                callbacks=[lgb.early_stopping(100, verbose=False)])
        runs["Ridge + LightGBM"].append(metrics(y[te], p_te + gbm.predict(X[te])))
        a, b = runs["LightGBM (tuned)"][-1]["rmse"], runs["Ridge + LightGBM"][-1]["rmse"]
        print(f"seed {seed}: tuned {a:.1f} (saved {saved_tuned[i]:.1f}), two-stage {b:.1f} "
              f"(saved {saved_two[i]:.1f}) ({time.time() - t0:.0f} s)", flush=True)

    check = {k: float(np.max(np.abs(np.array([r["rmse"] for r in v]) - np.array(s))))
             for (k, v), s in zip(runs.items(), (saved_tuned, saved_two))}
    print("\nseeds 0-9, mean +/- sample SD; max |RMSE - saved RMSE|:", check)
    for k, v in runs.items():
        for m in ("rmse", "mae", "within_100m"):
            x = np.array([r[m] for r in v]) * (100 if m == "within_100m" else 1)
            print(f"  {k:18s} {m:12s} {x.mean():7.1f} +/- {x.std(ddof=1):5.1f}")
    (RESULTS / "review13_missing_metrics.json").write_text(
        json.dumps({"runs": runs, "seeds": seeds, "tuned_params": tuned, "max_abs_rmse_diff_vs_saved_m": check},
                   indent=1))
    print("saved results/review13_missing_metrics.json")


if __name__ == "__main__":
    main()
