"""
E60. Ridge + LightGBM on the ridge residual (plan: docs/report_notes.md 7.58, written before running).

Ridge (lambda 0.01) on the usual 600k sample, then LightGBM (default LGB_PARAMS) fitted to the ridge residual on
the same cells, early stopping on the residual of the usual 200k validation sample. Seeds 0-9, test cells.
Compared per seed with ridge and with ridge + MLP (results/context_vs_pointwise.json).

    python -m experiments.ridge_lgbm_residual      # -> results/ridge_lgbm_residual.json
"""
import json
import time

import lightgbm as lgb
import numpy as np

from src.dataset import FEATURES, load_cells
from src.evaluate import RESULTS
from src.split import CONFIRM_SEEDS, ROLE_TEST, ROLE_TRAIN, ROLE_VAL, SEEDS, load_roles
from src.tabular_models import LGB_PARAMS, TRAIN_SAMPLE, VAL_SAMPLE, make_ridge, sample


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def main():
    cells = load_cells()
    X = np.column_stack([cells[f] for f in FEATURES]).astype("float32")
    y = cells["depth"].astype("float64")
    seeds = list(SEEDS) + list(CONFIRM_SEEDS)
    res = {"ridge": [], "ridge + lgbm": []}
    for seed in seeds:
        t0 = time.time()
        role = load_roles(seed)[cells["row"], cells["col"]]
        rng = np.random.default_rng(seed)  # same draw as src.tabular_models
        tr = sample(np.flatnonzero(role == ROLE_TRAIN), TRAIN_SAMPLE, rng)
        va = sample(np.flatnonzero(role == ROLE_VAL), VAL_SAMPLE, rng)
        te = np.flatnonzero(role == ROLE_TEST)
        ridge = make_ridge(0.01).fit(X[tr], y[tr])
        p_tr, p_va, p_te = ridge.predict(X[tr]), ridge.predict(X[va]), ridge.predict(X[te])
        gbm = lgb.LGBMRegressor(random_state=seed, **LGB_PARAMS)
        gbm.fit(X[tr], y[tr] - p_tr, eval_set=[(X[va], y[va] - p_va)],
                callbacks=[lgb.early_stopping(100, verbose=False)])
        res["ridge"].append(rmse(p_te, y[te]))
        res["ridge + lgbm"].append(rmse(p_te + gbm.predict(X[te]), y[te]))
        print(f"seed {seed}: ridge {res['ridge'][-1]:.1f}, ridge + LightGBM {res['ridge + lgbm'][-1]:.1f} "
              f"({gbm.best_iteration_} trees, {time.time() - t0:.0f} s)", flush=True)
    cvp = json.load(open(RESULTS / "context_vs_pointwise.json"))
    assert cvp["seeds"] == seeds
    res["ridge + mlp"] = [r["rmse"] for r in cvp["runs"]["Ridge + pointwise MLP (1x1)"]]
    print("\ntest RMSE, seeds 0-9 (mean +/- std)")
    for k, v in res.items():
        print(f"  {k:14s} {np.mean(v):6.1f} +/- {np.std(v):5.1f}")
    pairs = {}
    for a, b in (("ridge", "ridge + lgbm"), ("ridge + lgbm", "ridge + mlp")):
        d = np.array(res[a]) - np.array(res[b])
        pairs[f"{a} minus {b}"] = {"mean": float(d.mean()), "std": float(d.std()), "positive": int((d > 0).sum())}
        print(f"  ({a}) - ({b}) = {d.mean():+.1f} +/- {d.std():.1f} m, positive in {(d > 0).sum()}/10")
    (RESULTS / "ridge_lgbm_residual.json").write_text(json.dumps({"per_seed": res, "pairs": pairs, "seeds": seeds},
                                                                 indent=1))
    print("saved results/ridge_lgbm_residual.json")


if __name__ == "__main__":
    main()
