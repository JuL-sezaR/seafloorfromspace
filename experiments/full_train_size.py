"""
E58. Training size of ridge and LightGBM (plan: docs/report_notes.md 7.53, written before running).

Ridge (lambda 0.01) and LightGBM (default LGB_PARAMS) are trained per seed on the usual 600,000-cell sample and
on ALL training cells, and scored on all test cells of seeds 0-9. Early stopping uses the usual 200k validation
sample in both cases. The holdout seeds 10-14 are not used.

    python -m experiments.full_train_size          # -> results/full_train_size.json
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
    res = {}
    n_train = []
    for seed in list(SEEDS) + list(CONFIRM_SEEDS):
        t0 = time.time()
        role = load_roles(seed)[cells["row"], cells["col"]]
        rng = np.random.default_rng(seed)  # same draw as src.tabular_models
        all_tr = np.flatnonzero(role == ROLE_TRAIN)
        tr = sample(all_tr, TRAIN_SAMPLE, rng)
        va = sample(np.flatnonzero(role == ROLE_VAL), VAL_SAMPLE, rng)
        te = np.flatnonzero(role == ROLE_TEST)
        n_train.append(int(all_tr.size))
        for size, idx in (("600k", tr), ("all", all_tr)):
            ridge = make_ridge(0.01).fit(X[idx], y[idx])
            res.setdefault(f"ridge {size}", []).append(rmse(ridge.predict(X[te]), y[te]))
            gbm = lgb.LGBMRegressor(random_state=seed, **LGB_PARAMS)
            gbm.fit(X[idx], y[idx], eval_set=[(X[va], y[va])], callbacks=[lgb.early_stopping(100, verbose=False)])
            res.setdefault(f"lgbm {size}", []).append(rmse(gbm.predict(X[te]), y[te]))
        print(f"seed {seed} ({all_tr.size} train cells): " + ", ".join(f"{k} {v[-1]:.1f}" for k, v in res.items())
              + f" ({time.time() - t0:.0f} s)", flush=True)
    summary = {}
    for model in ("ridge", "lgbm"):
        a, b = np.array(res[f"{model} 600k"]), np.array(res[f"{model} all"])
        d = b - a
        summary[model] = {"600k": float(a.mean()), "all": float(b.mean()), "diff_mean": float(d.mean()),
                          "diff_std": float(d.std()), "seeds_lower_with_all": int((d < 0).sum())}
        print(f"{model}: 600k {a.mean():.1f} +/- {a.std():.1f}, all {b.mean():.1f} +/- {b.std():.1f}, "
              f"all - 600k {d.mean():+.1f} +/- {d.std():.1f} m, lower with all in {(d < 0).sum()}/10 seeds")
    out = {"per_seed": res, "n_train": n_train, "summary": summary}
    (RESULTS / "full_train_size.json").write_text(json.dumps(out, indent=1))
    print("saved results/full_train_size.json")


if __name__ == "__main__":
    main()
