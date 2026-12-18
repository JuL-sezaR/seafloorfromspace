"""
E56. LightGBM tuning on validation cells (plan: docs/report_notes.md 7.49, written before running).

One factor at a time around src.tabular_models.LGB_PARAMS, selection by mean RMSE on ALL validation cells of
seeds 0-4 (early stopping on the usual 200k validation sample). If a setting beats the default, the best value
of each improving factor is combined once more, and the selected setting is then run on the TEST cells of
seeds 0-9 next to ridge regression. The holdout seeds 10-14 are not used.

    python -m experiments.lgbm_tuning          # -> results/lgbm_tuning.json
"""
import json
import time

import lightgbm as lgb
import numpy as np

from src.dataset import FEATURES, load_cells
from src.evaluate import RESULTS
from src.split import CONFIRM_SEEDS, ROLE_TEST, ROLE_TRAIN, ROLE_VAL, SEEDS, load_roles
from src.tabular_models import LGB_PARAMS, TRAIN_SAMPLE, VAL_SAMPLE, make_ridge, sample

FACTORS = {"num_leaves": (31, 127), "min_child_samples": (50, 1000), "learning_rate": (0.02, 0.1),
           "colsample_bytree": (0.5, 1.0)}


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def fit(params, X, y, tr, va, seed):
    p = dict(LGB_PARAMS, **params)
    if p["learning_rate"] < 0.05:
        p["n_estimators"] = 6000
    gbm = lgb.LGBMRegressor(random_state=seed, **p)
    gbm.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], callbacks=[lgb.early_stopping(100, verbose=False)])
    return gbm


def split(cells, seed):
    role = load_roles(seed)[cells["row"], cells["col"]]
    rng = np.random.default_rng(seed)  # same draw as src.tabular_models
    tr = sample(np.flatnonzero(role == ROLE_TRAIN), TRAIN_SAMPLE, rng)
    va = sample(np.flatnonzero(role == ROLE_VAL), VAL_SAMPLE, rng)
    return tr, va, np.flatnonzero(role == ROLE_VAL), np.flatnonzero(role == ROLE_TEST)


def main():
    cells = load_cells()
    X = np.column_stack([cells[f] for f in FEATURES]).astype("float32")
    y = cells["depth"].astype("float64")
    configs = {"default": {}}
    for k, vals in FACTORS.items():
        for v in vals:
            configs[f"{k} {v}"] = {k: v}

    def validate(names):
        out = {}
        for seed in SEEDS:
            t0 = time.time()
            tr, va, va_all, _ = split(cells, seed)
            for name in names:
                gbm = fit(configs[name], X, y, tr, va, seed)
                out.setdefault(name, []).append(rmse(gbm.predict(X[va_all]), y[va_all]))
            print(f"  seed {seed}: " + ", ".join(f"{n} {out[n][-1]:.0f}" for n in names)
                  + f" ({time.time() - t0:.0f} s)", flush=True)
        return out

    print("validation RMSE, seeds", list(SEEDS))
    val = validate(list(configs))
    means = {n: float(np.mean(v)) for n, v in val.items()}
    for n, m in sorted(means.items(), key=lambda t: t[1]):
        print(f"  {n:24s} {m:7.1f} m")
    better = {}
    for k in FACTORS:
        cand = {f"{k} {v}": means[f"{k} {v}"] for v in FACTORS[k]}
        best = min(cand, key=cand.get)
        if cand[best] < means["default"]:
            better[k] = FACTORS[k][list(cand).index(best)]
    if len(better) > 1:
        configs["combined"] = better
        val.update(validate(["combined"]))
        means["combined"] = float(np.mean(val["combined"]))
        print(f"  combined {better}: {means['combined']:.1f} m")
    selected = min(means, key=means.get)
    print("selected:", selected, configs[selected])

    test = {}
    if selected != "default":
        for seed in list(SEEDS) + list(CONFIRM_SEEDS):
            t0 = time.time()
            tr, va, _, te = split(cells, seed)
            ridge = make_ridge(0.01).fit(X[tr], y[tr])
            for name in ("default", selected):
                gbm = fit(configs[name], X, y, tr, va, seed)
                test.setdefault(f"lgbm {name}", []).append(rmse(gbm.predict(X[te]), y[te]))
            test.setdefault("ridge", []).append(rmse(ridge.predict(X[te]), y[te]))
            print(f"  test seed {seed}: " + ", ".join(f"{k} {v[-1]:.0f}" for k, v in test.items())
                  + f" ({time.time() - t0:.0f} s)", flush=True)
        for k, v in test.items():
            print(f"  {k:28s} {np.mean(v):6.1f} +/- {np.std(v):5.1f} m")
        d = np.array(test["ridge"]) - np.array(test[f"lgbm {selected}"])
        print(f"  tuned LightGBM better than ridge in {int((d > 0).sum())}/10 seeds, mean gain {d.mean():+.1f} m")
    out = {"validation": val, "validation_mean": means, "configs": configs, "selected": selected, "test": test}
    (RESULTS / "lgbm_tuning.json").write_text(json.dumps(out, indent=1))
    print("saved results/lgbm_tuning.json")


if __name__ == "__main__":
    main()
