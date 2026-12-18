"""
E66. Age values versus the missing-age pattern off Northwest Africa, seeds 0-9 (third external review, 19 Dec 2026).

Same three designs as experiments/aegean_age.py, for ridge and LightGBM on the usual samples:
    no age        all features except age
    flag only     all features except age, plus a 0/1 "age missing" column
    age + flag    all features with age as is (ridge: median fill + indicator; LightGBM: native missing values)

    python -m experiments.review3_age_flag      # -> results/review3_age_flag.json
"""
import json
import time

import lightgbm as lgb
import numpy as np

from experiments.aegean_age import VARIANTS, design
from src.dataset import load_cells
from src.evaluate import RESULTS
from src.split import CONFIRM_SEEDS, ROLE_TEST, ROLE_TRAIN, ROLE_VAL, SEEDS, load_roles
from src.tabular_models import LGB_PARAMS, TRAIN_SAMPLE, VAL_SAMPLE, make_ridge, sample


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def main():
    cells = load_cells()
    y = cells["depth"].astype("float64")
    Xs = {v: design(cells, v) for v in VARIANTS}
    res = {f"{m} | {v}": [] for m in ("ridge", "lgbm") for v in VARIANTS}
    for seed in list(SEEDS) + list(CONFIRM_SEEDS):
        t0 = time.time()
        role = load_roles(seed)[cells["row"], cells["col"]]
        rng = np.random.default_rng(seed)
        tr = sample(np.flatnonzero(role == ROLE_TRAIN), TRAIN_SAMPLE, rng)
        va = sample(np.flatnonzero(role == ROLE_VAL), VAL_SAMPLE, rng)
        te = np.flatnonzero(role == ROLE_TEST)
        for v, X in Xs.items():
            res[f"ridge | {v}"].append(rmse(make_ridge(0.01).fit(X[tr], y[tr]).predict(X[te]), y[te]))
            gbm = lgb.LGBMRegressor(random_state=seed, **LGB_PARAMS)
            gbm.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], callbacks=[lgb.early_stopping(100, verbose=False)])
            res[f"lgbm | {v}"].append(rmse(gbm.predict(X[te]), y[te]))
        print(f"seed {seed}: " + ", ".join(f"{k} {v[-1]:.0f}" for k, v in res.items()) + f" ({time.time() - t0:.0f} s)",
              flush=True)
    pairs = {}
    for m in ("ridge", "lgbm"):
        a, f, n = (np.array(res[f"{m} | {v}"]) for v in ("age + flag", "flag only", "no age"))
        for name, d in (("flag only vs no age", n - f), ("age values beyond flag", f - a), ("age + flag vs no age", n - a)):
            pairs[f"{m}: {name}"] = {"mean": float(d.mean()), "std": float(d.std(ddof=1)), "wins": int((d > 0).sum())}
    for k, v in res.items():
        print(f"  {k:22s} {np.mean(v):6.1f} +/- {np.std(v, ddof=1):5.1f}")
    for k, v in pairs.items():
        print(f"  {k:34s} {v['mean']:+6.1f} +/- {v['std']:5.1f}, positive in {v['wins']}/10")
    (RESULTS / "review3_age_flag.json").write_text(json.dumps({"per_seed": res, "pairs": pairs}, indent=1))
    print("saved results/review3_age_flag.json")


if __name__ == "__main__":
    main()
