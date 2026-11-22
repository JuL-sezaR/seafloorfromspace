"""
E35. Which inputs does each model rely on? (descriptive; complements the ablation E6 and geology-only E21 for the
second half of the research question, "which inputs contribute most").

(a) Ridge: standardised coefficients (m per standard deviation of the input), mean and std over seeds 0-9.
(b) Grouped permutation importance on VALIDATION cells (200,000 sampled), seeds 0-9, ridge and LightGBM:
    increase in RMSE when one input group is shuffled (all columns of the group with the same permutation).
    Groups: gravity (7 features), VGG (2), distance to coast, sediment, age.

    python -m experiments.importance     # -> results/importance.json
"""
import json

import lightgbm as lgb
import numpy as np

from src.dataset import FEATURES, load_cells
from src.evaluate import RESULTS
from src.split import CONFIRM_SEEDS, ROLE_TRAIN, ROLE_VAL, SEEDS, load_roles
from src.tabular_models import LGB_PARAMS, TRAIN_SAMPLE, VAL_SAMPLE, make_ridge, sample

GROUPS = {"gravity": [f for f in FEATURES if f.startswith("grav")], "VGG": ["vgg", "vgg_s20"],
          "distance to coast": ["dist_coast"], "sediment": ["sed"], "age": ["age"]}


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def main():
    cells = load_cells()
    row, col = cells["row"], cells["col"]
    y = cells["depth"].astype("float64")
    X = np.column_stack([cells[f] for f in FEATURES]).astype("float32")
    seeds = list(SEEDS) + list(CONFIRM_SEEDS)
    coefs, perm = [], {"ridge": {g: [] for g in GROUPS}, "lgbm": {g: [] for g in GROUPS}}
    names = None
    for seed in seeds:
        role = load_roles(seed)[row, col]
        rng = np.random.default_rng(seed)
        tr = sample(np.flatnonzero(role == ROLE_TRAIN), TRAIN_SAMPLE, rng)
        va = sample(np.flatnonzero(role == ROLE_VAL), VAL_SAMPLE, rng)
        ridge = make_ridge(0.01).fit(X[tr], y[tr])
        imp = ridge.named_steps["simpleimputer"]
        names = FEATURES + [f"{FEATURES[i]} missing" for i in imp.indicator_.features_]
        coefs.append(ridge.named_steps["ridge"].coef_)
        gbm = lgb.LGBMRegressor(random_state=seed, **LGB_PARAMS)
        gbm.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], callbacks=[lgb.early_stopping(100, verbose=False)])
        prng = np.random.default_rng(1000 + seed)
        for mname, m in (("ridge", ridge), ("lgbm", gbm)):
            base = rmse(m.predict(X[va]), y[va])
            for g, feats in GROUPS.items():
                Xp = X[va].copy()
                order = prng.permutation(va.size)
                for f in feats:
                    j = FEATURES.index(f)
                    Xp[:, j] = Xp[order, j]
                perm[mname][g].append(rmse(m.predict(Xp), y[va]) - base)
        print(f"seed {seed} done", flush=True)
    C = np.array(coefs)
    print("\n(a) ridge standardised coefficients (m per std of the input), seeds 0-9: mean ± std")
    order = np.argsort(-np.abs(C.mean(0)))
    for i in order:
        print(f"   {names[i]:18s} {C[:, i].mean():+8.1f} ± {C[:, i].std(ddof=1):6.1f}")
    print("\n(b) permutation importance on validation cells: RMSE increase (m), mean ± std over seeds 0-9")
    for mname in perm:
        print(f"   {mname}: " + ", ".join(f"{g} {np.mean(v):+.0f} ± {np.std(v, ddof=1):.0f}" for g, v in perm[mname].items()))
    out = {"ridge_coef": {names[i]: [float(C[:, i].mean()), float(C[:, i].std(ddof=1))] for i in range(len(names))},
           "permutation": {m: {g: [float(np.mean(v)), float(np.std(v, ddof=1))] for g, v in d.items()}
                           for m, d in perm.items()}, "seeds": seeds}
    (RESULTS / "importance.json").write_text(json.dumps(out, indent=1))
    print("saved results/importance.json")


if __name__ == "__main__":
    main()
