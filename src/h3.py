"""
Hypothesis 3 by terrain class (plan: docs/report_notes.md section 7.11, committed before this ran).

For seeds 0-9: ridge and LightGBM with gravity-only inputs (set A) and with + VGG (set B), same protocol as
src.ablation. Per terrain class, the relative RMSE gain from VGG is G = (RMSE_A - RMSE_B) / RMSE_A;
the H3 statistic per seed is D = G_seamount/ridge - G_plain (H3 predicts D > 0). Primary model: LightGBM.

    python -m src.terrain     # once: data/terrain_480m.npz
    python -m src.h3          # -> results/h3.json
"""
import time

import lightgbm as lgb
import numpy as np

from src.ablation import GRAVITY, RIDGE_ALPHA
from src.dataset import load_cells
from src.evaluate import metrics, save_runs
from src.split import CONFIRM_SEEDS, ROLE_TEST, ROLE_TRAIN, ROLE_VAL, SEEDS, load_roles
from src.tabular_models import LGB_PARAMS, TRAIN_SAMPLE, VAL_SAMPLE, make_ridge, sample
from src.terrain import CLASS_NAMES, load_classes

SETS = {"A": GRAVITY, "B": GRAVITY + ["vgg", "vgg_s20"]}
CLASSES = {1: "seamount/ridge", 2: "slope/canyon", 3: "abyssal plain"}


def verdict(d):
    pos = int((d > 0).sum())
    if pos == d.size:
        return "confirmed"
    if pos >= d.size - (2 if d.size >= 10 else 1) and d.mean() > d.std(ddof=1):
        return "supported"
    return "not confirmed"


def main():
    cells = load_cells()
    row, col = cells["row"], cells["col"]
    y = cells["depth"].astype("float64")
    cls_cells = load_classes()[row, col]
    X = {k: np.column_stack([cells[f] for f in v]).astype("float32") for k, v in SETS.items()}

    rmse = {}  # (model, set, class name, seed) -> rmse
    for seed in list(SEEDS) + list(CONFIRM_SEEDS):
        t0 = time.time()
        role = load_roles(seed)[row, col]
        rng = np.random.default_rng(seed)
        tr = sample(np.flatnonzero(role == ROLE_TRAIN), TRAIN_SAMPLE, rng)
        va = sample(np.flatnonzero(role == ROLE_VAL), VAL_SAMPLE, rng)
        te = np.flatnonzero(role == ROLE_TEST)
        for s, Xs in X.items():
            preds = {"ridge": make_ridge(RIDGE_ALPHA).fit(Xs[tr], y[tr]).predict(Xs[te])}
            gbm = lgb.LGBMRegressor(random_state=seed, **LGB_PARAMS)
            gbm.fit(Xs[tr], y[tr], eval_set=[(Xs[va], y[va])], callbacks=[lgb.early_stopping(100, verbose=False)])
            preds["lgbm"] = gbm.predict(Xs[te])
            for m, p in preds.items():
                rmse[(m, s, "all", seed)] = metrics(y[te], p)["rmse"]
                for k, name in CLASSES.items():
                    sel = cls_cells[te] == k
                    rmse[(m, s, name, seed)] = metrics(y[te][sel], p[sel])["rmse"]
        print(f"seed {seed} done ({time.time() - t0:.0f} s)", flush=True)

    seeds = list(SEEDS) + list(CONFIRM_SEEDS)
    out = {}
    for m in ("lgbm", "ridge"):
        print(f"\n=== {m} ({'PRIMARY' if m == 'lgbm' else 'secondary'}) ===")
        gains = {}
        for name in ["all"] + list(CLASSES.values()):
            a = np.array([rmse[(m, "A", name, s)] for s in seeds])
            b = np.array([rmse[(m, "B", name, s)] for s in seeds])
            gains[name] = (a - b) / a
            print(f"  {name:15s} RMSE A {a.mean():6.0f}  B {b.mean():6.0f}  relative gain from VGG "
                  f"{gains[name].mean():+6.1%} (per seed {' '.join(f'{g:+.0%}' for g in gains[name])})")
        d = gains["seamount/ridge"] - gains["abyssal plain"]
        v = verdict(d)
        print(f"  D = G_seamount - G_plain: mean {d.mean():+.3f}, std {d.std(ddof=1):.3f}, "
              f"positive in {(d > 0).sum()}/{d.size} -> {v.upper()}")
        out[m] = {"gains": {k: g.round(4).tolist() for k, g in gains.items()}, "D": d.round(4).tolist(), "verdict": v}
    save_runs("h3", {f"{m}|{s}|{c}": [rmse[(m, s, c, sd)] for sd in seeds]
                     for (m, s, c, _) in {k[:3] + (0,) for k in rmse}}, seeds=seeds, h3=out)


if __name__ == "__main__":
    main()
