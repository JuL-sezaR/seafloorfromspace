"""
E46. Leave one geological input out (plan in docs/report_notes.md 7.38, written before running).

Ridge and LightGBM with all 12 inputs vs the same without distance to coast, without sediment, and without age
(one at a time); block split seeds 0-9, protocol of src/tabular_models.py. Value of input X for model M =
RMSE(without X) - RMSE(all), paired per seed. Rule: confirmed 10/10 > 0; supported >= 8/10 and mean > std.

    python -m experiments.geology_loo     # -> results/geology_loo.json
"""
import json

import lightgbm as lgb
import numpy as np

from src.dataset import FEATURES, load_cells
from src.evaluate import RESULTS, metrics
from src.split import CONFIRM_SEEDS, ROLE_TEST, ROLE_TRAIN, ROLE_VAL, SEEDS, load_roles
from src.tabular_models import LGB_PARAMS, TRAIN_SAMPLE, VAL_SAMPLE, make_ridge, sample

DROPS = {"all": None, "without distance to coast": "dist_coast", "without sediment": "sed", "without age": "age"}


def verdict(d):
    wins = int((d > 0).sum())
    if wins == d.size:
        return "confirmed"
    if wins >= d.size - 2 and d.mean() > d.std(ddof=1):
        return "supported"
    return "not confirmed"


def main():
    cells = load_cells()
    row, col = cells["row"], cells["col"]
    y = cells["depth"].astype("float64")
    X = np.column_stack([cells[f] for f in FEATURES]).astype("float32")
    seeds = list(SEEDS) + list(CONFIRM_SEEDS)
    rmse = {m: {k: [] for k in DROPS} for m in ("ridge", "lgbm")}
    for seed in seeds:
        role = load_roles(seed)[row, col]
        rng = np.random.default_rng(seed)
        tr = sample(np.flatnonzero(role == ROLE_TRAIN), TRAIN_SAMPLE, rng)
        va = sample(np.flatnonzero(role == ROLE_VAL), VAL_SAMPLE, rng)
        te = np.flatnonzero(role == ROLE_TEST)
        for name, drop in DROPS.items():
            cols = [i for i, f in enumerate(FEATURES) if f != drop]
            Xs = X[:, cols]
            ridge = make_ridge(0.01).fit(Xs[tr], y[tr])
            rmse["ridge"][name].append(metrics(y[te], ridge.predict(Xs[te]))["rmse"])
            gbm = lgb.LGBMRegressor(random_state=seed, **LGB_PARAMS)
            gbm.fit(Xs[tr], y[tr], eval_set=[(Xs[va], y[va])], callbacks=[lgb.early_stopping(100, verbose=False)])
            rmse["lgbm"][name].append(metrics(y[te], gbm.predict(Xs[te]))["rmse"])
        print(f"seed {seed}: " + "  ".join(f"{m} " + "/".join(f"{rmse[m][k][-1]:.0f}" for k in DROPS)
                                           for m in rmse), flush=True)

    # reproduction check against the saved all-input numbers (seeds 0-4 tabular_models, 5-9 confirm)
    tab = json.load(open(RESULTS / "tabular_models.json"))["runs"]
    conf = json.load(open(RESULTS / "confirm.json"))["runs"]
    saved = {"ridge": [r["rmse"] for r in tab["Ridge (all features)"]] + [r["rmse"] for r in conf["Ridge (all)"]],
             "lgbm": [r["rmse"] for r in tab["LightGBM (all features)"]] + [r["rmse"] for r in conf["LightGBM (all)"]]}
    check = {m: float(np.max(np.abs(np.array(rmse[m]["all"]) - np.array(saved[m])))) for m in rmse}
    print(f"\nall-input runs vs saved, max |difference| (m): {check}")

    out = {"seeds": seeds, "rmse": rmse, "reproduction_max_abs_diff_m": check, "claims": {}}
    print("\nvalue of each input = RMSE(without) - RMSE(all), mean ± std over seeds 0-9")
    for m in rmse:
        allr = np.array(rmse[m]["all"])
        print(f"  {m}: all {allr.mean():.1f} ± {allr.std(ddof=1):.1f} m")
        for name in list(DROPS)[1:]:
            d = np.array(rmse[m][name]) - allr
            v = verdict(d)
            out["claims"][f"{name.replace('without ', '')} helps {m}"] = {
                "diffs": d.round(1).tolist(), "mean": float(d.mean()), "std": float(d.std(ddof=1)),
                "seeds_helped": int((d > 0).sum()), "verdict": v}
            print(f"    {name:26s} {np.mean(rmse[m][name]):6.1f} m   value {d.mean():+7.1f} ± {d.std(ddof=1):5.1f}  "
                  f"helps in {(d > 0).sum()}/10 -> {v.upper()}")
    (RESULTS / "geology_loo.json").write_text(json.dumps(out, indent=1))
    print("saved results/geology_loo.json")


if __name__ == "__main__":
    main()
