"""
E65. Ridge + LightGBM (E60) and tuned LightGBM (E33) on the latitude bands and on the holdout seeds 10-14
(third external review, 19 Dec 2026). POST HOC: the holdout was run once with the frozen protocol
(results/holdout.json); these two models were added after it and are reported as follow-ups only.

Same settings as the development runs: ridge alpha 0.01 on the 600k sample, LightGBM on the ridge residual with
LGB_PARAMS and early stopping on the residual of the 200k validation sample; tuned LightGBM with the combined
setting of results/lgbm_tuning.json. Bands: experiments.leave_region_out.band_roles (validation seed = fold index).

    python -m experiments.review3_two_stage_posthoc      # -> results/review3_two_stage_posthoc.json
"""
import json
import time

import lightgbm as lgb
import numpy as np

from experiments.leave_region_out import FOLDS, band_roles
from src.dataset import FEATURES, load_cells
from src.evaluate import RESULTS
from src.split import HOLDOUT_SEEDS, ROLE_TEST, ROLE_TRAIN, ROLE_VAL, load_labels, load_roles
from src.tabular_models import LGB_PARAMS, TRAIN_SAMPLE, VAL_SAMPLE, make_ridge, sample

TUNED = {**LGB_PARAMS, **json.load(open(RESULTS / "lgbm_tuning.json"))["configs"]["combined"]}


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def run(X, y, role, seed):
    rng = np.random.default_rng(seed)  # same draw as src.tabular_models
    tr = sample(np.flatnonzero(role == ROLE_TRAIN), TRAIN_SAMPLE, rng)
    va = sample(np.flatnonzero(role == ROLE_VAL), VAL_SAMPLE, rng)
    te = np.flatnonzero(role == ROLE_TEST)
    ridge = make_ridge(0.01).fit(X[tr], y[tr])
    p_tr, p_va, p_te = ridge.predict(X[tr]), ridge.predict(X[va]), ridge.predict(X[te])
    two = lgb.LGBMRegressor(random_state=seed, **LGB_PARAMS)
    two.fit(X[tr], y[tr] - p_tr, eval_set=[(X[va], y[va] - p_va)], callbacks=[lgb.early_stopping(100, verbose=False)])
    tuned = lgb.LGBMRegressor(random_state=seed, **TUNED)
    tuned.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], callbacks=[lgb.early_stopping(100, verbose=False)])
    return {"ridge": rmse(p_te, y[te]), "ridge + lgbm": rmse(p_te + two.predict(X[te]), y[te]),
            "lgbm tuned": rmse(tuned.predict(X[te]), y[te])}


def main():
    cells = load_cells()
    row, col = cells["row"], cells["col"]
    X = np.column_stack([cells[f] for f in FEATURES]).astype("float32")
    y = cells["depth"].astype("float64")
    depth, labelled, transform = load_labels()
    out = {"bands": {}, "holdout": {}, "tuned_params": TUNED}
    for k, (fold, band) in enumerate(FOLDS.items()):
        t0 = time.time()
        role = band_roles(depth, labelled, transform, band, seed=k)[row, col]
        out["bands"][fold] = run(X, y, role, k)
        print(f"{fold}: " + ", ".join(f"{m} {v:.1f}" for m, v in out["bands"][fold].items())
              + f"  ({time.time() - t0:.0f} s)", flush=True)
    for seed in HOLDOUT_SEEDS:
        t0 = time.time()
        role = load_roles(seed)[row, col]
        out["holdout"][seed] = run(X, y, role, seed)
        print(f"holdout seed {seed}: " + ", ".join(f"{m} {v:.1f}" for m, v in out["holdout"][seed].items())
              + f"  ({time.time() - t0:.0f} s)", flush=True)
    h = json.load(open(RESULTS / "holdout.json"))["runs"]
    saved_ridge = [r["rmse"] if isinstance(r, dict) else r for r in h["ridge"]]
    got_ridge = [out["holdout"][s]["ridge"] for s in HOLDOUT_SEEDS]
    print("ridge on holdout matches results/holdout.json:", np.allclose(saved_ridge, got_ridge, atol=0.5),
          [round(a - b, 2) for a, b in zip(got_ridge, saved_ridge)])
    summary = {}
    for part in ("bands", "holdout"):
        for m in ("ridge", "ridge + lgbm", "lgbm tuned"):
            v = np.array([r[m] for r in out[part].values()])
            summary[f"{part} | {m}"] = {"mean": float(v.mean()), "std": float(v.std(ddof=1))}
        for m in ("ridge + lgbm", "lgbm tuned"):
            d = np.array([r["ridge"] - r[m] for r in out[part].values()])
            summary[f"{part} | gain of {m} over ridge"] = {"mean": float(d.mean()), "std": float(d.std(ddof=1)),
                                                          "wins": int((d > 0).sum()), "n": int(d.size)}
    for k, v in summary.items():
        print(f"  {k:40s} " + ", ".join(f"{a} {b:.1f}" if isinstance(b, float) else f"{a} {b}" for a, b in v.items()))
    out["summary"] = summary
    (RESULTS / "review3_two_stage_posthoc.json").write_text(json.dumps(out, indent=1, default=str))
    print("saved results/review3_two_stage_posthoc.json")


if __name__ == "__main__":
    main()
