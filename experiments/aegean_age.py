"""
E26. Does the transfer LightGBM (E20, 731 m in the Aegean) owe its skill to the missing-age pattern?
Plan: docs/report_notes.md 7.22, committed before running.

In E20, the 731 m (all features) and 1377 m (gravity + VGG + coast) LightGBM runs differ in BOTH age and
sediment. Here every other input is kept, and only the age information changes:
    no age        all features except age
    flag only     all features except age, plus a 0/1 "age missing" column
    age + flag    all features with age as is (NaN where missing; LightGBM routes missing values itself).
                  Same model as E20's "LightGBM (all)", so it should reproduce 731 m.
Each is trained ONCE on NW Africa seed 0 (same train/validation samples as E20) and scored on the same Aegean
test cells of Aegean seeds 0-4.

    python -m experiments.aegean_age     # -> results/aegean_age.json
"""
import lightgbm as lgb
import numpy as np

from experiments.aegean_prepare import AEG
from experiments.aegean_transfer import AEG_SEEDS, aegean_roles, read
from src.dataset import FEATURES, load_cells
from src.evaluate import metrics, print_table, save_runs, summarize_runs
from src.split import ROLE_TEST, ROLE_TRAIN, ROLE_VAL, load_roles
from src.tabular_models import LGB_PARAMS, TRAIN_SAMPLE, VAL_SAMPLE, sample

NO_AGE = [f for f in FEATURES if f != "age"]
VARIANTS = ("no age", "flag only", "age + flag")


def design(cells, variant):
    cols = [cells[f] for f in NO_AGE]
    if variant == "flag only":
        cols.append(np.isnan(cells["age"]).astype("float32"))
    elif variant == "age + flag":
        cols = [cells[f] for f in FEATURES]
    return np.column_stack(cols).astype("float32")


def main():
    nw = load_cells()
    role = load_roles(0)[nw["row"], nw["col"]]
    rng = np.random.default_rng(0)  # same RNG stream as experiments/aegean_transfer.py
    tr = sample(np.flatnonzero(role == ROLE_TRAIN), TRAIN_SAMPLE, rng)
    va = sample(np.flatnonzero(role == ROLE_VAL), VAL_SAMPLE, rng)
    te_nw = np.flatnonzero(role == ROLE_TEST)
    y = nw["depth"].astype("float64")

    ae = dict(np.load(AEG / "cells.npz"))
    yae = ae["depth"].astype("float64")
    depth = read(AEG, "depth_480m.tif")
    labelled = (read(AEG, "validfrac_480m.tif") >= 0.5) & np.isfinite(depth)
    tests = [np.flatnonzero(aegean_roles(depth, labelled, s)[ae["row"], ae["col"]] == ROLE_TEST) for s in AEG_SEEDS]

    runs, nw_test, preds = {}, {}, {}
    for v in VARIANTS:
        X = design(nw, v)
        gbm = lgb.LGBMRegressor(random_state=0, **LGB_PARAMS)
        gbm.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], callbacks=[lgb.early_stopping(100, verbose=False)])
        nw_test[v] = metrics(y[te_nw], gbm.predict(X[te_nw]))
        p = gbm.predict(design(ae, v))
        preds[v] = p
        runs[v] = [metrics(yae[te], p[te]) for te in tests]
        print(f"{v:10s}: NW Africa seed-0 test RMSE {nw_test[v]['rmse']:.0f} m; Aegean "
              + " ".join(f"{m['rmse']:.0f}" for m in runs[v]), flush=True)

    print("\nAegean test cells, seeds 0-4 (transfer, trained on NW Africa seed 0)")
    print_table({k: summarize_runs(v) for k, v in runs.items()})
    r = {k: np.array([m["rmse"] for m in v]) for k, v in runs.items()}
    d_flag = r["no age"] - r["flag only"]          # A6: flag only < no age  (> 0 = flag better)
    d_val = r["flag only"] - r["age + flag"]       # descriptive: what the age VALUES add beyond the flag
    wins = int((d_flag > 0).sum())
    v6 = ("confirmed" if wins == 5 else
          "supported" if wins == 4 and d_flag.mean() > d_flag.std(ddof=1) else "not confirmed")
    close = abs(d_val.mean()) <= 100
    print(f"A6 flag only < no age: {d_flag.mean():+.0f} m (per seed {' '.join(f'{x:+.0f}' for x in d_flag)}), "
          f"{wins}/5 -> {v6.upper()}")
    print(f"age values beyond the flag: RMSE(flag only) - RMSE(age + flag) = {d_val.mean():+.0f} m "
          f"(per seed {' '.join(f'{x:+.0f}' for x in d_val)}); within 100 m: {close}")
    print(f"missing-age explanation {'SUPPORTED' if v6 != 'not confirmed' and close else 'NOT SUPPORTED'} "
          f"(rule fixed in the plan: A6 confirmed/supported AND |mean value effect| <= 100 m)")
    miss = np.isnan(ae["age"])
    for v in VARIANTS:
        print(f"   {v:10s}: mean prediction where age missing {preds[v][miss].mean():.0f} m, "
              f"where present {preds[v][~miss].mean():.0f} m (Aegean labelled cells)")
    save_runs("aegean_age", runs, seeds=list(AEG_SEEDS), nw_africa_seed0_test=nw_test,
              claims={"A6 flag only < no age": {"diff_m": d_flag.round(1).tolist(), "verdict": v6},
                      "age values beyond flag": {"diff_m": d_val.round(1).tolist(), "within_100m": bool(close)}},
              explanation_supported=bool(v6 != "not confirmed" and close))


if __name__ == "__main__":
    main()
