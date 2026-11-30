"""
E32. Label noise, as far as the data allow. The labels are 480 m means of a multibeam compilation from 6
echosounder systems over 35 years, but the gridded compilation carries no cruise, year or system per cell, so
those cannot be separated. What the grid does carry is validfrac: the share of the 480 m cell covered by
multibeam pixels (0.5-1 for labelled cells). A cell built from fewer pixels is a noisier label.
Plan: docs/report_notes.md 7.26, committed before running.

(a) Descriptive: test RMSE by validfrac bin for the classical method, ridge, ridge + 1x1 MLP and ridge + U-Net
    (seeds 0-9, from the saved predictions).
(b) Weighted training: ridge and LightGBM with sample weight = validfrac vs unweighted, same samples, seeds 0-9.
    Claims W1 (ridge) and W2 (LightGBM): weighted < unweighted (confirmed 10/10; supported >= 8/10 and mean > std).

    python -m experiments.label_noise     # -> results/label_noise.json
"""
import lightgbm as lgb
import numpy as np

from experiments.bootstrap_tiles import load_all
from src.dataset import FEATURES, load_cells
from src.evaluate import metrics, save_runs
from src.split import CONFIRM_SEEDS, ROLE_TEST, ROLE_TRAIN, ROLE_VAL, SEEDS, load_labels, load_roles
from src.tabular_models import LGB_PARAMS, TRAIN_SAMPLE, VAL_SAMPLE, make_ridge, sample

BINS = [(0.5, 0.6), (0.6, 0.8), (0.8, 0.95), (0.95, 1.01)]


def verdict(d):  # d > 0 = weighted better
    wins = int((d > 0).sum())
    if wins == d.size:
        return "confirmed"
    if wins >= d.size - (2 if d.size >= 10 else 1) and d.mean() > d.std(ddof=1):
        return "supported"
    return "not confirmed"


def main():
    depth, _, _ = load_labels()
    from src.linear_baseline import read
    vf_grid = read("validfrac_480m.tif")
    preds = load_all()
    print("(a) test RMSE by validfrac bin, seeds 0-9 pooled")
    table = {}
    for m in ("linear", "ridge", "pointwise", "unet"):
        row = []
        for lo, hi in BINS:
            se, n = 0.0, 0
            for p in preds.values():
                vf = vf_grid.ravel()[p["flat"]]
                s = (vf >= lo) & (vf < hi)
                truth = depth.ravel()[p["flat"]][s].astype("float64")
                se += ((p[m][s] - truth) ** 2).sum()
                n += int(s.sum())
            row.append((float(np.sqrt(se / n)), n))
        table[m] = row
        print(f"  {m:10s} " + "  ".join(f"[{lo:.2f},{min(hi, 1):.2f}) {r:6.1f} m (n {k:,})" for (lo, hi), (r, k) in zip(BINS, row)))

    print("\n(b) weighted training (weight = validfrac)")
    cells = load_cells()
    row_, col_ = cells["row"], cells["col"]
    y = cells["depth"].astype("float64")
    X = np.column_stack([cells[f] for f in FEATURES]).astype("float32")
    wts = cells["validfrac"].astype("float64")
    runs = {k: [] for k in ("ridge", "ridge weighted", "lgbm", "lgbm weighted")}
    for seed in list(SEEDS) + list(CONFIRM_SEEDS):
        role = load_roles(seed)[row_, col_]
        rng = np.random.default_rng(seed)
        tr = sample(np.flatnonzero(role == ROLE_TRAIN), TRAIN_SAMPLE, rng)
        va = sample(np.flatnonzero(role == ROLE_VAL), VAL_SAMPLE, rng)
        te = np.flatnonzero(role == ROLE_TEST)
        runs["ridge"].append(metrics(y[te], make_ridge(0.01).fit(X[tr], y[tr]).predict(X[te])))
        rw = make_ridge(0.01).fit(X[tr], y[tr], ridge__sample_weight=wts[tr])
        runs["ridge weighted"].append(metrics(y[te], rw.predict(X[te])))
        for name, sw in (("lgbm", None), ("lgbm weighted", wts[tr])):
            gbm = lgb.LGBMRegressor(random_state=seed, **LGB_PARAMS)
            gbm.fit(X[tr], y[tr], sample_weight=sw, eval_set=[(X[va], y[va])],
                    callbacks=[lgb.early_stopping(100, verbose=False)])
            runs[name].append(metrics(y[te], gbm.predict(X[te])))
        print(f"  seed {seed}: " + ", ".join(f"{k} {v[-1]['rmse']:.1f}" for k, v in runs.items()), flush=True)
    claims = {}
    for base, label in (("ridge", "W1"), ("lgbm", "W2")):
        d = np.array([a["rmse"] - b["rmse"] for a, b in zip(runs[base], runs[f"{base} weighted"])])
        v = verdict(d)
        claims[f"{label} {base} weighted < unweighted"] = {"unweighted_minus_weighted": d.round(2).tolist(), "verdict": v}
        print(f"{label} {base}: unweighted - weighted = {d.mean():+.2f} m (per seed {' '.join(f'{x:+.1f}' for x in d)}), "
              f"weighted better in {(d > 0).sum()}/10 -> {v.upper()}")
    save_runs("label_noise", runs, seeds=list(SEEDS) + list(CONFIRM_SEEDS), claims=claims,
              by_validfrac={m: [{"bin": list(b), "rmse": r, "n": k} for b, (r, k) in zip(BINS, row)]
                            for m, row in table.items()})


if __name__ == "__main__":
    main()
