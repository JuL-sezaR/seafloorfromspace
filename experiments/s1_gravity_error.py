"""
S1. Gravity-error-aware models. The Sandwell & Smith gravity error grid is used only for error analysis (E16).
Does using it as an input (log of the error, a 13th column) or as a sample weight (err^-p, p chosen on validation,
clipped to the 5th-95th percentile of the training weights) help ridge and LightGBM?
Plan: docs/experiments_s.md (committed before running). Seeds 0-9. FEATURES is not changed.

    python -m experiments.s1_gravity_error     # -> results/s1_gravity_error.json
"""
import numpy as np
import rasterio

from experiments.s_common import ALL_SEEDS, draw_samples, fit_lgbm, fit_ridge, load_table, verdict
from src.evaluate import metrics, print_table, save_runs, summarize_runs
from src.split import DATA, load_roles

POWERS = (1.0, 2.0)
ERR_FLOOR = 1e-3                                   # keeps err^-p finite
BINS = ((0.0, 1.0), (1.0, 2.0), (2.0, 4.0), (4.0, np.inf))
NAMES = ("Ridge", "Ridge + input", "Ridge weighted", "LightGBM", "LightGBM + input", "LightGBM weighted")


def grav_err_at_cells(cells: dict) -> np.ndarray:
    """Gravity error (mGal) at the labelled cells, from data/grav_error_480m.tif."""
    with rasterio.open(DATA / "grav_error_480m.tif") as src:
        return src.read(1)[cells["row"], cells["col"]].astype("float32")


def inverse_error_weights(err: np.ndarray, power: float, train_idx: np.ndarray) -> np.ndarray:
    """err^-power, clipped to the 5th-95th percentile of the weights at train_idx, mean 1 over train_idx."""
    w = np.maximum(np.asarray(err, dtype="float64"), ERR_FLOOR) ** -power
    lo, hi = np.percentile(w[train_idx], [5, 95])
    w = np.clip(w, lo, hi)
    return w / w[train_idx].mean()


def _val_rmse(model, X, y, va):
    return metrics(y[va], model.predict(X[va]))["rmse"]


def main():
    X, y, cells = load_table()
    err = grav_err_at_cells(cells).astype("float64")
    X13 = np.column_stack([X, np.log(np.maximum(err, ERR_FLOOR))]).astype("float32")
    row, col = cells["row"], cells["col"]
    runs = {n: [] for n in NAMES}
    power = {"ridge": [], "lgbm": []}
    share, sse, cnt = [], {n: np.zeros(len(BINS)) for n in NAMES}, np.zeros(len(BINS))

    for seed in ALL_SEEDS:
        role = load_roles(seed)[row, col]
        tr, va, te = draw_samples(role, seed)
        W = {p: inverse_error_weights(err, p, tr) for p in POWERS}

        ridge, ridge_in = fit_ridge(X, y, tr), fit_ridge(X13, y, tr)
        rw = {p: fit_ridge(X, y, tr, W[p]) for p in POWERS}
        pr = min(POWERS, key=lambda p: _val_rmse(rw[p], X, y, va))
        gbm, gbm_in = fit_lgbm(X, y, tr, va, seed), fit_lgbm(X13, y, tr, va, seed)
        gw = {p: fit_lgbm(X, y, tr, va, seed, W[p]) for p in POWERS}
        pg = min(POWERS, key=lambda p: _val_rmse(gw[p], X, y, va))
        power["ridge"].append(pr)
        power["lgbm"].append(pg)

        preds = {"Ridge": ridge.predict(X[te]), "Ridge + input": ridge_in.predict(X13[te]),
                 "Ridge weighted": rw[pr].predict(X[te]), "LightGBM": gbm.predict(X[te]),
                 "LightGBM + input": gbm_in.predict(X13[te]), "LightGBM weighted": gw[pg].predict(X[te])}
        e_te = err[te]
        for k, (lo, hi) in enumerate(BINS):
            sel = (e_te >= lo) & (e_te < hi)
            cnt[k] += sel.sum()
            for n, p in preds.items():
                sse[n][k] += ((p[sel] - y[te][sel]) ** 2).sum()
        for n, p in preds.items():
            runs[n].append(metrics(y[te], p))
        gain = gbm_in.booster_.feature_importance("gain")
        share.append(float(gain[-1] / gain.sum()))
        if seed == 0:  # the plain models must reproduce M's saved seed-0 numbers
            assert abs(runs["Ridge"][0]["rmse"] - 342.1) < 0.05, runs["Ridge"][0]["rmse"]
            assert abs(runs["LightGBM"][0]["rmse"] - 364.8) < 0.05, runs["LightGBM"][0]["rmse"]
        print(f"seed {seed}: " + ", ".join(f"{n} {runs[n][-1]['rmse']:.1f}" for n in NAMES)
              + f"  (p ridge {pr:g}, lgbm {pg:g})", flush=True)

    print("\nTEST, seeds 0-9 (mean +/- std)")
    print_table({n: summarize_runs(v) for n, v in runs.items()})
    r = {n: np.array([m["rmse"] for m in v]) for n, v in runs.items()}
    claims = {}
    for label, base, var in (("G1", "Ridge", "Ridge + input"), ("G2", "LightGBM", "LightGBM + input"),
                             ("G3", "Ridge", "Ridge weighted"), ("G4", "LightGBM", "LightGBM weighted")):
        d = r[base] - r[var]
        v = verdict(d)
        claims[f"{label} {var} < {base}"] = {"rmse_base_minus_variant": d.round(2).tolist(), "verdict": v}
        print(f"{label} {var} < {base}: gain {d.mean():+.2f} m (per seed {' '.join(f'{x:+.1f}' for x in d)}), "
              f"better in {(d > 0).sum()}/10 -> {v.upper()}")

    bin_rmse = {n: [float(np.sqrt(s / c)) if c else None for s, c in zip(sse[n], cnt)] for n in NAMES}
    print("\npooled test RMSE by gravity-error bin (mGal); n cells:", [int(c) for c in cnt])
    for lo_hi, k in zip(BINS, range(len(BINS))):
        print(f"  [{lo_hi[0]:g}, {lo_hi[1]:g}): " + ", ".join(f"{n} {bin_rmse[n][k]:.0f}" for n in NAMES))
    print(f"LightGBM gain share of grav_err (mean over seeds): {np.mean(share):.1%}")
    save_runs("s1_gravity_error", runs, seeds=ALL_SEEDS, claims=claims, power_chosen=power,
              bins_mgal=[[lo, None if np.isinf(hi) else hi] for lo, hi in BINS], bin_n=[int(c) for c in cnt],
              bin_rmse_pooled=bin_rmse, lgbm_grav_err_gain_share=share)


def control():
    """Post-hoc control (added after seeing G2; exploratory, not part of the pre-registered claims).
    LightGBM + a SHUFFLED copy of log(grav_err) as the 13th column: how much does the extra column alone move the
    result (more columns change LightGBM's column subsampling)? -> results/s1_control.json"""
    X, y, cells = load_table()
    err = grav_err_at_cells(cells).astype("float64")
    shuffled = np.random.default_rng(0).permutation(np.log(np.maximum(err, ERR_FLOOR)))
    X13 = np.column_stack([X, shuffled]).astype("float32")
    runs = {"LightGBM": [], "LightGBM + shuffled column": []}
    for seed in ALL_SEEDS:
        role = load_roles(seed)[cells["row"], cells["col"]]
        tr, va, te = draw_samples(role, seed)
        runs["LightGBM"].append(metrics(y[te], fit_lgbm(X, y, tr, va, seed).predict(X[te])))
        runs["LightGBM + shuffled column"].append(metrics(y[te], fit_lgbm(X13, y, tr, va, seed).predict(X13[te])))
        print(f"seed {seed}: " + ", ".join(f"{n} {v[-1]['rmse']:.1f}" for n, v in runs.items()), flush=True)
    d = np.array([a["rmse"] - b["rmse"] for a, b in zip(runs["LightGBM"], runs["LightGBM + shuffled column"])])
    print(f"LightGBM - (LightGBM + shuffled column): mean {d.mean():+.2f} m, std {d.std(ddof=1):.2f}, "
          f"per seed {' '.join(f'{x:+.1f}' for x in d)}")
    save_runs("s1_control", runs, seeds=ALL_SEEDS, plain_minus_shuffled=d.round(2).tolist())


if __name__ == "__main__":
    import sys
    control() if "--control" in sys.argv else main()
