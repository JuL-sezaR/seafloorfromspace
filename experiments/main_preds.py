"""
Test-cell predictions of the main CPU models for seeds 0-9, saved once so that E31 (bootstrap) and E34 (error vs
distance) work from the same numbers. Same protocols as the scripts that produced the published results:
    classical linear   src/linear_baseline.py (sounding trend + a + k * g_bp)
    classical spline   experiments/spline_baseline.py (E24)
    ridge (all)        src/tabular_models.py, alpha 0.01
    ridge (geology)    experiments/geology_only.py (E21): distance to coast, sediment, age
    LightGBM (all)     src/tabular_models.py (LGB_PARAMS, early stopping on validation)
Writes results/main_preds.npz (not committed) and prints each model's per-seed RMSE so it can be checked
against the saved result files.

    python -m experiments.main_preds
"""
import lightgbm as lgb
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer

from src.dataset import FEATURES, load_cells
from src.evaluate import RESULTS, metrics
from src.linear_baseline import add_gravity, read, sounding_trend
from src.split import CONFIRM_SEEDS, ROLE_TEST, ROLE_TRAIN, ROLE_VAL, SEEDS, load_labels, load_roles
from src.tabular_models import LGB_PARAMS, TRAIN_SAMPLE, VAL_SAMPLE, make_ridge, sample

OUT = RESULTS / "main_preds.npz"
GEOLOGY = ["dist_coast", "sed", "age"]
MODELS = ("linear", "spline", "ridge", "ridge_geology", "lgbm")


def main():
    cells = load_cells()
    row, col = cells["row"], cells["col"]
    y = cells["depth"].astype("float64")
    X = np.column_stack([cells[f] for f in FEATURES]).astype("float32")
    Xg = np.column_stack([cells[f] for f in GEOLOGY]).astype("float32")
    depth, _, t = load_labels()
    depth = depth.astype("float64")
    g = read("grav_bp_480m.tif")
    w = depth.shape[1]
    out = {}
    for seed in list(SEEDS) + list(CONFIRM_SEEDS):
        role_grid = load_roles(seed)
        role = role_grid[row, col]
        rng = np.random.default_rng(seed)
        tr = sample(np.flatnonzero(role == ROLE_TRAIN), TRAIN_SAMPLE, rng)
        va = sample(np.flatnonzero(role == ROLE_VAL), VAL_SAMPLE, rng)
        te = np.flatnonzero(role == ROLE_TEST)
        p = {}
        trend = sounding_trend(depth, role_grid, t)
        lin, _ = add_gravity(depth, role_grid, trend, g)
        p["linear"] = lin[row[te], col[te]]
        train = role_grid == ROLE_TRAIN
        spl = make_pipeline(SplineTransformer(n_knots=10, degree=3, knots="quantile", extrapolation="linear"),
                            Ridge(alpha=1e-3))
        spl.fit(g[train].reshape(-1, 1), depth[train] - trend[train])
        p["spline"] = trend[row[te], col[te]] + spl.predict(g[row[te], col[te]].reshape(-1, 1))
        p["ridge"] = make_ridge(0.01).fit(X[tr], y[tr]).predict(X[te])
        p["ridge_geology"] = make_ridge(0.01).fit(Xg[tr], y[tr]).predict(Xg[te])
        gbm = lgb.LGBMRegressor(random_state=seed, **LGB_PARAMS)
        gbm.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], callbacks=[lgb.early_stopping(100, verbose=False)])
        p["lgbm"] = gbm.predict(X[te])
        out[f"s{seed}_flat"] = (row[te].astype("int64") * w + col[te]).astype("int64")
        for m in MODELS:
            out[f"s{seed}_{m}"] = p[m].astype("float32")
        print(f"seed {seed}: " + ", ".join(f"{m} {metrics(y[te], p[m])['rmse']:.1f}" for m in MODELS), flush=True)
    np.savez_compressed(OUT, **out)
    print("saved", OUT)


if __name__ == "__main__":
    main()
