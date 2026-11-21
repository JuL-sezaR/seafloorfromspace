"""
Confirmation on fresh split seeds 5-9 (plan: docs/report_notes.md section 7.9, committed before this ran).

All models use exactly the settings used on seeds 0-4; nothing is tuned here.

    python -m src.split --confirm     # once: builds splits/tiles_confirm.csv
    python -m src.confirm             # -> results/confirm.json
"""
import time

import lightgbm as lgb
import numpy as np
import torch

from src.cnn import GEOLOGY, INPUTS, MAX_EPOCHS, load_inputs, ridge_grid, train_one
from src.dataset import FEATURES, load_cells
from src.evaluate import metrics, print_table, save_runs, summarize_runs
from src.linear_baseline import fit_predict as linear_fit_predict
from src.linear_baseline import read
from src.split import CONFIRM_SEEDS, ROLE_TEST, ROLE_TRAIN, ROLE_VAL, load_labels, load_roles
from src.tabular_models import LGB_PARAMS, TRAIN_SAMPLE, VAL_SAMPLE, sample

M = ["Baseline 1", "Ridge (all)", "LightGBM (all)", "U-Net residual + geology",
     "Ridge (no sediment)", "U-Net residual + geology (no sediment)"]
CLAIMS = [  # (id, better model, reference model)
    ("C1", "Ridge (all)", "Baseline 1"),
    ("C2", "U-Net residual + geology", "Ridge (all)"),
    ("C3", "U-Net residual + geology", "LightGBM (all)"),
    ("C4", "U-Net residual + geology (no sediment)", "Ridge (no sediment)"),
    ("C5", "U-Net residual + geology (no sediment)", "Baseline 1"),
    ("C6", "Ridge (all)", "LightGBM (all)"),
]


def verdict(d):
    """d = paired RMSE differences (better - reference); rules fixed in the plan."""
    wins = int((d < 0).sum())
    if wins == d.size:
        return "confirmed"
    if wins == d.size - 1 and -d.mean() > d.std(ddof=1):
        return "supported"
    return "not confirmed"


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cells = load_cells()
    row, col = cells["row"], cells["col"]
    y = cells["depth"].astype("float64")
    X_all = np.column_stack([cells[f] for f in FEATURES]).astype("float32")
    depth, _, transform = load_labels()
    depth32 = depth.astype("float32")
    depth64 = depth.astype("float64")
    g_bp = read("grav_bp_480m.tif")
    x_geo = load_inputs(INPUTS + GEOLOGY)
    x_geo_nosed = load_inputs(INPUTS + tuple(g for g in GEOLOGY if not g.startswith("sed")))
    feats_nosed = [f for f in FEATURES if f != "sed"]

    runs = {m: [] for m in M}
    for seed in CONFIRM_SEEDS:
        t0 = time.time()
        role = load_roles(seed)
        role_c = role[row, col]
        test = role == ROLE_TEST

        base = linear_fit_predict(depth64, role, transform, g_bp)["sounding trend + k * g_bp"]
        runs["Baseline 1"].append(metrics(depth64[test], base[test]))

        ridge_all = ridge_grid(cells, role_c, seed, depth.shape)
        ridge_nosed = ridge_grid(cells, role_c, seed, depth.shape, feats_nosed)
        runs["Ridge (all)"].append(metrics(depth64[test], ridge_all[test]))
        runs["Ridge (no sediment)"].append(metrics(depth64[test], ridge_nosed[test]))

        rng = np.random.default_rng(seed)  # same sampling as src.tabular_models
        tr = sample(np.flatnonzero(role_c == ROLE_TRAIN), TRAIN_SAMPLE, rng)
        va = sample(np.flatnonzero(role_c == ROLE_VAL), VAL_SAMPLE, rng)
        te = np.flatnonzero(role_c == ROLE_TEST)
        gbm = lgb.LGBMRegressor(random_state=seed, **LGB_PARAMS)
        gbm.fit(X_all[tr], y[tr], eval_set=[(X_all[va], y[va])], callbacks=[lgb.early_stopping(100, verbose=False)])
        runs["LightGBM (all)"].append(metrics(y[te], gbm.predict(X_all[te])))

        for name, x, ridge in [("U-Net residual + geology", x_geo, ridge_all),
                               ("U-Net residual + geology (no sediment)", x_geo_nosed, ridge_nosed)]:
            pred, *_ = train_one("residual", seed, x, depth32, role, ridge, transform, device, MAX_EPOCHS)
            runs[name].append(metrics(depth64[test], pred[test]))

        print(f"seed {seed}: " + ", ".join(f"{m} {runs[m][-1]['rmse']:.0f}" for m in M)
              + f"  ({time.time() - t0:.0f} s)", flush=True)

    print(f"\nTEST cells, confirmation seeds {CONFIRM_SEEDS[0]}-{CONFIRM_SEEDS[-1]} (mean +/- std)")
    print_table({m: summarize_runs(runs[m]) for m in M})

    print("\nPre-registered claims (paired per seed; negative = first model better):")
    out = {}
    for cid, a, b in CLAIMS:
        d = np.array([p["rmse"] - q["rmse"] for p, q in zip(runs[a], runs[b])])
        v = verdict(d)
        out[cid] = {"better": a, "reference": b, "diffs": d.round(1).tolist(), "verdict": v}
        print(f"  {cid} {a} < {b}: mean {d.mean():+.1f} m, per seed {' '.join(f'{x:+.0f}' for x in d)}"
              f" -> {v.upper()}")
    save_runs("confirm", runs, seeds=list(CONFIRM_SEEDS), claims=out)


if __name__ == "__main__":
    main()
