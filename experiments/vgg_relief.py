"""
E23. Does VGG get seamount/ridge HEIGHTS right? (H3 re-tested with a feature-scale metric; plan in
docs/report_notes.md 7.19, committed before running)

RMSE is dominated by large-scale error (E17), so here we look at local relief instead:
    relief(F) = F - mean of F over a 21x21-cell (~10 km) window, using test cells only (same support for truth
    and predictions). On seamount/ridge test cells (src.terrain class 1) we measure
      relief RMSE   = RMSE(relief(pred) - relief(true))
      amplitude     = least-squares slope of relief(pred) on relief(true)   (1 = right height, < 1 = flattened)
Models: LightGBM (primary) and ridge, all 12 features vs the same without VGG (vgg, vgg_s20).
Block split seeds 0-9. Also draws a ship-track profile across a seamount in a seed-0 test tile.

    python -m experiments.vgg_relief     # -> results/vgg_relief.json, figures/results_vgg_profile.png
"""
import matplotlib
matplotlib.use("Agg")
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np

from src.dataset import FEATURES, load_cells
from src.evaluate import save_runs
from src.split import CONFIRM_SEEDS, ROLE_TEST, ROLE_TRAIN, ROLE_VAL, SEEDS, load_labels, load_roles
from src.tabular_models import LGB_PARAMS, TRAIN_SAMPLE, VAL_SAMPLE, make_ridge, sample
from src.terrain import _nan_window_stats, load_classes

NO_VGG = [f for f in FEATURES if f not in ("vgg", "vgg_s20")]


def relief(grid):
    mean21, _ = _nan_window_stats(grid, 21, 100)
    return grid - mean21


def verdict(d):  # d > 0 means "VGG helps"
    wins = int((d > 0).sum())
    if wins == d.size:
        return "confirmed"
    if wins >= d.size - (2 if d.size >= 10 else 1) and d.mean() > d.std(ddof=1):
        return "supported"
    return "not confirmed"


def main():
    cells = load_cells()
    row, col = cells["row"], cells["col"]
    y = cells["depth"].astype("float64")
    depth, _, _ = load_labels()
    cls = load_classes()
    X = {"all": np.column_stack([cells[f] for f in FEATURES]).astype("float32"),
         "no VGG": np.column_stack([cells[f] for f in NO_VGG]).astype("float32")}
    res = {}  # (model, set) -> list of dict(relief_rmse, amplitude)
    seeds = list(SEEDS) + list(CONFIRM_SEEDS)
    profile_data = None
    for seed in seeds:
        role_grid = load_roles(seed)
        role = role_grid[row, col]
        rng = np.random.default_rng(seed)
        tr = sample(np.flatnonzero(role == ROLE_TRAIN), TRAIN_SAMPLE, rng)
        va = sample(np.flatnonzero(role == ROLE_VAL), VAL_SAMPLE, rng)
        te = np.flatnonzero(role == ROLE_TEST)
        test_grid = role_grid == ROLE_TEST
        true_grid = np.where(test_grid, depth, np.nan).astype("float64")
        r_true = relief(true_grid)
        sm = test_grid & (cls == 1) & np.isfinite(r_true)
        preds_seed = {}
        for name, Xs in X.items():
            ridge = make_ridge(0.01).fit(Xs[tr], y[tr])
            gbm = lgb.LGBMRegressor(random_state=seed, **LGB_PARAMS)
            gbm.fit(Xs[tr], y[tr], eval_set=[(Xs[va], y[va])], callbacks=[lgb.early_stopping(100, verbose=False)])
            for model, m in [("ridge", ridge), ("lgbm", gbm)]:
                pg = np.full(depth.shape, np.nan)
                pg[row[te], col[te]] = m.predict(Xs[te])
                r_pred = relief(pg)
                ok = sm & np.isfinite(r_pred)
                rt, rp = r_true[ok], r_pred[ok]
                res.setdefault((model, name), []).append({
                    "relief_rmse": float(np.sqrt(np.mean((rp - rt) ** 2))),
                    "amplitude": float(np.sum(rp * rt) / np.sum(rt * rt)),
                    "n_cells": int(ok.sum())})
                preds_seed[(model, name)] = pg
        print(f"seed {seed}: seamount test cells {sm.sum():,}; " + ", ".join(
            f"{m}/{s} relief RMSE {res[(m, s)][-1]['relief_rmse']:.0f} amp {res[(m, s)][-1]['amplitude']:.2f}"
            for (m, s) in res), flush=True)
        if seed == 0:
            profile_data = (true_grid, preds_seed, r_true, sm)

    out = {}
    for model in ("lgbm", "ridge"):
        a = np.array([r["relief_rmse"] for r in res[(model, "no VGG")]])
        b = np.array([r["relief_rmse"] for r in res[(model, "all")]])
        amp_a = np.array([r["amplitude"] for r in res[(model, "no VGG")]])
        amp_b = np.array([r["amplitude"] for r in res[(model, "all")]])
        d = a - b
        v = verdict(d)
        out[model] = {"relief_rmse_noVGG": a.round(1).tolist(), "relief_rmse_VGG": b.round(1).tolist(),
                      "amplitude_noVGG": amp_a.round(3).tolist(), "amplitude_VGG": amp_b.round(3).tolist(),
                      "verdict_V1": v}
        print(f"\n{model} ({'PRIMARY' if model == 'lgbm' else 'secondary'}): seamount relief RMSE without VGG "
              f"{a.mean():.0f} m, with VGG {b.mean():.0f} m; VGG lowers it by {d.mean():+.1f} m "
              f"(per seed {' '.join(f'{x:+.0f}' for x in d)}), in {(d > 0).sum()}/10 -> V1 {v.upper()}")
        print(f"   amplitude (1 = right height): without VGG {amp_a.mean():.2f}, with VGG {amp_b.mean():.2f} "
              f"(higher with VGG in {(amp_b > amp_a).sum()}/10)")

    # profile across a seamount/ridge in a seed-0 test tile, along its grid row: the highest-relief seamount
    # cell whose row is >= 80% covered by multibeam within +-40 cells (so the profile is not mostly gaps).
    # Gaps are left as breaks in the lines (no interpolation across unsurveyed cells).
    true_grid, preds_seed, r_true, sm = profile_data
    rr, cc = np.nonzero(sm)
    for k in np.argsort(r_true[rr, cc])[::-1]:
        r0, c0 = rr[k], cc[k]
        cols = np.arange(max(c0 - 40, 0), min(c0 + 40, true_grid.shape[1]))
        if np.isfinite(true_grid[r0, cols]).mean() >= 0.8:
            break
    x_km = (cols - c0) * 0.4787 * np.cos(np.radians(21.5))
    fig, ax = plt.subplots(figsize=(9, 4.2), constrained_layout=True)
    ax.plot(x_km, true_grid[r0, cols], "k-", lw=2, label="multibeam (truth)")
    ax.plot(x_km, preds_seed[("lgbm", "all")][r0, cols], "-", color="#d62828", label="LightGBM with VGG")
    ax.plot(x_km, preds_seed[("lgbm", "no VGG")][r0, cols], "--", color="#2f6fd0", label="LightGBM without VGG")
    ax.plot(x_km, preds_seed[("ridge", "no VGG")][r0, cols], ":", color="#555555", label="ridge without VGG")
    ax.set_xlabel("Distance along the row through the seamount (km)")
    ax.set_ylabel("Depth (m)")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    ax.set_title("Seed-0 test tile: profile across a seamount/ridge (gaps = unsurveyed); "
                 "all models flatten it", loc="left", fontsize=10)
    fig.savefig("figures/results_vgg_profile.png", dpi=150)
    print("saved figures/results_vgg_profile.png")
    save_runs("vgg_relief", {f"{m} | {s}": v for (m, s), v in res.items()}, seeds=seeds, summary=out)


if __name__ == "__main__":
    main()
