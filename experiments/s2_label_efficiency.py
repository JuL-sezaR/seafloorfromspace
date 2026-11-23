"""
S2. Label-efficiency curve: test RMSE of the classical method, ridge, LightGBM and ridge + 1x1 MLP as a function
of the share of TRAINING TILES kept (10, 25, 50, 100%). Validation, test and the buffer are unchanged, so every
fraction is scored on the same test cells; a dropped training tile is removed from training entirely (its cells
get the buffer role), including from Baseline 1's sounding trend.
Plan: docs/experiments_s.md (committed before running). Seeds 0-9; the U-Net (secondary) runs on seeds 0-4 at 25%
and 100% with --unet.

    python -m experiments.s2_label_efficiency [--unet]     # -> results/s2_label_efficiency.json,
                                                           #    figures/s2_label_efficiency.png
"""
import sys
from functools import lru_cache

import numpy as np

from experiments.s_common import ALL_SEEDS, draw_samples, fit_lgbm, fit_ridge, load_table, verdict
from src.evaluate import metrics, print_table, save_runs, summarize_runs
from src.split import ROLE_BUFFER, ROLE_TEST, ROLE_TRAIN, cell_lonlat, load_labels, load_roles, tile_corner

FRACTIONS = (0.1, 0.25, 0.5, 1.0)
UNET_FRACTIONS, UNET_SEEDS = (0.25, 1.0), (0, 1, 2, 3, 4)
EQUIV_M = 10.0                       # L2: ridge at 50% within +/-10 m of ridge at 100%
LABEL = {"baseline1": "Baseline 1", "ridge": "Ridge", "lgbm": "LightGBM", "pointwise": "Ridge + 1x1 MLP",
         "unet": "Ridge + U-Net"}


def tile_grid(transform, shape) -> np.ndarray:
    """int64 grid of 2-degree tile ids (one integer per south-west corner) for every cell."""
    lon, lat = cell_lonlat(transform, shape)
    lo, la = tile_corner(lon, lat)
    return ((lo + 180) * 1000 + (la + 90)).astype("int64")


def subset_train_tiles(role: np.ndarray, tiles: np.ndarray, seed: int, fraction: float) -> np.ndarray:
    """Copy of role in which the train cells of dropped tiles get the buffer role. Tiles are ordered by a seeded
    permutation, so the subsets for increasing fractions are nested."""
    train_tiles = np.unique(tiles[role == ROLE_TRAIN])
    keep = np.random.default_rng(10_000 + seed).permutation(train_tiles)[:max(1, round(fraction * train_tiles.size))]
    out = role.copy()
    out[(role == ROLE_TRAIN) & ~np.isin(tiles, keep)] = ROLE_BUFFER
    return out


@lru_cache(maxsize=1)
def _context():
    """Everything that does not depend on the seed or the fraction (loaded once)."""
    from src.linear_baseline import read
    X, y, cells = load_table()
    depth, _, transform = load_labels()
    return {"X": X, "y": y, "cells": cells, "depth": depth.astype("float32"), "transform": transform,
            "g_bp": read("grav_bp_480m.tif"), "tiles": tile_grid(transform, depth.shape)}


def run_seed(seed: int, fraction: float, models: tuple) -> dict:
    """Test metrics per model name ('baseline1', 'ridge', 'lgbm', 'pointwise', 'unet') for one seed/fraction."""
    c = _context()
    role_full = load_roles(seed)
    role = subset_train_tiles(role_full, c["tiles"], seed, fraction)
    row, col = c["cells"]["row"], c["cells"]["col"]
    tr, va, te = draw_samples(role[row, col], seed)
    X, y = c["X"], c["y"]
    out = {}
    if "baseline1" in models:
        from src.linear_baseline import fit_predict
        base = fit_predict(c["depth"].astype("float64"), role, c["transform"], c["g_bp"])["sounding trend + k * g_bp"]
        out["baseline1"] = metrics(y[te], base[row[te], col[te]])
    if "ridge" in models:
        out["ridge"] = metrics(y[te], fit_ridge(X, y, tr).predict(X[te]))
    if "lgbm" in models:
        out["lgbm"] = metrics(y[te], fit_lgbm(X, y, tr, va, seed).predict(X[te]))
    for arch in ("pointwise", "unet"):
        if arch in models:
            out[arch] = _residual_net(arch, seed, role, c)
    return out


def _residual_net(arch: str, seed: int, role: np.ndarray, c: dict) -> dict:
    import torch

    import src.cnn as cnn
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_raw = _x_raw()
    cells = c["cells"]
    ridge = cnn.ridge_grid(cells, role[cells["row"], cells["col"]], seed, c["depth"].shape)
    pred = cnn.train_one("residual", seed, x_raw, c["depth"], role, ridge, c["transform"], device, cnn.MAX_EPOCHS,
                         return_model=True, arch=arch)[0]
    test = role == ROLE_TEST
    return metrics(c["depth"][test], pred[test])


@lru_cache(maxsize=1)
def _x_raw():
    import src.cnn as cnn
    return cnn.load_inputs(cnn.INPUTS + cnn.GEOLOGY)


def claim_l2(d: np.ndarray) -> str:
    """d = |RMSE(ridge@50%) - RMSE(ridge@100%)| per seed: confirmed 10/10 within 10 m, supported >= 8/10."""
    n = int((d < EQUIV_M).sum())
    return "confirmed" if n == d.size else "supported" if n >= d.size - 2 else "not confirmed"


def _plot(runs, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    for m in ("baseline1", "lgbm", "ridge", "pointwise", "unet"):
        pts = [(f, [r["rmse"] for r in runs[f"{LABEL[m]} @ {f:g}"]]) for f in FRACTIONS if f"{LABEL[m]} @ {f:g}" in runs]
        if pts:
            ax.errorbar([f for f, _ in pts], [np.mean(v) for _, v in pts], [np.std(v, ddof=1) for _, v in pts],
                        marker="o", capsize=3, label=LABEL[m])
    ax.set_xscale("log")
    ax.set_xticks(FRACTIONS, [f"{int(f * 100)}%" for f in FRACTIONS])
    ax.set_xlabel("share of training tiles kept")
    ax.set_ylabel("test RMSE (m), mean ± std over seeds")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main(unet: bool = False):
    from src.evaluate import RESULTS
    runs: dict[str, list] = {}
    for seed in ALL_SEEDS:
        for f in FRACTIONS:
            models = ["baseline1", "ridge", "lgbm", "pointwise"]
            if unet and seed in UNET_SEEDS and f in UNET_FRACTIONS:
                models.append("unet")
            res = run_seed(seed, f, tuple(models))
            for m, r in res.items():
                runs.setdefault(f"{LABEL[m]} @ {f:g}", []).append(r)
            print(f"seed {seed} @ {f:g}: " + ", ".join(f"{m} {r['rmse']:.0f}" for m, r in res.items()), flush=True)
        if seed == 0:  # the 100% runs must reproduce M's saved seed-0 numbers
            assert abs(runs["Ridge @ 1"][0]["rmse"] - 342.1) < 0.05 and abs(runs["Baseline 1 @ 1"][0]["rmse"] - 912.7) < 0.05

    print("\nTEST RMSE, seeds 0-9 (mean +/- std)")
    print_table({k: summarize_runs(v) for k, v in runs.items()})
    r = {k: np.array([m["rmse"] for m in v]) for k, v in runs.items()}
    d1 = r["Baseline 1 @ 1"] - r["Ridge @ 0.25"]
    d2 = np.abs(r["Ridge @ 0.5"] - r["Ridge @ 1"])
    claims = {"L1 ridge@25% < Baseline 1@100%": {"rmse_baseline100_minus_ridge25": d1.round(1).tolist(), "verdict": verdict(d1)},
              "L2 ridge@50% within 10 m of ridge@100%": {"abs_diff": d2.round(1).tolist(), "verdict": claim_l2(d2)}}
    for k, v in claims.items():
        print(f"{k}: {v['verdict'].upper()}  ({v.get('rmse_baseline100_minus_ridge25', v.get('abs_diff'))})")
    save_runs("s2_label_efficiency", runs, seeds=ALL_SEEDS, claims=claims, fractions=list(FRACTIONS))
    _plot(runs, RESULTS.parent / "figures" / "s2_label_efficiency.png")


if __name__ == "__main__":
    main(unet="--unet" in sys.argv)
