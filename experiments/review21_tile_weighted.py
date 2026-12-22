"""
Review 21 (post hoc, 22 Dec 2026). Do densely surveyed tiles dominate the results?

The RMSE of the report weights every test cell equally, and a labelled tile holds between about 100 and 127,000 cells.
Here every test tile counts equally: per seed, the squared error is averaged within each tile and then over tiles.
Models: classical method, ridge, LightGBM, ridge + MLP, ridge + U-Net from the saved test predictions, and ridge on
gravity and its gradient only (refitted, closed form). Development seeds 0-9 and holdout seeds 10-14.
A second version leaves out tiles with fewer than 2,000 test cells (as in experiments/tile_level.py).

Reading fixed before running: the conclusions stand if, with equal tile weights, (1) ridge still beats the classical
method and gravity-only ridge in at least 8 of 10 seeds, and (2) no other model is better than ridge by the rule of the
report (lower in every seed).

    python -m experiments.review21_tile_weighted     # -> results/review21_tile_weighted.json
"""
import json

import numpy as np

from src.dataset import FEATURES, load_cells
from src.evaluate import RESULTS
from src.split import CONFIRM_SEEDS, HOLDOUT_SEEDS, ROLE_TEST, ROLE_TRAIN, SEEDS, TILE_DEG, load_labels, load_roles
from src.tabular_models import TRAIN_SAMPLE, make_ridge, sample

GRAV = [f for f in FEATURES if f.startswith("grav") or f.startswith("vgg")]
MIN_CELLS = 2000


def main():
    depth, _, t = load_labels()
    w = depth.shape[1]
    cells = load_cells()
    y = cells["depth"].astype("float64")
    Xg = np.column_stack([cells[f] for f in GRAV]).astype("float32")
    pos = np.full(depth.size, -1, dtype="int64")
    pos[cells["row"].astype("int64") * w + cells["col"]] = np.arange(y.size)
    main_p, net_p, hold = (np.load(RESULTS / f"{n}.npz")
                           for n in ("main_preds", "context_vs_pointwise_preds", "holdout_preds"))
    out = {}
    for seed in list(SEEDS) + list(CONFIRM_SEEDS) + list(HOLDOUT_SEEDS):
        if seed in HOLDOUT_SEEDS:
            flat = hold[f"s{seed}_flat"]
            P = {m: hold[f"s{seed}_{m}"] for m in ("linear", "ridge", "lgbm", "pointwise", "unet")}
        else:
            flat = main_p[f"s{seed}_flat"]
            assert np.array_equal(flat, net_p[f"s{seed}_flat"])
            P = {m: main_p[f"s{seed}_{m}"] for m in ("linear", "ridge", "lgbm")}
            P |= {m: net_p[f"s{seed}_{m}"] for m in ("pointwise", "unet")}
        role = load_roles(seed)[cells["row"], cells["col"]]
        rng = np.random.default_rng(seed)
        tr = sample(np.flatnonzero(role == ROLE_TRAIN), TRAIN_SAMPLE, rng)
        i = pos[flat]
        assert (i >= 0).all() and (role[i] == ROLE_TEST).all()
        P["ridge_gravity"] = make_ridge(0.01).fit(Xg[tr], y[tr]).predict(Xg[i])
        r, c = np.divmod(flat, w)
        key = (np.floor((t.c + t.a * (c + 0.5)) / TILE_DEG) * 1000 + np.floor((t.f + t.e * (r + 0.5)) / TILE_DEG)).astype(int)
        _, inv, n = np.unique(key, return_inverse=True, return_counts=True)
        rec = {"tiles": int(n.size), "tiles_min_cells": int((n >= MIN_CELLS).sum()),
               "largest_tile_share": float(n.max() / n.sum())}
        for m, p in P.items():
            e2 = (p.astype("float64") - y[i]) ** 2
            tile_mse = np.bincount(inv, e2) / n
            rec[m] = {"cell": float(np.sqrt(e2.mean())), "tile": float(np.sqrt(tile_mse.mean())),
                      "tile_min": float(np.sqrt(tile_mse[n >= MIN_CELLS].mean()))}
        out[seed] = rec
    res = {"per_seed": out}
    for name, seeds in (("development", range(10)), ("holdout", range(10, 15))):
        print(f"\n{name}: tiles per seed {[out[s]['tiles'] for s in seeds]}, share of the largest tile "
              f"{[round(out[s]['largest_tile_share'], 2) for s in seeds]}")
        for weight in ("cell", "tile", "tile_min"):
            ref = np.array([out[s]["ridge"][weight] for s in seeds])
            for m in ("linear", "ridge_gravity", "ridge", "lgbm", "pointwise", "unet"):
                v = np.array([out[s][m][weight] for s in seeds])
                d = ref - v
                res[f"{name} {weight} {m}"] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)),
                                              "lower than ridge in": int((d > 0).sum()),
                                              "gain over ridge": float(d.mean()), "sd of gain": float(d.std(ddof=1))}
                print(f"  {weight:8s} {m:14s} {v.mean():7.1f} +/- {v.std(ddof=1):5.1f}   lower than ridge in "
                      f"{(d > 0).sum()}/{len(d)}   gain {d.mean():+7.1f} +/- {d.std(ddof=1):.1f}")
    (RESULTS / "review21_tile_weighted.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
