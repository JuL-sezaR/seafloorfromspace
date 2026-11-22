"""
E31. Uncertainty of the main differences with tiles as the unit (cluster bootstrap). The 10 split seeds reuse the
same 70 tiles, so seeds are not independent; resampling distinct test tiles (with all their occurrences over
seeds 0-9) gives an interval that respects this. Plan: docs/report_notes.md 7.26, committed before running.

Statistic: pooled RMSE (all test cells of the resampled tiles over all seeds) of model a minus model b.
2,000 resamples of the distinct test tiles; 95% percentile interval.

    python -m experiments.main_preds              # first (results/main_preds.npz)
    python -m experiments.context_vs_pointwise    # first (results/context_vs_pointwise_preds.npz)
    python -m experiments.bootstrap_tiles         # -> results/bootstrap_tiles.json
"""
import json

import numpy as np

from src.evaluate import RESULTS
from src.split import CONFIRM_SEEDS, SEEDS, TILE_DEG, load_labels

PAIRS = [  # (a, b, what it measures); difference = RMSE(a) - RMSE(b), negative = a better
    ("ridge", "linear", "ML with all inputs vs classical (system)"),
    ("spline", "linear", "nonlinear gravity-depth relation, same inputs (E24)"),
    ("ridge", "ridge_geology", "value of gravity + VGG on top of geology (E21)"),
    ("lgbm", "ridge", "tree nonlinearity on the same 12 features (E5)"),
    ("pointwise", "ridge", "per-cell MLP correction on top of ridge (E25)"),
    ("unet", "ridge", "U-Net correction on top of ridge (E13/E25)"),
    ("unet", "pointwise", "spatial context: U-Net vs per-cell MLP (E25)"),
]
N_BOOT = 2000


def tiles_of(flat, w, t):
    r, c = np.divmod(flat, w)
    lon = t.c + t.a * (c + 0.5)
    lat = t.f + t.e * (r + 0.5)
    return (np.floor(lon / TILE_DEG) * TILE_DEG).astype(int) * 1000 + (np.floor(lat / TILE_DEG) * TILE_DEG).astype(int)


def load_all():
    a = np.load(RESULTS / "main_preds.npz")
    b = np.load(RESULTS / "context_vs_pointwise_preds.npz")
    preds = {}
    for seed in list(SEEDS) + list(CONFIRM_SEEDS):
        fa, fb = a[f"s{seed}_flat"], b[f"s{seed}_flat"]
        assert np.array_equal(fa, fb), f"seed {seed}: different test cells"
        preds[seed] = {"flat": fa, **{m: a[f"s{seed}_{m}"] for m in ("linear", "spline", "ridge", "ridge_geology", "lgbm")},
                       "pointwise": b[f"s{seed}_pointwise"], "unet": b[f"s{seed}_unet"]}
        assert np.allclose(preds[seed]["ridge"], b[f"s{seed}_ridge"], atol=0.05), f"seed {seed}: ridge differs"
    return preds


def main():
    depth, _, t = load_labels()
    w = depth.shape[1]
    preds = load_all()
    models = sorted({m for p in PAIRS for m in p[:2]})
    keys, sse, n = [], [], []
    for seed, p in preds.items():
        truth = depth.ravel()[p["flat"]].astype("float64")
        tl = tiles_of(p["flat"], w, t)
        for k in np.unique(tl):
            s = tl == k
            keys.append(k)
            n.append(s.sum())
            sse.append([((p[m][s].astype("float64") - truth[s]) ** 2).sum() for m in models])
    keys, sse, n = np.array(keys), np.array(sse), np.array(n, dtype="float64")
    tiles = np.unique(keys)
    T = len(tiles)
    # aggregate occurrences per distinct tile
    idx = np.searchsorted(tiles, keys)
    S = np.zeros((T, len(models)))
    N = np.zeros(T)
    np.add.at(S, idx, sse)
    np.add.at(N, idx, n)
    rng = np.random.default_rng(0)
    W = rng.multinomial(T, np.full(T, 1 / T), size=N_BOOT).astype("float64")   # (B, T) resample counts
    rm_boot = np.sqrt((W @ S) / (W @ N)[:, None])                                # (B, M)
    rm_all = np.sqrt(S.sum(0) / N.sum())
    out = {"n_tiles": int(T), "n_boot": N_BOOT, "pooled_rmse": dict(zip(models, rm_all.round(1).tolist())), "pairs": {}}
    print(f"{T} distinct test tiles over seeds 0-9; pooled RMSE: "
          + ", ".join(f"{m} {v:.1f}" for m, v in zip(models, rm_all)))
    for a, b, what in PAIRS:
        ia, ib = models.index(a), models.index(b)
        d = rm_all[ia] - rm_all[ib]
        db = rm_boot[:, ia] - rm_boot[:, ib]
        lo, hi = np.percentile(db, [2.5, 97.5])
        excl = "excludes 0" if (hi < 0 or lo > 0) else "includes 0"
        print(f"{a:10s} - {b:13s}: {d:+7.1f} m, 95% interval [{lo:+.1f}, {hi:+.1f}] ({excl}); "
              f"P(a better) {np.mean(db < 0):.2f}  -- {what}")
        out["pairs"][f"{a} - {b}"] = dict(diff=float(d), lo=float(lo), hi=float(hi), p_a_better=float(np.mean(db < 0)),
                                          excludes_zero=bool(hi < 0 or lo > 0), question=what)
    (RESULTS / "bootstrap_tiles.json").write_text(json.dumps(out, indent=1))
    print("saved results/bootstrap_tiles.json")


if __name__ == "__main__":
    main()
