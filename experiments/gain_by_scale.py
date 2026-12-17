"""
E53. At which spatial scale does the MLP's gain over ridge sit? (plan in docs/report_notes.md 7.41, written before
running; descriptive). Saved test predictions of seeds 0-9; nothing is retrained.

(a) block RMSE: truth and prediction both averaged over k x k cells (blocks >= 25% test-covered, as src.resolution)
(b) error split at 15 and 30 km: between-block error (block means; not a sharp wavelength filter) and the
    within-block rest; over the
    cells of covered blocks, total^2 = long^2 + short^2.

    python -m experiments.gain_by_scale     # -> results/gain_by_scale.json
"""
import json

import numpy as np

from src.evaluate import RESULTS
from src.resolution import MIN_BLOCK_COVER, block_rmse
from src.split import CONFIRM_SEEDS, SEEDS, load_labels

MODELS = [("Classical", "main", "linear"), ("Ridge", "main", "ridge"), ("LightGBM", "main", "lgbm"),
          ("Ridge + MLP", "ctx", "pointwise"), ("Ridge + U-Net", "ctx", "unet")]
SCALES_KM = [0.5, 1, 2, 5, 10, 15, 30, 60]
CELL_KM = 0.48
SPLIT_KM = [15, 30]


def split_error(err, mask, k):
    """RMSE of the block-mean error (long) and of the remainder (short) over cells in covered blocks."""
    h, w = mask.shape
    H, W = h // k, w // k
    m = mask[:H * k, :W * k].reshape(H, k, W, k)
    e = np.where(m, err[:H * k, :W * k].reshape(H, k, W, k), 0.0)
    n = m.sum(axis=(1, 3))
    ok = n >= MIN_BLOCK_COVER * k * k
    mean = np.where(ok, e.sum(axis=(1, 3)) / np.maximum(n, 1), 0.0)
    cells = m & ok[:, None, :, None]
    long_part = np.broadcast_to(mean[:, None, :, None], m.shape)[cells]
    short_part = e[cells] - long_part
    total = e[cells]
    r = lambda a: float(np.sqrt(np.mean(a ** 2)))
    return {"total": r(total), "long": r(long_part), "short": r(short_part), "share_cells": float(cells.sum() / m.sum())}


def main():
    depth, _, _ = load_labels()
    h, w = depth.shape
    main_p = np.load(RESULTS / "main_preds.npz")
    ctx_p = np.load(RESULTS / "context_vs_pointwise_preds.npz")
    seeds = list(SEEDS) + list(CONFIRM_SEEDS)
    blk = {m: {s: [] for s in SCALES_KM} for m, _, _ in MODELS}
    spl = {m: {s: [] for s in SPLIT_KM} for m, _, _ in MODELS}
    for seed in seeds:
        flat = main_p[f"s{seed}_flat"]
        mask = np.zeros(h * w, bool)
        mask[flat] = True
        mask = mask.reshape(h, w)
        truth = depth.astype("float64")
        for m, src, key in MODELS:
            g = np.full(h * w, np.nan)
            g[flat] = (main_p if src == "main" else ctx_p)[f"s{seed}_{key}"]
            g = g.reshape(h, w)
            for s in SCALES_KM:
                blk[m][s].append(block_rmse(truth, g, mask, max(1, round(s / CELL_KM))))
            err = np.where(mask, g - truth, 0.0)
            for s in SPLIT_KM:
                spl[m][s].append(split_error(err, mask, round(s / CELL_KM)))
        print(f"seed {seed} done", flush=True)

    print("\n(a) block RMSE (m), mean over seeds 0-9")
    print(f"  {'scale':>7s} " + " ".join(f"{m:>14s}" for m, _, _ in MODELS) + "   ridge - MLP")
    out = {"block_rmse": {}, "split": {}, "seeds": seeds}
    for s in SCALES_KM:
        vals = {m: float(np.mean(blk[m][s])) for m, _, _ in MODELS}
        gain = np.array(blk["Ridge"][s]) - np.array(blk["Ridge + MLP"][s])
        out["block_rmse"][str(s)] = {**vals, "ridge_minus_mlp": float(gain.mean()),
                                     "mlp_better_seeds": int((gain > 0).sum())}
        print(f"  {s:5.1f}km " + " ".join(f"{vals[m]:14.0f}" for m, _, _ in MODELS)
              + f"   {gain.mean():+6.1f} ({(gain > 0).sum()}/10)")
    for s in SPLIT_KM:
        print(f"\n(b) error split at {s} km (RMSE, m; mean over seeds): total = sqrt(long^2 + short^2)")
        out["split"][str(s)] = {}
        for m, _, _ in MODELS:
            d = {k: float(np.mean([x[k] for x in spl[m][s]])) for k in ("total", "long", "short", "share_cells")}
            out["split"][str(s)][m] = d
            print(f"  {m:14s} total {d['total']:6.0f}  between-block {d['long']:6.0f}  within-block {d['short']:6.0f}"
                  f"  (cells in covered blocks {d['share_cells']:.0%})")
        r, p = out["split"][str(s)]["Ridge"], out["split"][str(s)]["Ridge + MLP"]
        print(f"  ridge - MLP: total {r['total'] - p['total']:+.1f}, long {r['long'] - p['long']:+.1f}, "
              f"short {r['short'] - p['short']:+.1f} m")
    (RESULTS / "gain_by_scale.json").write_text(json.dumps(out, indent=1))
    print("saved results/gain_by_scale.json")


if __name__ == "__main__":
    main()
