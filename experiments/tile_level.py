"""
Descriptive: does a model's average advantage spread over many test tiles, or come from a few large ones?
Ridge vs ridge + pointwise (1x1) MLP vs ridge + residual U-Net, from the E25 test predictions (seeds 0-9).

A 2-degree tile is a test tile in several seeds. Its repeats are pooled first (RMSE over all its test cells
in all seeds where it was a test tile), so every distinct tile counts once. Per model pair we report: tiles won,
median and tile-equal mean of the per-tile RMSE difference, and the cell-weighted difference. Tiles with few
labelled cells are noisy, so the same is repeated for tiles with >= 2,000 test cells per occurrence.

    python -m experiments.context_vs_pointwise   # first (writes results/context_vs_pointwise_preds.npz)
    python -m experiments.tile_level             # -> results/tile_level.json, figures/tile_level.png
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.context_vs_pointwise import PREDS
from src.evaluate import RESULTS
from src.split import CONFIRM_SEEDS, SEEDS, TILE_DEG, load_labels

MODELS = ("ridge", "pointwise", "unet")
LABEL = {"ridge": "ridge", "pointwise": "ridge + 1x1 MLP", "unet": "ridge + U-Net"}
PAIRS = [("pointwise", "ridge"), ("unet", "ridge"), ("unet", "pointwise")]
MIN_CELLS = 2000


def main():
    depth, _, t = load_labels()
    z = np.load(RESULTS / PREDS)
    h, w = depth.shape
    sse = {}   # tile -> model -> summed squared error
    n = {}     # tile -> cells (summed over occurrences)
    occ = {}   # tile -> number of seeds in which it was a test tile
    cell_sse = {m: 0.0 for m in MODELS}
    cell_n = 0
    for seed in list(SEEDS) + list(CONFIRM_SEEDS):
        flat = z[f"s{seed}_flat"]
        r, c = np.divmod(flat, w)
        truth = depth.ravel()[flat].astype("float64")
        lon = t.c + t.a * (c + 0.5)
        lat = t.f + t.e * (r + 0.5)
        key = (np.floor(lon / TILE_DEG) * TILE_DEG).astype(int) * 1000 + (np.floor(lat / TILE_DEG) * TILE_DEG).astype(int)
        err2 = {m: (z[f"s{seed}_{m}"].astype("float64") - truth) ** 2 for m in MODELS}
        for m in MODELS:
            cell_sse[m] += err2[m].sum()
        cell_n += flat.size
        for k in np.unique(key):
            s = key == k
            sse.setdefault(k, {m: 0.0 for m in MODELS})
            for m in MODELS:
                sse[k][m] += err2[m][s].sum()
            n[k] = n.get(k, 0) + int(s.sum())
            occ[k] = occ.get(k, 0) + 1

    tiles = sorted(sse)
    rmse = {m: np.array([np.sqrt(sse[k][m] / n[k]) for k in tiles]) for m in MODELS}
    per_occ = np.array([n[k] / occ[k] for k in tiles])
    big = per_occ >= MIN_CELLS
    cellw = {m: float(np.sqrt(cell_sse[m] / cell_n)) for m in MODELS}
    print(f"distinct test tiles: {len(tiles)} (>= {MIN_CELLS} cells per occurrence: {big.sum()}); "
          f"occurrences per tile {min(occ.values())}-{max(occ.values())}")
    print("cell-weighted RMSE over all seeds: " + ", ".join(f"{LABEL[m]} {cellw[m]:.1f}" for m in MODELS))
    out = {"n_tiles": len(tiles), "n_tiles_big": int(big.sum()), "cell_weighted_rmse": cellw, "pairs": {}}
    for a, b in PAIRS:
        res = {}
        for name, sel in (("all tiles", np.ones(len(tiles), bool)), (f">= {MIN_CELLS} cells", big)):
            d = rmse[a][sel] - rmse[b][sel]   # negative = a better
            res[name] = dict(tiles=int(sel.sum()), a_wins=int((d < 0).sum()), median_diff=float(np.median(d)),
                             tile_mean_diff=float(d.mean()))
            print(f"{LABEL[a]:16s} vs {LABEL[b]:16s} [{name:15s}]: {LABEL[a]} better in {(d < 0).sum()}/{sel.sum()} "
                  f"tiles; per-tile RMSE difference median {np.median(d):+.1f} m, tile-equal mean {d.mean():+.1f} m")
        res["cell_weighted_diff"] = cellw[a] - cellw[b]
        print(f"{'':36s} cell-weighted difference {cellw[a] - cellw[b]:+.1f} m")
        out["pairs"][f"{a} vs {b}"] = res
    out["tiles"] = [dict(tile=f"{k // 1000}E{k % 1000}N", occurrences=occ[k], cells=n[k],
                         **{f"rmse_{m}": float(rmse[m][i]) for m in MODELS}) for i, k in enumerate(tiles)]

    fig, axs = plt.subplots(1, 3, figsize=(13, 4.2), constrained_layout=True, sharey=True)
    for ax, (a, b) in zip(axs, PAIRS):
        d = rmse[a] - rmse[b]
        ax.scatter(per_occ, d, s=18, c=np.where(d < 0, "#2f6fd0", "#d62828"), alpha=0.8)
        ax.axhline(0, color="k", lw=0.8)
        ax.axvline(MIN_CELLS, color="k", lw=0.6, ls=":")
        ax.set_xscale("log")
        ax.set_xlabel("test cells per occurrence (log)")
        ax.set_title(f"{LABEL[a]} − {LABEL[b]}\n{LABEL[a]} better in {(d < 0).sum()}/{len(d)} tiles (blue)",
                     fontsize=9, loc="left")
        ax.grid(alpha=0.3)
    axs[0].set_ylabel("per-tile RMSE difference (m), repeats pooled")
    fig.suptitle("Tile-level comparison, seeds 0–9 (each distinct test tile counted once)", fontsize=10, x=0.01,
                 ha="left")
    fig.savefig("figures/tile_level.png", dpi=150)
    print("saved figures/tile_level.png")
    (RESULTS / "tile_level.json").write_text(json.dumps(out, indent=1))
    print("saved results/tile_level.json")


if __name__ == "__main__":
    main()
