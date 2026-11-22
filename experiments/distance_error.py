"""
E34. Error vs distance to the nearest training cell, for all main models (descriptive). E2 did this for the
classical method, ridge and LightGBM on seed 0 only. Here: seeds 0-9 pooled, classical method, ridge, LightGBM,
ridge + 1x1 MLP, ridge + U-Net, from the saved test predictions.
Distance: Euclidean distance transform of the training-cell mask, cells scaled to km at 21.5 N (approximate).

    python -m experiments.distance_error     # -> results/distance_error.json, figures/distance_error.png
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import distance_transform_edt

from experiments.bootstrap_tiles import load_all, tiles_of
from src.evaluate import RESULTS
from src.split import ROLE_TRAIN, load_labels, load_roles

BINS = [(16, 30), (30, 50), (50, 100), (100, 1e9)]
MODELS = {"linear": "classical method", "ridge": "ridge", "lgbm": "LightGBM", "pointwise": "ridge + 1x1 MLP",
          "unet": "ridge + U-Net"}
CELL_KM = 0.4787


def main():
    depth, _, _ = load_labels()
    preds = load_all()
    se = {m: np.zeros(len(BINS)) for m in MODELS}
    n = np.zeros(len(BINS))           # cell-split observations (a cell counts once per seed in which it is a test cell)
    ucells = [set() for _ in BINS]    # distinct cells
    utiles = [set() for _ in BINS]    # distinct 2-degree tiles
    _, _, t = load_labels()
    w = depth.shape[1]
    for seed, p in preds.items():
        train = load_roles(seed) == ROLE_TRAIN
        dist = distance_transform_edt(~train, sampling=(CELL_KM, CELL_KM * np.cos(np.radians(21.5))))
        d = dist.ravel()[p["flat"]]
        truth = depth.ravel()[p["flat"]].astype("float64")
        tl = tiles_of(p["flat"], w, t)
        for i, (lo, hi) in enumerate(BINS):
            s = (d >= lo) & (d < hi)
            n[i] += s.sum()
            ucells[i].update(p["flat"][s].tolist())
            utiles[i].update(np.unique(tl[s]).tolist())
            for m in MODELS:
                se[m][i] += ((p[m][s] - truth[s]) ** 2).sum()
        print(f"seed {seed} done", flush=True)
    rmse = {m: np.sqrt(se[m] / np.maximum(n, 1)) for m in MODELS}
    labels = [f"{lo}-{hi} km" if hi < 1e9 else f">= {lo} km" for lo, hi in BINS]
    nu = [len(s) for s in ucells]
    nt = [len(s) for s in utiles]
    print("\nRMSE pooled over all cell-split observations of seeds 0-9 (each observation weighted equally)")
    print(f"{'distance':12s} {'cell-split obs':>14s} {'distinct cells':>14s} {'tiles':>6s} "
          + " ".join(f"{MODELS[m]:>16s}" for m in MODELS))
    for i, lab in enumerate(labels):
        print(f"{lab:12s} {int(n[i]):14,d} {nu[i]:14,d} {nt[i]:6d} " + " ".join(f"{rmse[m][i]:16.0f}" for m in MODELS))
    fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    for m, c in zip(MODELS, ["#7f7f7f", "#2f6fd0", "#d62828", "#2a9d8f", "#9b5de5"]):
        ax.plot(range(len(BINS)), rmse[m], "-o", color=c, label=MODELS[m])
    ax.set_xticks(range(len(BINS)), [f"{l}\n({int(k):,} cell-split obs.)" for l, k in zip(labels, n)])
    ax.set_xlabel("Distance from the test cell to the nearest training cell")
    ax.set_ylabel("Test RMSE (m), seeds 0–9 pooled")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Error vs distance to training data, all main models (descriptive)", loc="left", fontsize=10)
    fig.savefig("figures/distance_error.png", dpi=150)
    out = {"bins": labels, "cell_split_observations": n.astype(int).tolist(), "distinct_cells": nu, "distinct_tiles": nt,
           "aggregation": "RMSE over all cell-split observations of seeds 0-9 pooled, each weighted equally",
           "rmse": {m: rmse[m].round(1).tolist() for m in MODELS}}
    (RESULTS / "distance_error.json").write_text(json.dumps(out, indent=1))
    print("saved results/distance_error.json, figures/distance_error.png")


if __name__ == "__main__":
    main()
