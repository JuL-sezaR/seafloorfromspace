"""
E36b. Test-error map for one pre-selected split (seed 0, the main split), same extent and colour scale as the
difference panel of E36. Every coloured cell is a seed-0 TEST cell, and its error (prediction - multibeam depth)
comes from models that did not train on it: the classical method, ridge and ridge + 1x1 MLP of seed 0
(results/main_preds.npz, results/context_vs_pointwise_preds.npz). Outlines show the seed-0 train / validation / test
tiles. This separates measured error (against ship soundings) from the agreement with GEBCO shown in E36.

    python -m experiments.test_error_map     # -> figures/test_error_map_seed0.png, results/test_error_map_seed0.json
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from experiments.bootstrap_tiles import load_all
from src.evaluate import RESULTS
from src.split import TILE_DEG, load_labels, read_tiles

SEED = 0
PANELS = {"linear": "classical method", "ridge": "ridge", "pointwise": "ridge + 1x1 MLP"}
EDGE = {"train": "#999999", "val": "#f77f00", "test": "black"}


def main():
    depth, _, t = load_labels()
    p = load_all()[SEED]
    flat = p["flat"]
    truth = depth.ravel()[flat].astype("float64")
    ext = [t.c, t.c + t.a * depth.shape[1], t.f + t.e * depth.shape[0], t.f]
    fig, axs = plt.subplots(1, 3, figsize=(15, 6.2), constrained_layout=True, sharey=True)
    stats = {}
    for ax, (m, label) in zip(axs, PANELS.items()):
        err = p[m].astype("float64") - truth
        g = np.full(depth.size, np.nan)
        g[flat] = err
        im = ax.imshow(g.reshape(depth.shape), extent=ext, cmap="RdBu", vmin=-1000, vmax=1000, interpolation="nearest")
        rmse = float(np.sqrt(np.mean(err ** 2)))
        stats[label] = {"rmse": rmse, "bias": float(err.mean()), "cells": int(flat.size)}
        for tile in read_tiles():
            role = tile[f"seed{SEED}"]
            ax.add_patch(Rectangle((float(tile["lon_min"]), float(tile["lat_min"])), TILE_DEG, TILE_DEG, fill=False,
                                   edgecolor=EDGE[role], lw=1.2 if role == "test" else 0.5))
        ax.set_title(f"{label}: seed-0 test error, RMSE {rmse:.0f} m", loc="left", fontsize=10)
        ax.set_xlabel("Longitude (°)")
        ax.set_xlim(ext[0], ext[1])
        ax.set_ylim(ext[2], ext[3])
    axs[0].set_ylabel("Latitude (°)")
    fig.colorbar(im, ax=axs, shrink=0.7, label="Prediction − multibeam (m); red: too deep")
    fig.suptitle("Measured test error on the seed-0 test tiles (black outlines; orange = validation, grey = training)",
                 fontsize=10, x=0.01, ha="left")
    fig.savefig("figures/test_error_map_seed0.png", dpi=130)
    (RESULTS / "test_error_map_seed0.json").write_text(json.dumps(stats, indent=1))
    for k, v in stats.items():
        print(f"{k:16s} RMSE {v['rmse']:.1f} m, bias {v['bias']:+.1f} m, {v['cells']:,} cells")
    print("saved figures/test_error_map_seed0.png")


if __name__ == "__main__":
    main()
