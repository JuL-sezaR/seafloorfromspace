"""
Exploratory error inspection (NOT a hypothesis test): in seed 8, adding VGG to the gravity-only LightGBM made
the error on locally elevated cells (E14 seamount/ridge class, TPI >= 100 m) worse by ~121 m. Seed 8 was
chosen AFTER that result was seen. Is the worsening concentrated in one test tile?

Retrains the two E14 LightGBM models of seed 8 exactly as src/h3.py (set A gravity only, set B + VGG; the
per-class RMSE must reproduce results/h3.json), then per test tile: seamount/ridge cells, RMSE without and
with VGG, mean signed error, and the tile's share of the total increase in squared error. Draws a profile
through the cell with the largest error increase in the tile that contributes most.

    python -m experiments.seed8_vgg     # -> results/seed8_vgg.json, figures/seed8_vgg_profile.png
"""
import json

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.ablation import GRAVITY
from src.dataset import load_cells
from src.evaluate import RESULTS
from src.split import ROLE_TEST, ROLE_TRAIN, ROLE_VAL, TILE_DEG, load_labels, load_roles
from src.tabular_models import LGB_PARAMS, TRAIN_SAMPLE, VAL_SAMPLE, sample
from src.terrain import load_classes

SEED = 8
SETS = {"A": GRAVITY, "B": GRAVITY + ["vgg", "vgg_s20"]}


def main():
    cells = load_cells()
    row, col = cells["row"], cells["col"]
    y = cells["depth"].astype("float64")
    depth, _, t = load_labels()
    cls_cells = load_classes()[row, col]
    role = load_roles(SEED)[row, col]
    rng = np.random.default_rng(SEED)
    tr = sample(np.flatnonzero(role == ROLE_TRAIN), TRAIN_SAMPLE, rng)
    va = sample(np.flatnonzero(role == ROLE_VAL), VAL_SAMPLE, rng)
    te = np.flatnonzero(role == ROLE_TEST)
    pred = {}
    for s, feats in SETS.items():
        X = np.column_stack([cells[f] for f in feats]).astype("float32")
        gbm = lgb.LGBMRegressor(random_state=SEED, **LGB_PARAMS)
        gbm.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], callbacks=[lgb.early_stopping(100, verbose=False)])
        pred[s] = gbm.predict(X[te])

    sm = cls_cells[te] == 1
    yt = y[te]
    rm = {s: float(np.sqrt(np.mean((pred[s][sm] - yt[sm]) ** 2))) for s in SETS}
    old = json.load(open(RESULTS / "h3.json"))["runs"]
    ref = {s: old[f"lgbm|{s}|seamount/ridge"][SEED] for s in SETS}
    print(f"seamount/ridge RMSE: A {rm['A']:.1f} (h3.json {ref['A']:.1f}), B {rm['B']:.1f} (h3.json {ref['B']:.1f})")

    lon = t.c + t.a * (col[te] + 0.5)
    lat = t.f + t.e * (row[te] + 0.5)
    tile = [(int(np.floor(a / TILE_DEG) * TILE_DEG), int(np.floor(b / TILE_DEG) * TILE_DEG)) for a, b in zip(lon, lat)]
    tile = np.array([f"{a}E{b}N" for a, b in tile])
    eA, eB = pred["A"] - yt, pred["B"] - yt
    dse = eB ** 2 - eA ** 2
    total = dse[sm].sum()
    rows = []
    for k in np.unique(tile[sm]):
        s = sm & (tile == k)
        rows.append(dict(tile=k, n=int(s.sum()), rmse_A=float(np.sqrt(np.mean(eA[s] ** 2))),
                         rmse_B=float(np.sqrt(np.mean(eB[s] ** 2))), bias_A=float(eA[s].mean()),
                         bias_B=float(eB[s].mean()), share_of_increase=float(dse[s].sum() / total)))
    rows.sort(key=lambda r: -r["share_of_increase"])
    print(f"\nseed {SEED}, seamount/ridge test cells per tile (bias = prediction - truth, negative = too deep):")
    print(f"{'tile':10s} {'cells':>6s} {'RMSE A':>7s} {'RMSE B':>7s} {'bias A':>7s} {'bias B':>7s} {'share':>6s}")
    for r in rows:
        print(f"{r['tile']:10s} {r['n']:6d} {r['rmse_A']:7.0f} {r['rmse_B']:7.0f} {r['bias_A']:+7.0f} "
              f"{r['bias_B']:+7.0f} {r['share_of_increase']:6.0%}")

    # profile through the cell with the largest error increase in the top tile
    top = rows[0]["tile"]
    cand = np.flatnonzero(sm & (tile == top))
    j = cand[np.argmax(dse[cand])]
    r0, c0 = row[te][j], col[te][j]
    grid = {s: np.full(depth.shape, np.nan) for s in SETS}
    for s in SETS:
        grid[s][row[te], col[te]] = pred[s]
    truth = np.where(load_roles(SEED) == ROLE_TEST, depth, np.nan)
    cols = np.arange(max(c0 - 60, 0), min(c0 + 60, depth.shape[1]))
    x = (cols - c0) * 0.4787 * np.cos(np.radians(lat[j]))
    fig, ax = plt.subplots(figsize=(9, 4.2), constrained_layout=True)
    ax.plot(x, truth[r0, cols], "k-", lw=2, label="multibeam (truth)")
    ax.plot(x, grid["A"][r0, cols], "--", color="#2f6fd0", label="LightGBM, gravity only")
    ax.plot(x, grid["B"][r0, cols], "-", color="#d62828", label="LightGBM, gravity + VGG")
    ax.set_xlabel("Distance along the row (km)")
    ax.set_ylabel("Depth (m)")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    ax.set_title(f"Seed {SEED}, tile {top}: row through the seamount/ridge cell with the largest error increase "
                 "(exploratory)", loc="left", fontsize=9)
    fig.savefig("figures/seed8_vgg_profile.png", dpi=150)
    print("saved figures/seed8_vgg_profile.png")
    (RESULTS / "seed8_vgg.json").write_text(json.dumps(dict(seed=SEED, seamount_rmse=rm, h3_reference=ref,
                                                            tiles=rows), indent=1))
    print("saved results/seed8_vgg.json")


if __name__ == "__main__":
    main()
