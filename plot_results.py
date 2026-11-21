"""
Result figures for the report, drawn from the saved experiment outputs:

    results/tabular_models.json, results/predictions_seed0_test.npz   (python -m src.tabular_models)
    results/ablation.json                                             (python -m src.ablation)
    results/split_comparison.json                                     (python -m src.split_comparison)
    results/cnn.json (learning curves)                                (python -m src.cnn)

Writes figures/results_*.png. Run from the repo root:
    uv run python plot_results.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from scipy.ndimage import distance_transform_edt

from src.dataset import load_cells
from src.evaluate import RESULTS, load_runs, metrics
from src.split import DATA, ROLE_TEST, ROLE_TRAIN, load_labels, load_roles

FIGS = Path("figures")
C = {"Baseline 1": "#7f7f7f", "Ridge": "#2f6fd0", "LightGBM": "#d62828", "GEBCO": "#2a9d8f"}
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": 0.3, "font.size": 10})


def rmse_list(runs):
    return np.array([r["rmse"] for r in runs])


def save(fig, name):
    fig.savefig(FIGS / name, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved", FIGS / name)


# ---------------------------------------------------------------- 1. main result
tab = load_runs("tabular_models")["runs"]
C["U-Net"] = "#6a4c93"
models = [("Baseline 1", tab["Baseline 1: classical linear"]), ("Ridge", tab["Ridge (all features)"]),
          ("LightGBM", tab["LightGBM (all features)"])]
ticks = ["Baseline 1\n(classical linear)", "Ridge\n(all features)", "LightGBM\n(all features)"]
if (RESULTS / "cnn_geology.json").exists():
    models.append(("U-Net", load_runs("cnn_geology")["runs"]["U-Net residual + geology channels"]))
    ticks.append("U-Net residual\n+ geology*")
k = len(models)
fig, ax = plt.subplots(figsize=(2.2 * k + 0.8, 4.6))
vals = np.array([rmse_list(r) for _, r in models])
for s in range(vals.shape[1]):
    ax.plot(range(k), vals[:, s], color="0.75", lw=1, zorder=1)
for i, (label, _) in enumerate(models):
    ax.scatter(np.full(vals.shape[1], i), vals[i], color=C[label], s=28, zorder=2)
    ax.errorbar(i + 0.18, vals[i].mean(), yerr=vals[i].std(ddof=1), fmt="o", color=C[label],
                ms=8, capsize=4, zorder=3)
    ax.annotate(f"{vals[i].mean():.0f} ± {vals[i].std(ddof=1):.0f} m", (i + 0.25, vals[i].mean()),
                fontsize=9, va="center")
ax.set_xticks(range(k), ticks)
ax.set_xlim(-0.4, k - 0.1)
if k == 4:
    ax.text(0.0, -0.22, "* designed after earlier test results were seen; channels include GlobSed sediment "
            "(possible leakage)", transform=ax.transAxes, fontsize=8, color="0.35")
ax.set_ylabel("Test RMSE (m)")
ax.set_title("Test RMSE on held-out 2° tiles (dots = seeds 0–4, lines pair the same seed)", fontsize=10, loc="left")
save(fig, "results_main_models.png")

# ---------------------------------------------------- 2. error vs distance (seed 0)
cells = load_cells()
pred = np.load(RESULTS / "predictions_seed0_test.npz")
idx = pred["idx"]
y = cells["depth"][idx].astype("float64")
role = load_roles(0)
km_x = 0.4787 * np.cos(np.radians(21.5))
dist = distance_transform_edt(role != ROLE_TRAIN, sampling=(0.4787, km_x))[cells["row"][idx], cells["col"][idx]]
edges = [16, 30, 60, 100, np.inf]
bins = ["16–30", "30–60", "60–100", "> 100"]
which = np.digitize(dist, edges[1:-1])
fig, ax = plt.subplots(figsize=(7, 4.4))
w = 0.26
for j, (label, key) in enumerate([("Baseline 1", "baseline1"), ("Ridge", "ridge"), ("LightGBM", "lgbm")]):
    r = [metrics(y[which == b], pred[key][which == b])["rmse"] for b in range(len(bins))]
    ax.bar(np.arange(len(bins)) + (j - 1) * w, r, w, color=C[label], label=label)
counts = [np.mean(which == b) for b in range(len(bins))]
ax.set_xticks(range(len(bins)), [f"{b} km\n({c:.0%} of test cells)" for b, c in zip(bins, counts)])
ax.set_xlabel("Distance from test cell to the nearest training cell")
ax.set_ylabel("Test RMSE (m)")
ax.legend(frameon=False)
ax.set_title("Error grows with distance from training data (seed 0)", fontsize=10, loc="left")
save(fig, "results_error_vs_distance.png")

# ------------------------------------------------------------------ 3. ablation
abl = load_runs("ablation")
sets = list(abl["sets"])
fig, ax = plt.subplots(figsize=(8, 4.8))
for label, key, dx in [("Ridge", "ridge", -0.08), ("LightGBM", "lgbm", 0.08)]:
    v = np.array([rmse_list(abl["runs"][f"{s} | {key}"]) for s in sets])
    x = np.arange(len(sets)) + dx
    for s in range(v.shape[1]):
        ax.scatter(x, v[:, s], color=C[label], s=10, alpha=0.45)
    ax.plot(x, v.mean(axis=1), "-o", color=C[label], label=label, ms=6)
base = rmse_list(tab["Baseline 1: classical linear"]).mean()
ax.axhline(base, color=C["Baseline 1"], ls="--", lw=1.2)
ax.text(len(sets) - 0.6, base + 15, f"Baseline 1 ({base:.0f} m)", color=C["Baseline 1"], ha="right", fontsize=9)
ax.set_xticks(range(len(sets)), ["gravity\nonly", "+ VGG", "+ distance\nto coast", "+ sediment*",
                                 "+ crustal age\n(all inputs)"])
ax.text(0.0, -0.2, "* GlobSed may contain bathymetry information (possible leakage, see text)",
        transform=ax.transAxes, fontsize=8, color="0.35")
ax.set_ylabel("Test RMSE (m)")
ax.set_ylim(0, None)
ax.legend(frameon=False)
ax.set_title("Input ablation: inputs added left to right (lines = mean, dots = seeds 0–4)", fontsize=10, loc="left")
save(fig, "results_ablation.png")

# --------------------------------------------------------- 4. random vs block
sc = load_runs("split_comparison")["runs"]
names = ["Baseline 1", "Ridge (all)", "LightGBM (all)", "LightGBM (gravity only)"]
colors = [C["Baseline 1"], C["Ridge"], C["LightGBM"], "#f4a261"]
fig, ax = plt.subplots(figsize=(8.5, 4.8))
for i, (n, col) in enumerate(zip(names, colors)):
    b, r = rmse_list(sc[f"{n} | block"]), rmse_list(sc[f"{n} | random"])
    for s in range(b.size):
        ax.plot([i - 0.15, i + 0.15], [b[s], r[s]], color=col, alpha=0.45, lw=1)
    ax.scatter(np.full(b.size, i - 0.15), b, color=col, marker="s", s=22)
    ax.scatter(np.full(r.size, i + 0.15), r, color=col, marker="o", s=22, facecolor="white")
    ax.annotate(f"{b.mean() / r.mean():.1f}×", (i, max(b.max(), r.max()) + 40), ha="center", fontsize=10,
                fontweight="bold", color=col)
ax.scatter([], [], marker="s", color="k", label="block split (2° tiles, 16 km buffer)")
ax.scatter([], [], marker="o", color="k", facecolor="white", label="random cell split")
ax.set_xticks(range(len(names)), ["Baseline 1", "Ridge\n(all inputs)", "LightGBM\n(all inputs)", "LightGBM\n(gravity only)"])
ax.set_ylabel("Test RMSE (m)")
top = max(rmse_list(sc[f"{n} | block"]).max() for n in names)
ax.set_ylim(0, top * 1.15)
ax.legend(frameon=False, loc="upper left")
ax.set_title("Random splits flatter every model that can use neighbours\n"
             "(numbers = block RMSE ÷ random RMSE; lines join the same seed)", fontsize=10, loc="left")
save(fig, "results_random_vs_block.png")

# ---------------------------------------------------------------- 5. GEBCO / TID
with rasterio.open(DATA / "gebco_480m.tif") as src:
    gebco = src.read(1)[cells["row"], cells["col"]].astype("float64")
measured = cells["tid_measured"] >= 0.5
test0 = role[cells["row"], cells["col"]] == ROLE_TEST
groups = [("all test cells", test0), ("TID: directly measured", test0 & measured),
          ("TID: not measured", test0 & ~measured)]
fig, ax = plt.subplots(figsize=(6.5, 4))
r = [metrics(cells["depth"][g], gebco[g])["rmse"] for _, g in groups]
bars = ax.bar(range(3), r, color=[C["GEBCO"], "#52b69a", "#99d98c"])
for b_, v, (_, g) in zip(bars, r, groups):
    ax.text(b_.get_x() + b_.get_width() / 2, v + 2, f"{v:.0f} m\n({g.sum():,} cells)", ha="center", fontsize=9)
ax.set_xticks(range(3), [g for g, _ in groups])
ax.set_ylabel("RMSE vs our multibeam labels (m)")
ax.set_ylim(0, max(r) * 1.3)
ax.set_title(f"GEBCO_2026 vs our labels on seed-0 test cells, split by its TID grid\n"
             f"({measured.mean():.0%} of all labelled cells are 'directly measured' in GEBCO)", fontsize=10, loc="left")
save(fig, "results_gebco_tid.png")

# ------------------------------------------------------------ 6. error maps
depth, _, t = load_labels()
rr, cc = cells["row"][idx], cells["col"][idx]
xlim, ylim = (-26.2, -21.8), (15.8, 18.2)
c0, c1 = int((xlim[0] - t.c) / t.a), int((xlim[1] - t.c) / t.a)
r0, r1 = int((ylim[1] - t.f) / t.e), int((ylim[0] - t.f) / t.e)
ext = [t.c + c0 * t.a, t.c + c1 * t.a, t.f + r1 * t.e, t.f + r0 * t.e]


def grid_of(values):
    g = np.full(depth.shape, np.nan, dtype="float32")
    g[rr, cc] = values
    return g[r0:r1, c0:c1]


panels = [("True depth (m)", grid_of(y), dict(cmap="Blues_r")),
          ("Baseline 1 error", grid_of(pred["baseline1"] - y), dict(cmap="RdBu_r", vmin=-1500, vmax=1500)),
          ("Ridge error", grid_of(pred["ridge"] - y), dict(cmap="RdBu_r", vmin=-1500, vmax=1500)),
          ("LightGBM error", grid_of(pred["lgbm"] - y), dict(cmap="RdBu_r", vmin=-1500, vmax=1500))]
fig, axes = plt.subplots(2, 2, figsize=(14, 7.5), constrained_layout=True)
axes = axes.ravel()
for ax, (title, g, kw) in zip(axes, panels):
    ax.set_facecolor("#efefef")
    im = ax.imshow(g, extent=ext, interpolation="nearest", **kw)
    sel = np.isfinite(g)
    sub = "" if title.startswith("True") else f"   (RMSE in this window {np.sqrt(np.nanmean(g ** 2)):.0f} m)"
    ax.set_title(title + sub, loc="left", fontsize=10)
    ax.set_ylabel("Latitude (°)")
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.9, label="m" if title.startswith("True") else "prediction − truth (m)")
for ax in axes[2:]:
    ax.set_xlabel("Longitude (°)")
fig.suptitle("Seed-0 test tiles 16–18°N, 26–22°W (red = predicted too shallow, blue = too deep)", fontsize=11)
save(fig, "results_error_maps.png")

# --------------------------------------------------------- 7. CNN learning curves
cnn = load_runs("cnn")
if "history" in cnn:
    seed_colors = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e"]
    panels = [(cnn["history"]["direct"], "U-Net direct (gravity + VGG → depth)"),
              (cnn["history"]["residual"], "U-Net residual (gravity + VGG → ridge error)")]
    if (RESULTS / "cnn_geology.json").exists():
        panels.append((load_runs("cnn_geology")["history"]["residual"],
                       "U-Net residual + geology channels (→ ridge error)"))
    fig, axes = plt.subplots(1, len(panels), figsize=(7 * len(panels) + 2, 5.4), constrained_layout=True)
    for ax, (hist, title) in zip(axes, panels):
        for (seed, h), col in zip(sorted(hist.items()), seed_colors):
            ep = np.arange(1, len(h["val_rmse"]) + 1)
            ax.plot(ep, h["train_rmse"], "--", color=col, lw=1, alpha=0.8)
            ax.plot(ep, h["val_rmse"], "-", color=col, lw=1.8, label=f"seed {seed}")
            b = h["best_epoch"]
            ax.plot(b, h["val_rmse"][b - 1], "*", color=col, ms=13, mec="k", mew=0.6)
            ax.axhline(h["reference_val_rmse"], color=col, ls=":", lw=1, alpha=0.7)
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_xlabel("Epoch (150 batches of 64 patches)")
        ax.set_ylabel("RMSE (m)")
        ax.set_ylim(0, None)
    axes[0].legend(frameon=False, ncol=2, fontsize=9)
    axes[-1].plot([], [], "k--", lw=1, label="train (training tiles)")
    axes[-1].plot([], [], "k-", lw=1.8, label="validation (held-out tiles)")
    axes[-1].plot([], [], "k*", ms=11, label="best epoch (model kept)")
    axes[-1].plot([], [], "k:", lw=1, label="reference on the same validation patches:\n"
                  "direct = train mean depth, residual = ridge alone")
    axes[-1].legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.suptitle("U-Net learning curves. Direct: overfits in some seeds. Residual (gravity + VGG): little left to "
                 "learn.\nResidual + geology: learns much more on training tiles (train RMSE ~270 → ~165 m) and "
                 "beats the ridge-alone reference on validation in 4 of 5 seeds.", fontsize=11)
    save(fig, "results_cnn_learning_curves.png")
