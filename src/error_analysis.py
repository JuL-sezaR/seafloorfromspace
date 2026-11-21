"""
Where do the models fail? Test error broken down by water depth, sediment thickness and the Sandwell & Smith
gravity error grid (descriptive analysis, not a hypothesis test).

  * Baseline 1, ridge and LightGBM on seed 0 (saved predictions: results/predictions_seed0_test.npz)
  * ridge on all seeds 0-9 (refitted here; cheap), to check that the pattern is not one seed's accident

    python -m src.error_analysis     # -> results/error_analysis.json, figures/results_error_by_bins.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio

from src.cnn import ridge_grid
from src.dataset import load_cells
from src.evaluate import RESULTS, metrics, save_runs
from src.split import CONFIRM_SEEDS, DATA, ROLE_TEST, SEEDS, load_roles

BINS = {
    "depth": ("Water depth (m)", [-np.inf, 1000, 2000, 3000, 4000, 5000, np.inf],
              ["<1k", "1–2k", "2–3k", "3–4k", "4–5k", ">5k"]),
    "sed": ("Sediment thickness (m)", [-np.inf, 500, 1000, 2000, 4000, np.inf],
            ["<0.5k", "0.5–1k", "1–2k", "2–4k", ">4k"]),
    "grav_error": ("Gravity error (mGal)", [-np.inf, 1, 2, 4, np.inf], ["<1", "1–2", "2–4", ">4"]),
}
COLORS = {"Baseline 1": "#7f7f7f", "Ridge": "#2f6fd0", "LightGBM": "#d62828"}


def per_bin(y, p, values, edges):
    out = []
    idx = np.digitize(values, edges[1:-1])
    for b in range(len(edges) - 1):
        sel = (idx == b) & np.isfinite(values)
        out.append(metrics(y[sel], p[sel]) if sel.sum() >= 500 else None)
    return out


def main():
    cells = load_cells()
    row, col = cells["row"], cells["col"]
    with rasterio.open(DATA / "grav_error_480m.tif") as src:
        gerr_grid = src.read(1)
    var_all = {"depth": -cells["depth"].astype("float64"), "sed": cells["sed"].astype("float64"),
               "grav_error": gerr_grid[row, col].astype("float64")}

    # seed 0, three models
    pred = np.load(RESULTS / "predictions_seed0_test.npz")
    idx = pred["idx"]
    y0 = cells["depth"][idx].astype("float64")
    seed0 = {}
    for model, key in [("Baseline 1", "baseline1"), ("Ridge", "ridge"), ("LightGBM", "lgbm")]:
        seed0[model] = {v: per_bin(y0, pred[key].astype("float64"), var_all[v][idx], BINS[v][1]) for v in BINS}

    # ridge, seeds 0-9
    shape = load_roles(0).shape
    ridge_seeds = {v: [] for v in BINS}
    for seed in list(SEEDS) + list(CONFIRM_SEEDS):
        role = load_roles(seed)
        rc = role[row, col]
        g = ridge_grid(cells, rc, seed, shape)
        te = np.flatnonzero(rc == ROLE_TEST)
        for v in BINS:
            ridge_seeds[v].append(per_bin(cells["depth"][te].astype("float64"), g[row[te], col[te]].astype("float64"),
                                          var_all[v][te], BINS[v][1]))
        print(f"ridge seed {seed} done", flush=True)

    # print tables
    for v, (title, edges, labels) in BINS.items():
        print(f"\n{title}")
        print("  bin      " + "  ".join(f"{m:>18s}" for m in seed0) + "   ridge seeds 0-9 (RMSE mean ± std)")
        for b, lab in enumerate(labels):
            cols = []
            for m in seed0:
                r = seed0[m][v][b]
                cols.append(f"{r['rmse']:7.0f} (n={r['n']:>7,})" if r else f"{'—':>18s}")
            rs = [s[b]["rmse"] for s in ridge_seeds[v] if s[b]]
            tail = f"{np.mean(rs):6.0f} ± {np.std(rs, ddof=1):4.0f} ({len(rs)} seeds)" if len(rs) > 1 else "—"
            print(f"  {lab:7s}  " + "  ".join(cols) + "   " + tail)

    # figure
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8), constrained_layout=True)
    for ax, (v, (title, edges, labels)) in zip(axes, BINS.items()):
        x = np.arange(len(labels))
        for j, m in enumerate(seed0):
            r = [seed0[m][v][b]["rmse"] if seed0[m][v][b] else np.nan for b in range(len(labels))]
            ax.bar(x + (j - 1) * 0.27, r, 0.27, color=COLORS[m], label=f"{m} (seed 0)")
        rs = np.array([[s[b]["rmse"] if s[b] else np.nan for b in range(len(labels))] for s in ridge_seeds[v]])
        ax.errorbar(x, np.nanmean(rs, 0), yerr=np.nanstd(rs, 0, ddof=1), fmt="o", color="k", ms=4, capsize=3,
                    label="Ridge, seeds 0–9 (mean ± std)")
        ax.set_xticks(x, labels)
        ax.set_xlabel(title)
        ax.set_ylabel("Test RMSE (m)")
        ax.grid(axis="y", alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("Where the models fail: test error by water depth, sediment thickness and satellite gravity error",
                 fontsize=11)
    fig.savefig("figures/results_error_by_bins.png", dpi=150)
    print("\nsaved figures/results_error_by_bins.png")

    save_runs("error_analysis", {"seed0": seed0, "ridge_seeds_0_9": ridge_seeds},
              bins={v: {"edges": [str(e) for e in BINS[v][1]], "labels": BINS[v][2]} for v in BINS})


if __name__ == "__main__":
    main()
