"""
Resolution floor (TODO stretch goal "coarser target"): how much of the 480 m error can never be predicted
from satellite gravity, which resolves only features larger than about 10-15 km? Descriptive analysis.

A. Floor from the data alone: true depth minus a smoothed version of itself (normalised Gaussian low-pass on
   labelled cells, half response at wavelength L). RMS of the remainder = error of a perfect predictor that
   only knows features longer than L.
B. Models at coarser scales: block-average truth and prediction over k x k cells, then RMSE of the block means.
   Ridge on seeds 0-9 (refitted, cheap); Baseline 1 / ridge / LightGBM on seed 0 (saved predictions).

    python -m src.resolution     # -> results/resolution.json, figures/results_resolution_floor.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter

from src.cnn import ridge_grid
from src.dataset import load_cells
from src.evaluate import RESULTS, save_runs
from src.features import sigma_for_cutoff
from src.split import CONFIRM_SEEDS, ROLE_TEST, SEEDS, load_labels, load_roles

CELL_KM = 0.4787
WAVELENGTHS_KM = [2, 5, 10, 15, 20, 30]
BLOCKS = {1: 2, 2: 4, 5: 10, 10: 21, 15: 31}   # approx. km -> block size in cells
MIN_BLOCK_COVER = 0.25                          # block must be >= 25 % labelled (test) cells


def floor_rms(depth, labelled, wavelength_km):
    sig = sigma_for_cutoff(wavelength_km) / CELL_KM
    sig_xy = (sig, sig / np.cos(np.radians(21.5)))  # columns are narrower in km: more cells per km
    d0 = np.where(labelled, depth, 0.0)
    num = gaussian_filter(d0, sig_xy, mode="constant")
    den = gaussian_filter(labelled.astype("float64"), sig_xy, mode="constant")
    ok = labelled & (den > 0.2)
    resid = depth[ok] - num[ok] / den[ok]
    return float(np.sqrt(np.mean(resid ** 2))), float(ok.mean() / labelled.mean())


def block_rmse(truth_grid, pred_grid, mask, k):
    """RMSE of k x k block means of truth and prediction, over blocks >= MIN_BLOCK_COVER covered by mask."""
    h, w = mask.shape
    H, W = h // k, w // k
    m = mask[:H * k, :W * k].reshape(H, k, W, k)
    n = m.sum(axis=(1, 3))
    t = np.where(m, truth_grid[:H * k, :W * k].reshape(H, k, W, k), 0).sum(axis=(1, 3))
    p = np.where(m, pred_grid[:H * k, :W * k].reshape(H, k, W, k), 0).sum(axis=(1, 3))
    ok = n >= MIN_BLOCK_COVER * k * k
    return float(np.sqrt(np.mean((p[ok] / n[ok] - t[ok] / n[ok]) ** 2)))


def main():
    depth, labelled, _ = load_labels()
    depth = depth.astype("float64")

    print("A. floor from the data: RMS of (true depth - its own low-pass), i.e. detail shorter than L")
    floor = {}
    for L in WAVELENGTHS_KM:
        floor[L], share = floor_rms(depth, labelled, L)
        print(f"   L = {L:2d} km: {floor[L]:6.1f} m   ({share:.0%} of labelled cells evaluated)")

    cells = load_cells()
    row, col = cells["row"], cells["col"]
    shape = depth.shape

    def grid_of(idx, values):
        g = np.full(shape, np.nan)
        g[row[idx], col[idx]] = values
        return g

    print("\nB. models: RMSE of k x k block means (truth and prediction both averaged)")
    pred = np.load(RESULTS / "predictions_seed0_test.npz")
    te0 = pred["idx"]
    mask0 = np.zeros(shape, bool)
    mask0[row[te0], col[te0]] = True
    seed0 = {}
    for model, key in [("Baseline 1", "baseline1"), ("Ridge", "ridge"), ("LightGBM", "lgbm")]:
        pg = grid_of(te0, pred[key])
        seed0[model] = {"480m": float(np.sqrt(np.mean((pred[key] - cells["depth"][te0]) ** 2)))}
        for km, k in BLOCKS.items():
            seed0[model][f"{km}km"] = block_rmse(depth, pg, mask0, k)

    ridge_seeds = {s: [] for s in ["480m"] + [f"{km}km" for km in BLOCKS]}
    for seed in list(SEEDS) + list(CONFIRM_SEEDS):
        role = load_roles(seed)
        rc = role[row, col]
        g = ridge_grid(cells, rc, seed, shape)
        test = role == ROLE_TEST
        ridge_seeds["480m"].append(float(np.sqrt(np.mean((g[test] - depth[test]) ** 2))))
        for km, k in BLOCKS.items():
            ridge_seeds[f"{km}km"].append(block_rmse(depth, g, test, k))

    scales = ["480m"] + [f"{km}km" for km in BLOCKS]
    print("   scale     " + "  ".join(f"{m:>10s}" for m in seed0) + "   Ridge seeds 0-9")
    for s in scales:
        r = np.array(ridge_seeds[s])
        print(f"   {s:8s} " + "  ".join(f"{seed0[m][s]:10.0f}" for m in seed0)
              + f"   {r.mean():6.0f} ± {r.std(ddof=1):3.0f}")

    r480 = np.mean(ridge_seeds["480m"])
    print(f"\nshare of ridge's 480 m mean squared error that is detail shorter than 15 km: "
          f"{floor[15] ** 2 / r480 ** 2:.0%}  (floor {floor[15]:.0f} m vs RMSE {r480:.0f} m)")

    # figure
    fig, ax = plt.subplots(figsize=(8.5, 5), constrained_layout=True)
    ax.plot(WAVELENGTHS_KM, [floor[L] for L in WAVELENGTHS_KM], "k--o", label="floor: true detail shorter than L")
    km = [0.48] + list(BLOCKS)
    for model, c in [("Baseline 1", "#7f7f7f"), ("Ridge", "#2f6fd0"), ("LightGBM", "#d62828")]:
        ax.plot(km, [seed0[model][s] for s in scales], "-s", color=c, alpha=0.7, label=f"{model}, seed 0")
    rm = np.array([np.mean(ridge_seeds[s]) for s in scales])
    rs = np.array([np.std(ridge_seeds[s], ddof=1) for s in scales])
    ax.fill_between(km, rm - rs, rm + rs, color="#2f6fd0", alpha=0.15, label="Ridge, seeds 0–9 (mean ± std)")
    ax.axvspan(10, 15, color="orange", alpha=0.12, label="resolution of satellite gravity (~10–15 km)")
    ax.set_xlabel("Scale (km): block size for models, wavelength L for the floor")
    ax.set_ylabel("RMSE (m)")
    ax.set_xscale("log")
    ax.set_xticks([0.5, 1, 2, 5, 10, 15, 30], ["0.48", "1", "2", "5", "10", "15", "30"])
    ax.set_ylim(0, None)
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Resolution floor: how much error is detail satellite gravity cannot see", loc="left", fontsize=10)
    fig.savefig("figures/results_resolution_floor.png", dpi=150)
    print("saved figures/results_resolution_floor.png")

    save_runs("resolution", {"seed0": seed0, "ridge_seeds_0_9": ridge_seeds},
              floor_m={str(k): v for k, v in floor.items()}, blocks_cells=BLOCKS)


if __name__ == "__main__":
    main()
