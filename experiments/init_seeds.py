"""
E30. How much of the E25 differences is training randomness? Every split seed so far also fixed the network's
initialisation, patch sampling and augmentation, so split randomness and training randomness were never
separated. Here the split is held fixed and only the training seed changes.

Splits 0-4; for each, ridge (deterministic) + pointwise (1x1) MLP and + residual U-Net, each trained with three
training seeds: the split seed itself (= E25, reproduces it), split seed + 100, split seed + 200.
Plan: docs/report_notes.md 7.26, committed before running.

    python -m experiments.init_seeds     # -> results/init_seeds.json
"""
import time

import numpy as np
import torch

import src.cnn as cnn
from src.dataset import load_cells
from src.evaluate import metrics, save_runs
from src.split import ROLE_TEST, SEEDS, load_labels, load_roles

OFFSETS = (0, 100, 200)
ARCHS = ("pointwise", "unet")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    depth, _, transform = load_labels()
    depth = depth.astype("float32")
    x_raw = cnn.load_inputs(cnn.INPUTS + cnn.GEOLOGY)
    cells = load_cells()
    rmse = {a: np.full((len(SEEDS), len(OFFSETS)), np.nan) for a in ARCHS}
    ridge_rmse = []
    for i, seed in enumerate(SEEDS):
        role = load_roles(seed)
        ridge = cnn.ridge_grid(cells, role[cells["row"], cells["col"]], seed, depth.shape)
        test = role == ROLE_TEST
        ridge_rmse.append(metrics(depth[test], ridge[test])["rmse"])
        for j, off in enumerate(OFFSETS):
            for a in ARCHS:
                t0 = time.time()
                pred, *_ = cnn.train_one("residual", seed, x_raw, depth, role, ridge, transform, device,
                                         cnn.MAX_EPOCHS, arch=a, train_seed=seed + off)
                rmse[a][i, j] = metrics(depth[test], pred[test])["rmse"]
                print(f"split {seed} train seed {seed + off:3d} {a:9s}: {rmse[a][i, j]:.1f} m "
                      f"({time.time() - t0:.0f} s)", flush=True)

    d = rmse["pointwise"] - rmse["unet"]          # < 0 = pointwise better
    print("\nper split (rows) and training seed (columns), test RMSE:")
    for a in ARCHS:
        print(f"  {a}:\n" + "\n".join(f"    split {s}: " + " ".join(f"{v:6.1f}" for v in rmse[a][i])
                                      for i, s in enumerate(SEEDS)))
    init_sd = {a: rmse[a].std(axis=1, ddof=1) for a in ARCHS}
    split_sd = {a: rmse[a].mean(axis=1).std(ddof=1) for a in ARCHS}
    for a in ARCHS:
        print(f"{a:9s}: training-seed std per split {' '.join(f'{v:.1f}' for v in init_sd[a])} "
              f"(mean {init_sd[a].mean():.1f}); std of split means {split_sd[a]:.1f}")
    dm, dsd = d.mean(axis=1), d.std(axis=1, ddof=1)
    print("pointwise - U-Net per split: mean over training seeds "
          + " ".join(f"{m:+.1f}" for m in dm) + "; training-seed std " + " ".join(f"{s:.1f}" for s in dsd))
    n_split = int((dm < 0).sum())
    n_all = int((d < 0).sum())
    robust = n_split >= 4
    print(f"pointwise better (mean over training seeds) in {n_split}/5 splits; in {n_all}/15 split x seed runs "
          f"-> E25 conclusion {'ROBUST' if robust else 'NOT ROBUST'} to training randomness (rule: >= 4/5 splits)")
    for a in ARCHS:
        g = np.array(ridge_rmse)[:, None] - rmse[a]
        print(f"{a:9s} better than ridge in {(g.mean(axis=1) > 0).sum()}/5 splits (mean over seeds), "
              f"{(g > 0).sum()}/15 runs")
    save_runs("init_seeds", {f"{a} | train seed +{off}": [{"rmse": float(rmse[a][i, j])} for i in range(len(SEEDS))]
                             for a in ARCHS for j, off in enumerate(OFFSETS)},
              seeds=list(SEEDS), ridge_rmse=ridge_rmse, pointwise_minus_unet=d.round(2).tolist(),
              training_seed_std={a: init_sd[a].round(2).tolist() for a in ARCHS},
              split_mean_std={a: float(split_sd[a]) for a in ARCHS}, robust=bool(robust))


if __name__ == "__main__":
    main()
