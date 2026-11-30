"""
E38. Does the per-cell (1x1) correction do well because its inputs already carry neighbourhood information?
Plan: docs/report_notes.md 7.29, committed before running.

In E25 the correction networks sit on a ridge base that uses band-passed and smoothed gravity (sigma 5/20/50 km),
gravity gradients and smoothed VGG, i.e. pre-computed spatial context. Here the ridge base gets only the
per-cell values: raw gravity, raw VGG, sediment, age, distance to coast (+ missing flags). The two networks are
unchanged (same 7 raw channels, same training as E25, training seed = split seed): the 1x1 MLP still sees only
the cell, the U-Net still sees a 64 x 64 patch and can learn its own smoothing.
(Satellite gravity is physically smooth and the geology grids are coarse, so some neighbourhood information
remains in any single cell; this removes only the pre-computed context.)

    python -m experiments.local_base     # -> results/local_base.json
"""
import json
import time

import numpy as np
import torch

import src.cnn as cnn
from src.dataset import load_cells
from src.evaluate import RESULTS, metrics, save_runs
from src.split import CONFIRM_SEEDS, ROLE_TEST, SEEDS, load_labels, load_roles

LOCAL = ["grav", "vgg", "sed", "age", "dist_coast"]
E25 = {"1x1": "Ridge + pointwise MLP (1x1)", "U-Net": "Ridge + residual U-Net", "ridge": "Ridge (all)"}


def verdict(d):  # d > 0 = claim holds in that seed
    wins = int((d > 0).sum())
    if wins == d.size:
        return "confirmed"
    if wins >= d.size - (2 if d.size >= 10 else 1) and d.mean() > d.std(ddof=1):
        return "supported"
    return "not confirmed"


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    depth, _, transform = load_labels()
    depth = depth.astype("float32")
    x_raw = cnn.load_inputs(cnn.INPUTS + cnn.GEOLOGY)
    cells = load_cells()
    seeds = list(SEEDS) + list(CONFIRM_SEEDS)
    runs = {"ridge (local)": [], "ridge (local) + 1x1": [], "ridge (local) + U-Net": []}
    for seed in seeds:
        role = load_roles(seed)
        base = cnn.ridge_grid(cells, role[cells["row"], cells["col"]], seed, depth.shape, features=LOCAL)
        test = role == ROLE_TEST
        runs["ridge (local)"].append(metrics(depth[test], base[test]))
        for arch, name in (("pointwise", "ridge (local) + 1x1"), ("unet", "ridge (local) + U-Net")):
            t0 = time.time()
            pred, best, epochs, _ = cnn.train_one("residual", seed, x_raw, depth, role, base, transform, device,
                                                  cnn.MAX_EPOCHS, arch=arch)
            runs[name].append(metrics(depth[test], pred[test]))
            print(f"seed {seed} {name:22s}: {runs[name][-1]['rmse']:.1f} m ({epochs} epochs, {time.time() - t0:.0f} s)",
                  flush=True)
        print(f"seed {seed} ridge (local): {runs['ridge (local)'][-1]['rmse']:.1f} m", flush=True)

    r = {k: np.array([m["rmse"] for m in v]) for k, v in runs.items()}
    e25 = json.load(open(RESULTS / "context_vs_pointwise.json"))["runs"]
    f = {k: np.array([m["rmse"] for m in e25[v]]) for k, v in E25.items()}
    print("\nmean test RMSE, seeds 0-9 (full base = E25):")
    print(f"  ridge base      full {f['ridge'].mean():.1f}   local {r['ridge (local)'].mean():.1f}")
    print(f"  + 1x1 MLP       full {f['1x1'].mean():.1f}   local {r['ridge (local) + 1x1'].mean():.1f}")
    print(f"  + U-Net         full {f['U-Net'].mean():.1f}   local {r['ridge (local) + U-Net'].mean():.1f}")
    d1 = r["ridge (local) + 1x1"] - r["ridge (local) + U-Net"]          # C1: U-Net < 1x1 with the local base
    v1 = verdict(d1)
    deg = (r["ridge (local) + 1x1"] - f["1x1"]) - (r["ridge (local) + U-Net"] - f["U-Net"])  # C2: 1x1 loses more
    v2 = verdict(deg)
    supported = v1 != "not confirmed" and v2 != "not confirmed"
    print(f"C1 U-Net < 1x1 (local base): RMSE(1x1) - RMSE(U-Net) = {d1.mean():+.1f} m "
          f"(per seed {' '.join(f'{x:+.0f}' for x in d1)}), U-Net better in {(d1 > 0).sum()}/10 -> {v1.upper()}")
    print(f"C2 1x1 loses more than U-Net when the pre-computed context is removed: {deg.mean():+.1f} m "
          f"(per seed {' '.join(f'{x:+.0f}' for x in deg)}), in {(deg > 0).sum()}/10 -> {v2.upper()}")
    print(f"explanation 'the 1x1 MLP does well because its inputs carry pre-computed context': "
          f"{'SUPPORTED' if supported else 'NOT SUPPORTED'} (rule: C1 and C2 both confirmed or supported)")
    save_runs("local_base", runs, seeds=seeds, local_features=LOCAL,
              claims={"C1 U-Net < 1x1 (local base)": {"diff_m": d1.round(1).tolist(), "verdict": v1},
                      "C2 1x1 degrades more than U-Net": {"diff_m": deg.round(1).tolist(), "verdict": v2}},
              explanation_supported=bool(supported))


if __name__ == "__main__":
    main()
