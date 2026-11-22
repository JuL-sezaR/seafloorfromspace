"""
E37. Receptive-field sweep: at what window size does seeing neighbouring cells stop helping (or start hurting)?
Plan: docs/report_notes.md 7.27, committed before running.

Same residual setup as E25 (ridge base, 7 channels, same patches, loss, schedule, early stopping, training seed =
split seed); only the network's window changes:
    1 cell            pointwise MLP (E25 numbers reused)
    3 x 3 cells       1 layer of 3x3 convolutions + 2 layers of 1x1   (~1.4 km)
    7 x 7 cells       3 layers of 3x3 + 2 of 1x1                       (~3.4 km)
    15 x 15 cells     7 layers of 3x3 + 2 of 1x1                       (~7.2 km)
    U-Net             64 x 64 patch, 3 pooling levels (E25 numbers reused)
Seeds 0-9 (follow-up on examined seeds; one training seed per split, see E30 for that spread).

    python -m experiments.receptive_field     # -> results/receptive_field.json
"""
import json
import time

import numpy as np
import torch

import src.cnn as cnn
from src.dataset import load_cells
from src.evaluate import RESULTS, metrics, save_runs
from src.split import CONFIRM_SEEDS, ROLE_TEST, SEEDS, load_labels, load_roles

CONV = {"3x3": 1, "7x7": 3, "15x15": 7}
E25 = {"1x1": "Ridge + pointwise MLP (1x1)", "U-Net": "Ridge + residual U-Net"}


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    depth, _, transform = load_labels()
    depth = depth.astype("float32")
    x_raw = cnn.load_inputs(cnn.INPUTS + cnn.GEOLOGY)
    cells = load_cells()
    seeds = list(SEEDS) + list(CONFIRM_SEEDS)
    e25 = json.load(open(RESULTS / "context_vs_pointwise.json"))["runs"]
    rm = {k: [m["rmse"] for m in e25[v]] for k, v in E25.items()}
    runs, params = {k: [] for k in CONV}, {}
    for seed in seeds:
        role = load_roles(seed)
        ridge = cnn.ridge_grid(cells, role[cells["row"], cells["col"]], seed, depth.shape)
        test = role == ROLE_TEST
        for name, n3 in CONV.items():
            t0 = time.time()
            pred, best, epochs, _, extra = cnn.train_one("residual", seed, x_raw, depth, role, ridge, transform, device,
                                                         cnn.MAX_EPOCHS, return_model=True, arch="conv",
                                                         arch_kwargs={"n3": n3})
            params[name] = extra["n_params"]
            runs[name].append(metrics(depth[test], pred[test]))
            print(f"seed {seed} {name:6s}: test {runs[name][-1]['rmse']:.1f} m (val {best:.0f}, {epochs} epochs, "
                  f"{time.time() - t0:.0f} s)", flush=True)
    for k in CONV:
        rm[k] = [m["rmse"] for m in runs[k]]
    order = ["1x1", "3x3", "7x7", "15x15", "U-Net"]
    base = np.array(rm["1x1"])
    print("\nwindow   mean RMSE   vs 1x1 (mean, better in)")
    for k in order:
        d = np.array(rm[k]) - base
        print(f"{k:7s} {np.mean(rm[k]):9.1f}   {d.mean():+6.1f} m, better than 1x1 in {(d < 0).sum()}/10")
    d = np.array(rm["15x15"]) - base   # R1: 15x15 worse than 1x1 (d > 0)
    wins = int((d > 0).sum())
    v = "confirmed" if wins == 10 else ("supported" if wins >= 8 and d.mean() > d.std(ddof=1) else "not confirmed")
    print(f"R1 15x15 worse than 1x1: {d.mean():+.1f} m, worse in {wins}/10 -> {v.upper()}")
    print("parameters:", params)
    save_runs("receptive_field", runs, seeds=seeds, rmse_all_windows=rm, params=params,
              claims={"R1 15x15 worse than 1x1": {"diff_m": d.round(1).tolist(), "verdict": v}})


if __name__ == "__main__":
    main()
