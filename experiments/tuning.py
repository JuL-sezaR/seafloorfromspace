"""
E33. Sensitivity to the (so far untuned) settings of the two residual networks, with selection on VALIDATION only.
Plan: docs/report_notes.md 7.26, committed before running.

Phase 1 (seeds 0-4, validation RMSE only; test predictions are not recorded):
  U-Net      default (base width 32, lr 1e-3); base 16; base 64; lr 3e-4; lr 3e-3      (one factor at a time)
  pointwise  default (width 128, 3 layers, lr 1e-3); width 64; width 256; 2 layers; 4 layers; lr 3e-4; lr 3e-3
  The setting with the lowest mean validation RMSE is selected for each network.
Phase 2 (only for a network whose selected setting is not the default): test RMSE of the selected setting on
  seeds 0-9, compared with the default (results/context_vs_pointwise.json); and the E25 comparison
  (pointwise vs U-Net) repeated with the selected settings.

    python -m experiments.tuning     # -> results/tuning.json
"""
import json
import time

import numpy as np
import torch

import src.cnn as cnn
from src.dataset import load_cells
from src.evaluate import RESULTS, metrics
from src.split import CONFIRM_SEEDS, ROLE_TEST, SEEDS, load_labels, load_roles

GRID = {
    "unet": {"default": ({}, 1e-3), "base 16": ({"base": 16}, 1e-3), "base 64": ({"base": 64}, 1e-3),
             "lr 3e-4": ({}, 3e-4), "lr 3e-3": ({}, 3e-3)},
    "pointwise": {"default": ({}, 1e-3), "width 64": ({"width": 64}, 1e-3), "width 256": ({"width": 256}, 1e-3),
                  "2 layers": ({"layers": 2}, 1e-3), "4 layers": ({"layers": 4}, 1e-3),
                  "lr 3e-4": ({}, 3e-4), "lr 3e-3": ({}, 3e-3)},
}
E25_NAME = {"pointwise": "Ridge + pointwise MLP (1x1)", "unet": "Ridge + residual U-Net"}


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    depth, _, transform = load_labels()
    depth = depth.astype("float32")
    x_raw = cnn.load_inputs(cnn.INPUTS + cnn.GEOLOGY)
    cells = load_cells()
    ridges = {}

    def ridge_for(seed):
        if seed not in ridges:
            role = load_roles(seed)
            ridges[seed] = (role, cnn.ridge_grid(cells, role[cells["row"], cells["col"]], seed, depth.shape))
        return ridges[seed]

    val = {a: {k: [] for k in g} for a, g in GRID.items()}
    for seed in SEEDS:
        role, ridge = ridge_for(seed)
        for a, g in GRID.items():
            for k, (kw, lr) in g.items():
                t0 = time.time()
                _, best, epochs, _ = cnn.train_one("residual", seed, x_raw, depth, role, ridge, transform, device,
                                                   cnn.MAX_EPOCHS, arch=a, arch_kwargs=kw, lr=lr)
                val[a][k].append(float(best))
                print(f"seed {seed} {a:9s} {k:9s}: validation {best:.1f} m ({epochs} epochs, {time.time() - t0:.0f} s)",
                      flush=True)
    chosen = {}
    for a in GRID:
        means = {k: float(np.mean(v)) for k, v in val[a].items()}
        chosen[a] = min(means, key=means.get)
        print(f"\n{a}: mean validation RMSE, seeds 0-4: " + ", ".join(f"{k} {v:.1f}" for k, v in means.items())
              + f"  -> selected: {chosen[a]}")

    e25 = json.load(open(RESULTS / "context_vs_pointwise.json"))["runs"]
    seeds10 = list(SEEDS) + list(CONFIRM_SEEDS)
    test = {a: [m["rmse"] for m in e25[E25_NAME[a]]] for a in GRID}  # default settings
    tuned = {}
    for a in GRID:
        if chosen[a] == "default":
            tuned[a] = test[a]
            print(f"{a}: default selected; phase 2 not needed")
            continue
        kw, lr = GRID[a][chosen[a]]
        tuned[a] = []
        for seed in seeds10:
            role, ridge = ridge_for(seed)
            pred, *_ = cnn.train_one("residual", seed, x_raw, depth, role, ridge, transform, device, cnn.MAX_EPOCHS,
                                     arch=a, arch_kwargs=kw, lr=lr)
            tuned[a].append(float(metrics(depth[role == ROLE_TEST], pred[role == ROLE_TEST])["rmse"]))
            print(f"seed {seed} {a} tuned ({chosen[a]}): test {tuned[a][-1]:.1f} m (default {test[a][seed]:.1f})", flush=True)
    out = {"validation": val, "selected": chosen, "test_default": test, "test_tuned": tuned}
    for a in GRID:
        d = np.array(tuned[a]) - np.array(test[a])
        print(f"{a}: tuned - default test RMSE {d.mean():+.1f} m (better in {(d < 0).sum()}/10); "
              f"mean tuned {np.mean(tuned[a]):.1f} vs default {np.mean(test[a]):.1f}")
    d = np.array(tuned["pointwise"]) - np.array(tuned["unet"])
    print(f"E25 comparison with selected settings: RMSE(pointwise) - RMSE(U-Net) = {d.mean():+.1f} m, "
          f"U-Net better in {(d > 0).sum()}/10")
    out["pointwise_minus_unet_tuned"] = d.round(2).tolist()
    (RESULTS / "tuning.json").write_text(json.dumps(out, indent=1))
    print("saved results/tuning.json")


if __name__ == "__main__":
    main()
