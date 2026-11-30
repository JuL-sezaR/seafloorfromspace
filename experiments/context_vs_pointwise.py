"""
E25. Does the U-Net gain from seeing neighbouring cells? (proposal: "tabular models vs. CNN, to test whether
spatial context is worth the extra complexity"). Plan: docs/report_notes.md 7.21, committed before running.

Ridge -> residual U-Net changes two things at once: a nonlinear correction is learned, and it sees the
neighbouring cells. Here both corrections are trained on top of the SAME ridge prediction, with the same input
channels (gravity, VGG, distance to coast, sediment, age + missing masks), residual target, train cells, sampled
patches, masked loss, schedule and early-stopping rule; only the network differs:
    pointwise   1x1 convolutions only (an MLP per cell): sees the input channels at the cell itself
    U-Net       3x3 convolutions over a 64x64-cell patch: also sees the neighbouring cells
(Ridge itself uses smoothed gravity, so "pointwise" means the CORRECTION has no spatial context.)

Block split seeds 0-9 (follow-up on seeds that were already examined). RMSE on all test cells and on the
E14 terrain classes (seamount/ridge, abyssal plain).

    python -m experiments.context_vs_pointwise     # -> results/context_vs_pointwise.json
"""
import json
import time

import numpy as np
import torch

import src.cnn as cnn
from src.dataset import load_cells
from src.evaluate import RESULTS, metrics, print_table, save_runs, summarize_runs
from src.split import CONFIRM_SEEDS, ROLE_TEST, SEEDS, load_labels, load_roles
from src.terrain import load_classes

MODELS = {"pointwise": "Ridge + pointwise MLP (1x1)", "unet": "Ridge + residual U-Net"}
SHORT = {"Ridge (all)": "ridge", MODELS["pointwise"]: "pointwise", MODELS["unet"]: "unet"}
PREDS = "context_vs_pointwise_preds.npz"
CLASSES = {1: "seamount/ridge", 3: "abyssal plain"}


def verdict(d):
    """d > 0 means the claim holds in that seed (10 seeds)."""
    wins = int((d > 0).sum())
    if wins == d.size:
        return "confirmed"
    if wins >= d.size - (2 if d.size >= 10 else 1) and d.mean() > d.std(ddof=1):
        return "supported"
    return "not confirmed"


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    depth, _, transform = load_labels()
    depth = depth.astype("float32")
    x_raw = cnn.load_inputs(cnn.INPUTS + cnn.GEOLOGY)
    cells = load_cells()
    cls = load_classes()
    seeds = list(SEEDS) + list(CONFIRM_SEEDS)
    runs = {"Ridge (all)": [], **{name: [] for name in MODELS.values()}}
    by_class = {f"{name} | {c}": [] for name in runs for c in CLASSES.values()}
    info = {"n_params": {}, "epochs": {k: [] for k in MODELS}, "best_val": {k: [] for k in MODELS}}
    saved = {}  # test-cell predictions per seed (for the tile-level comparison; results/*.npz is not committed)

    for seed in seeds:
        role = load_roles(seed)
        ridge = cnn.ridge_grid(cells, role[cells["row"], cells["col"]], seed, depth.shape)
        test = role == ROLE_TEST
        preds = {"Ridge (all)": ridge}
        for arch, name in MODELS.items():
            t0 = time.time()
            pred, best, epochs, _, extra = cnn.train_one("residual", seed, x_raw, depth, role, ridge, transform,
                                                         device, cnn.MAX_EPOCHS, return_model=True, arch=arch)
            info["n_params"][arch] = extra["n_params"]
            info["epochs"][arch].append(epochs)
            info["best_val"][arch].append(float(best))
            preds[name] = pred
            print(f"seed {seed} {arch:9s}: val {best:.0f} m, {epochs} epochs, {time.time() - t0:.0f} s", flush=True)
        flat = np.flatnonzero(test)
        saved[f"s{seed}_flat"] = flat.astype("int64")
        for name, p in preds.items():
            saved[f"s{seed}_{SHORT[name]}"] = p.ravel()[flat].astype("float32")
        for name, p in preds.items():
            runs[name].append(metrics(depth[test], p[test]))
            for c, cname in CLASSES.items():
                sel = test & (cls == c)
                by_class[f"{name} | {cname}"].append(metrics(depth[sel], p[sel]))
        print(f"seed {seed}: " + ", ".join(f"{k} {v[-1]['rmse']:.0f}" for k, v in runs.items()), flush=True)

    print("\nTEST, block split seeds 0-9")
    print_table({k: summarize_runs(v) for k, v in runs.items()})
    print_table({k: summarize_runs(v) for k, v in by_class.items()})
    r = {k: np.array([m["rmse"] for m in v]) for k, v in runs.items()}
    rc = {k: np.array([m["rmse"] for m in v]) for k, v in by_class.items()}
    pw, un, rg = MODELS["pointwise"], MODELS["unet"], "Ridge (all)"

    claims = {}
    d = r[pw] - r[un]   # K1: U-Net < pointwise  (> 0 = U-Net better)
    claims["K1 U-Net < pointwise"] = {"rmse_pointwise_minus_unet": d.round(1).tolist(), "verdict": verdict(d)}
    d2 = r[rg] - r[pw]  # K2: pointwise < ridge
    claims["K2 pointwise < ridge"] = {"rmse_ridge_minus_pointwise": d2.round(1).tolist(), "verdict": verdict(d2)}
    g = {c: (rc[f"{pw} | {c}"] - rc[f"{un} | {c}"]) / rc[f"{pw} | {c}"] for c in CLASSES.values()}
    D = g["seamount/ridge"] - g["abyssal plain"]  # K3: context gain larger on seamounts than on the plain
    claims["K3 context gain seamount > plain"] = {"G_seamount": g["seamount/ridge"].round(4).tolist(),
                                                  "G_plain": g["abyssal plain"].round(4).tolist(),
                                                  "D": D.round(4).tolist(), "verdict": verdict(D)}
    # descriptive: share of the U-Net's gain over ridge that the pointwise model already gets
    gain_un, gain_pw = r[rg] - r[un], r[rg] - r[pw]
    share = float(gain_pw.mean() / gain_un.mean()) if gain_un.mean() != 0 else float("nan")

    print(f"\nparameters: {info['n_params']}")
    print(f"K1 U-Net < pointwise: RMSE(pointwise) - RMSE(U-Net) = {d.mean():+.1f} m "
          f"(per seed {' '.join(f'{x:+.0f}' for x in d)}), U-Net better in {(d > 0).sum()}/10 -> "
          f"{claims['K1 U-Net < pointwise']['verdict'].upper()}")
    print(f"K2 pointwise < ridge: RMSE(ridge) - RMSE(pointwise) = {d2.mean():+.1f} m "
          f"(per seed {' '.join(f'{x:+.0f}' for x in d2)}), better in {(d2 > 0).sum()}/10 -> "
          f"{claims['K2 pointwise < ridge']['verdict'].upper()}")
    print(f"K3 D = G_seamount - G_plain: mean {D.mean():+.4f}, std {D.std(ddof=1):.4f}, D > 0 in {(D > 0).sum()}/10 "
          f"-> {claims['K3 context gain seamount > plain']['verdict'].upper()}")
    print(f"descriptive: mean gain over ridge, U-Net {gain_un.mean():+.1f} m, pointwise {gain_pw.mean():+.1f} m "
          f"(pointwise / U-Net = {share:.2f})")

    # descriptive: does the U-Net rerun reproduce the earlier runs (cnn_geology seeds 0-4, confirm seeds 5-9)?
    old = [m["rmse"] for m in json.load(open(RESULTS / "cnn_geology.json"))["runs"]["U-Net residual + geology channels"]]
    old += [m["rmse"] for m in json.load(open(RESULTS / "confirm.json"))["runs"]["U-Net residual + geology"]]
    diff = r[un] - np.array(old)
    print(f"U-Net rerun vs earlier runs: per seed {' '.join(f'{x:+.0f}' for x in diff)} m")
    np.savez_compressed(RESULTS / PREDS, **saved)
    print(f"saved results/{PREDS}")
    save_runs("context_vs_pointwise", {**runs, **by_class}, seeds=seeds, claims=claims, info=info,
              share_of_unet_gain_by_pointwise=share, unet_rerun_minus_earlier=diff.round(1).tolist())


if __name__ == "__main__":
    main()
