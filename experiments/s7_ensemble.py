"""
S7. Ensemble across model families: ridge, LightGBM, ridge + 1x1 MLP and ridge + U-Net, combined with one set of
non-negative weights (summing to 1) per seed, fitted on that seed's VALIDATION cells. Control: the average of the MLP
and a second MLP with another training seed, to separate "mixing families" from plain averaging.
Plan: docs/experiments_s.md (committed before running).

Caveat: validation cells were already used for early stopping, so the networks and LightGBM look a little better there
than they are.

    python -m experiments.s7_ensemble     # GPU; -> results/s7_ensemble.json, results/s7_preds.npz (not committed)
"""
import time
from functools import lru_cache

import numpy as np
from scipy.optimize import minimize

from experiments.s_common import ALL_SEEDS, draw_samples, fit_lgbm, fit_ridge, load_table, verdict
from src.evaluate import RESULTS, load_runs, metrics, print_table, save_runs, summarize_runs
from src.split import ROLE_VAL, load_labels, load_roles, read_tiles

MEMBERS = ("ridge", "lgbm", "mlp", "unet")
MODELS = MEMBERS + ("mlp_b",)                      # mlp_b only serves the two-MLP control
NETWORKS = {"mlp": ("pointwise", 0), "unet": ("unet", 0), "mlp_b": ("pointwise", 100)}   # arch, training-seed offset
SAVED = {"ridge": "Ridge (all)", "mlp": "Ridge + pointwise MLP (1x1)", "unet": "Ridge + residual U-Net"}
PREDS = RESULTS / "s7_preds.npz"


def fit_weights(P: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Weights >= 0 summing to 1 that minimise the mean squared error of P @ w. P is (cells, members)."""
    E = np.asarray(P, dtype="float64") - np.asarray(y, dtype="float64")[:, None]
    if not np.isfinite(E).all():
        raise ValueError("predictions or depths contain NaN/inf")
    G = E.T @ E / len(E)                           # with sum(w) = 1 the error of P @ w is E @ w
    G /= G.diagonal().max() or 1.0
    m = len(G)
    res = minimize(lambda w: w @ G @ w, np.full(m, 1 / m), jac=lambda w: 2 * G @ w, method="SLSQP",
                   bounds=[(0, 1)] * m, options={"ftol": 1e-12, "maxiter": 500},
                   constraints={"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones(m)})
    if not res.success:
        raise RuntimeError(f"weight fit failed: {res.message}")
    w = np.clip(res.x, 0, None)
    return w / w.sum()


def combine(p: dict, y: np.ndarray) -> dict:
    """Test metrics of every model and combination for one seed. Weights and the best single member are chosen on
    validation cells only. p: "va", "te" (cell indices) and "va_<model>", "te_<model>" predictions."""
    va, te = p["va"], p["te"]
    P_va = np.column_stack([p[f"va_{m}"] for m in MEMBERS]).astype("float64")
    P_te = np.column_stack([p[f"te_{m}"] for m in MEMBERS]).astype("float64")
    w = fit_weights(P_va, y[va])
    best = min(MEMBERS, key=lambda m: metrics(y[va], p[f"va_{m}"])["rmse"])
    runs = {m: metrics(y[te], p[f"te_{m}"]) for m in MODELS}
    runs["equal"] = metrics(y[te], P_te.mean(axis=1))
    runs["weighted"] = metrics(y[te], P_te @ w)
    runs["mlp_pair"] = metrics(y[te], (p["te_mlp"].astype("float64") + p["te_mlp_b"]) / 2)
    runs["best_val_single"] = runs[best]
    corr = np.corrcoef(P_te - y[te][:, None], rowvar=False)
    return {"runs": runs, "weights": w.tolist(), "best_single": best, "error_corr": corr.tolist()}


# ------------------------------------------------------------------------------------------ training
@lru_cache(maxsize=1)
def _ctx():
    import src.cnn as cnn
    X, y, cells = load_table()
    depth, _, transform = load_labels()
    return {"X": X, "y": y, "cells": cells, "depth": depth.astype("float32"), "transform": transform,
            "x_raw": cnn.load_inputs(cnn.INPUTS + cnn.GEOLOGY)}


def predict_seed(seed: int, device) -> dict:
    """Validation and test predictions of every model for one seed."""
    import src.cnn as cnn
    c = _ctx()
    row, col = c["cells"]["row"], c["cells"]["col"]
    role_grid = load_roles(seed)
    role = role_grid[row, col]
    tr, va_sample, te = draw_samples(role, seed)
    va = np.flatnonzero(role == ROLE_VAL)
    ridge = fit_ridge(c["X"], c["y"], tr)
    gbm = fit_lgbm(c["X"], c["y"], tr, va_sample, seed)
    out = {"va": va, "te": te}
    for part, idx in (("va", va), ("te", te)):
        out[f"{part}_ridge"] = ridge.predict(c["X"][idx]).astype("float32")
        out[f"{part}_lgbm"] = gbm.predict(c["X"][idx]).astype("float32")

    ridge_g = cnn.ridge_grid(c["cells"], role, seed, c["depth"].shape)
    val_tiles = [(int(t["lon_min"]), int(t["lat_min"])) for t in read_tiles() if t[f"seed{seed}"] == "val"]
    windows = cnn.tile_windows(c["transform"], c["depth"].shape, val_tiles)
    for name, (arch, offset) in NETWORKS.items():
        pred, _, _, _, net = cnn.train_one("residual", seed, c["x_raw"], c["depth"], role_grid, ridge_g,
                                           c["transform"], device, cnn.MAX_EPOCHS, return_model=True, arch=arch,
                                           train_seed=seed + offset)
        # train_one predicts the test tiles only; the validation tiles are predicted the same way
        x_norm = np.nan_to_num((c["x_raw"] - net["mu"]) / net["sd"]).astype("float32")
        p_n = cnn.predict_tiles(net["model"], x_norm, windows, device, margin=net["half"])
        val_grid = p_n * net["t_sd"] + net["t_mu"] + ridge_g
        out[f"va_{name}"] = val_grid[row[va], col[va]].astype("float32")
        out[f"te_{name}"] = pred[row[te], col[te]].astype("float32")
    for key, v in out.items():
        if not np.isfinite(v).all():
            raise ValueError(f"seed {seed}: {key} contains NaN/inf")
    return out


def load_preds() -> dict:
    """{seed: the dict predict_seed returned}, read from results/s7_preds.npz."""
    out = {}
    with np.load(PREDS) as z:
        for key in z.files:
            seed, name = key.split("_", 1)
            out.setdefault(int(seed[1:]), {})[name] = z[key]
    return out


def main():
    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, torch.cuda.get_device_name(0) if device.type == "cuda" else "")
    y = _ctx()["y"]
    ref = load_runs("context_vs_pointwise")
    assert ref["seeds"] == ALL_SEEDS, ref["seeds"]
    runs, store, weights, best, corr = {}, {}, [], [], []
    for seed in ALL_SEEDS:
        t0 = time.time()
        p = predict_seed(seed, device)
        store.update({f"s{seed}_{k}": v for k, v in p.items()})
        np.savez_compressed(PREDS, **store)       # rewritten each seed, so a crash keeps the finished ones
        out = combine(p, y)
        for k, v in out["runs"].items():
            runs.setdefault(k, []).append(v)
        weights.append(out["weights"])
        best.append(out["best_single"])
        corr.append(out["error_corr"])
        diff = {m: runs[m][-1]["rmse"] - ref["runs"][k][seed]["rmse"] for m, k in SAVED.items()}
        assert abs(diff["ridge"]) < 0.05, diff    # ridge is deterministic: same split, sample and features
        print(f"seed {seed}: " + " ".join(f"{k} {runs[k][-1]['rmse']:.1f}" for k in runs)
              + f" | w {' '.join(f'{x:.2f}' for x in out['weights'])} | best on val {out['best_single']}"
              + f" | vs saved: mlp {diff['mlp']:+.1f}, unet {diff['unet']:+.1f} ({time.time() - t0:.0f} s)", flush=True)

    print("\nTEST, seeds 0-9 (mean +/- std)")
    print_table({k: summarize_runs(v) for k, v in runs.items()})
    claims = {}
    for name, other in (("N1 weighted < best single (chosen on validation)", "best_val_single"),
                        ("N2 weighted < two-MLP average", "mlp_pair")):
        d = np.array([a["rmse"] - b["rmse"] for a, b in zip(runs[other], runs["weighted"])])
        claims[name] = {"gain_m": d.round(2).tolist(), "verdict": verdict(d)}
        print(f"{name}: gain {d.mean():+.2f} m (per seed {' '.join(f'{x:+.1f}' for x in d)}), better in "
              f"{(d > 0).sum()}/10 -> {claims[name]['verdict'].upper()}")
    save_runs("s7_ensemble", runs, seeds=ALL_SEEDS, claims=claims, members=list(MEMBERS), weights=weights,
              best_single=best, error_corr=corr)


if __name__ == "__main__":
    main()
