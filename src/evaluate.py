"""
Shared evaluation: every model is scored with these functions, on the same cells.

Metrics (metres), with error = prediction - true depth (depths are negative, so a positive bias
means the model predicts the seafloor too SHALLOW):
    n            number of evaluated cells
    rmse         root mean squared error
    mae          mean absolute error
    bias         mean error
    within_100m  share of cells with |error| <= 100 m

Typical use with a predicted depth grid on the 480 m grid:
    from src.evaluate import evaluate_grid, print_table
    from src.split import load_labels, load_roles, ROLE_TEST
    depth, _, _ = load_labels()
    role = load_roles(seed=0)
    print_table({"my model": evaluate_grid(pred, depth, role, ROLE_TEST)})

Repeated splits: collect one metrics dict per seed and pass the list to summarize_runs().

Run `python -m src.evaluate` to score the GEBCO_2026 reference (needs data/gebco_480m.tif and
data/tid_measured_frac_480m.tif from download_external.py).
"""
import json
from pathlib import Path

import numpy as np

METRICS = ("n", "rmse", "mae", "bias", "within_100m")
RESULTS = Path(__file__).resolve().parents[1] / "results"


def save_runs(name, runs, **extra):
    """Write per-seed metrics to results/<name>.json, e.g. {model: [metrics seed 0, seed 1, ...]}."""
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"{name}.json"
    path.write_text(json.dumps({"runs": runs, **extra}, indent=1))
    print("saved", path)


def load_runs(name):
    return json.loads((RESULTS / f"{name}.json").read_text())


def metrics(y_true, y_pred):
    """Metrics for paired 1-D arrays. Refuses NaN predictions instead of silently skipping them."""
    y_true = np.asarray(y_true, dtype="float64").ravel()
    y_pred = np.asarray(y_pred, dtype="float64").ravel()
    if y_true.shape != y_pred.shape:
        raise ValueError(f"shape mismatch: {y_true.shape} vs {y_pred.shape}")
    if y_true.size == 0:
        raise ValueError("no cells to evaluate")
    if not np.isfinite(y_true).all():
        raise ValueError("true depths contain NaN/inf: evaluate labelled cells only")
    bad = ~np.isfinite(y_pred)
    if bad.any():
        raise ValueError(f"{bad.sum():,} of {bad.size:,} predictions are NaN/inf")

    err = y_pred - y_true
    return {
        "n": int(err.size),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mae": float(np.mean(np.abs(err))),
        "bias": float(np.mean(err)),
        "within_100m": float(np.mean(np.abs(err) <= 100.0)),
    }


def evaluate_grid(pred, depth, role, which):
    """Score a prediction grid on the cells whose split role is `which` (e.g. ROLE_TEST)."""
    sel = np.asarray(role) == which
    return metrics(np.asarray(depth)[sel], np.asarray(pred)[sel])


def by_group(y_true, y_pred, groups):
    """Metrics per group label (e.g. terrain class, depth bin). Returns {group: metrics}."""
    y_true, y_pred, groups = (np.asarray(a).ravel() for a in (y_true, y_pred, groups))
    return {g: metrics(y_true[groups == g], y_pred[groups == g]) for g in np.unique(groups)}


def summarize_runs(runs):
    """Mean and std over repeated splits: {metric: (mean, std)}; n is summed."""
    out = {}
    for k in METRICS:
        vals = np.array([r[k] for r in runs], dtype="float64")
        out[k] = (int(vals.sum()), 0.0) if k == "n" else (float(vals.mean()), float(vals.std(ddof=1)) if len(vals) > 1 else 0.0)
    return out


def _fmt(k, v):
    if isinstance(v, tuple):  # (mean, std)
        if k == "n":
            return f"{v[0]:,}"
        return f"{v[0] * 100:.1f} +/- {v[1] * 100:.1f}%" if k == "within_100m" else f"{v[0]:.1f} +/- {v[1]:.1f}"
    if k == "n":
        return f"{v:,}"
    return f"{v * 100:.1f}%" if k == "within_100m" else f"{v:.1f}"


def print_table(results):
    """results: {row name: metrics dict or summarize_runs() output}."""
    header = ["", "n", "RMSE (m)", "MAE (m)", "bias (m)", "|err|<=100 m"]
    rows = [[name] + [_fmt(k, m[k]) for k in METRICS] for name, m in results.items()]
    widths = [max(len(r[i]) for r in rows + [header]) for i in range(len(header))]
    line = lambda r: "  ".join(c.ljust(w) if i == 0 else c.rjust(w) for i, (c, w) in enumerate(zip(r, widths)))
    print(line(header))
    for r in rows:
        print(line(r))


if __name__ == "__main__":
    import rasterio

    from src.split import ROLE_TEST, SEEDS, load_labels, load_roles

    def read(name):
        with rasterio.open(f"data/{name}") as src:
            return src.read(1)

    depth, _, _ = load_labels()
    gebco = read("gebco_480m.tif")
    measured = read("tid_measured_frac_480m.tif") >= 0.5

    print("GEBCO_2026 reference on TEST tiles (not a fair competitor: it already contains our surveys)\n")
    role = load_roles(0)
    test = role == ROLE_TEST
    rows = {"seed 0, all test cells": evaluate_grid(gebco, depth, role, ROLE_TEST)}
    groups = np.where(measured[test], "TID says measured", "TID says not measured")
    for g, m in by_group(depth[test], gebco[test], groups).items():
        rows[f"seed 0, {g}"] = m
    runs = [evaluate_grid(gebco, depth, load_roles(s), ROLE_TEST) for s in SEEDS]
    rows[f"seeds {SEEDS[0]}-{SEEDS[-1]}, mean +/- std"] = summarize_runs(runs)
    print_table(rows)
    _, labelled, _ = load_labels()
    save_runs("gebco_reference", {"GEBCO_2026 on test tiles": runs}, seeds=list(SEEDS),
              seed0={k: v for k, v in rows.items() if k.startswith("seed 0")},
              all_labelled_cells=metrics(depth[labelled], gebco[labelled]))
