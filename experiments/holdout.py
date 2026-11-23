"""
The holdout run (docs/holdout_protocol.md): all seven models on seeds 10-14, once.

    python -m experiments.holdout --dev    # development seeds 0-4, writes nothing, compares with the saved results
    python -m experiments.holdout          # seeds 10-14; refuses unless the protocol is FROZEN, the tree is clean and
                                           # results/holdout.json does not exist -> results/holdout.json

Models (protocols copied from the scripts that produced the published numbers):
    linear         src/linear_baseline.py (sounding trend + a + k * g_bp)        experiments/main_preds.py
    spline         experiments/spline_baseline.py (E24)                           experiments/main_preds.py
    ridge          src/tabular_models.py, alpha 0.01, 12 features                 experiments/main_preds.py
    ridge_geology  ridge on distance to coast, sediment, age (E21)                experiments/main_preds.py
    lgbm           src/tabular_models.py (LGB_PARAMS, early stopping)             experiments/main_preds.py
    pointwise      ridge + residual 1x1 MLP, geology channels (E25)               experiments/context_vs_pointwise.py
    unet           ridge + residual U-Net, geology channels (E25)                 experiments/context_vs_pointwise.py
    (LightGBM on geology only, E21, is scored for the report and enters no claim.)
Nothing in this file is tuned. Seeds 10-14 are never loaded in --dev mode and never before the freeze check.
"""
import hashlib
import json
import re
import subprocess
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from src.evaluate import RESULTS, metrics, save_runs
from src.split import HOLDOUT_SEEDS, ROLE_TEST, ROLE_TRAIN, ROLE_VAL, SEEDS, TILE_DEG

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "docs" / "holdout_protocol.md"
RESULT = RESULTS / "holdout.json"
PREDS = RESULTS / "holdout_preds.npz"
MODELS = ("linear", "spline", "ridge", "ridge_geology", "lgbm", "pointwise", "unet")
GEOLOGY = ["dist_coast", "sed", "age"]
# (claim, a, b, role in the protocol); the claim is "a has lower test RMSE than b"
CLAIMS = (("P1", "ridge", "linear", "primary"), ("P8", "pointwise", "ridge", "secondary"),
          ("P7a", "unet", "pointwise", "always reported"), ("P7b", "pointwise", "unet", "always reported"),
          ("P5", "spline", "linear", "additional"), ("P6", "ridge", "ridge_geology", "additional"),
          ("P2", "unet", "ridge", "additional"), ("P3", "unet", "lgbm", "additional"), ("P4", "ridge", "lgbm", "additional"))
TILE_PAIRS = [("pointwise", "ridge"), ("unet", "ridge"), ("unet", "pointwise")]


# --------------------------------------------------------------------------------------- the freeze guard
def protocol_is_frozen(text: str) -> bool:
    """True only if a line of the protocol starts with '**Status: FROZEN'."""
    return re.search(r"^\*\*Status: FROZEN", text, flags=re.M) is not None


def check_ready(protocol_text: str, dirty: list, result_exists: bool) -> None:
    """Exit (SystemExit with the reasons) unless the protocol is frozen, tracked files are clean and no result exists."""
    reasons = []
    if not protocol_is_frozen(protocol_text):
        reasons.append("the protocol status line is not FROZEN")
    if dirty:
        reasons.append("tracked files have uncommitted changes: " + "; ".join(dirty[:5]))
    if result_exists:
        reasons.append("results/holdout.json already exists (the holdout is used once)")
    if reasons:
        sys.exit("refusing to run on the holdout seeds: " + ", ".join(reasons))


def dirty_tracked_files() -> list:
    out = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, capture_output=True,
                         text=True, check=True).stdout.splitlines()
    return [line for line in out if ".idea/" not in line]


def seeds_for(dev: bool) -> tuple:
    return tuple(SEEDS) if dev else tuple(HOLDOUT_SEEDS)


def verdict(d: np.ndarray) -> str:
    """Project rule on paired per-seed differences (d > 0 = the claim holds): 5 seeds, supported = 4/5 and mean > std."""
    wins = int((d > 0).sum())
    if wins == d.size:
        return "confirmed"
    if wins >= d.size - (2 if d.size >= 10 else 1) and d.mean() > d.std(ddof=1):
        return "supported"
    return "not confirmed"


# --------------------------------------------------------------------------------------- tile statistics
def tile_keys(flat: np.ndarray, width: int, transform) -> np.ndarray:
    r, c = np.divmod(flat, width)
    lon, lat = transform.c + transform.a * (c + 0.5), transform.f + transform.e * (r + 0.5)
    return (np.floor(lon / TILE_DEG) * TILE_DEG).astype(int) * 1000 + (np.floor(lat / TILE_DEG) * TILE_DEG).astype(int)


def tile_table(parts: list, models: list, width: int, transform):
    """Per distinct test tile (repeats over seeds pooled): keys, summed squared error (T, M) and cell counts (T,)."""
    keys, sse, n = [], [], []
    for p in parts:
        tl = tile_keys(p["flat"], width, transform)
        for k in np.unique(tl):
            s = tl == k
            keys.append(k)
            n.append(s.sum())
            sse.append([((p[m][s].astype("float64") - p["truth"][s]) ** 2).sum() for m in models])
    keys, sse, n = np.array(keys), np.array(sse), np.array(n, dtype="float64")
    tiles = np.unique(keys)
    idx = np.searchsorted(tiles, keys)
    S, N = np.zeros((len(tiles), len(models))), np.zeros(len(tiles))
    np.add.at(S, idx, sse)
    np.add.at(N, idx, n)
    return tiles, S, N


def tile_level(S: np.ndarray, N: np.ndarray, models: list, pairs: list) -> dict:
    """Per pair 'a vs b': tiles won by a, median and tile-equal mean per-tile RMSE difference, cell-weighted difference."""
    rm = np.sqrt(S / N[:, None])
    cw = np.sqrt(S.sum(0) / N.sum())
    out = {}
    for a, b in pairs:
        ia, ib = models.index(a), models.index(b)
        d = rm[:, ia] - rm[:, ib]
        out[f"{a} vs {b}"] = {"tiles": int(d.size), "a_wins": int((d < 0).sum()), "median_diff": float(np.median(d)),
                              "tile_mean_diff": float(d.mean()), "cell_weighted_diff": float(cw[ia] - cw[ib])}
    return out


def bootstrap_pairs(S: np.ndarray, N: np.ndarray, models: list, pairs: list, n_boot: int = 2000, rng_seed: int = 0):
    """Tile-cluster bootstrap of the pooled RMSE difference a - b (negative = a better), 95% percentile interval."""
    T = len(N)
    W = np.random.default_rng(rng_seed).multinomial(T, np.full(T, 1 / T), size=n_boot).astype("float64")
    rm_boot = np.sqrt((W @ S) / (W @ N)[:, None])
    rm_all = np.sqrt(S.sum(0) / N.sum())
    out = {}
    for a, b in pairs:
        ia, ib = models.index(a), models.index(b)
        db = rm_boot[:, ia] - rm_boot[:, ib]
        lo, hi = np.percentile(db, [2.5, 97.5])
        out[f"{a} - {b}"] = {"diff": float(rm_all[ia] - rm_all[ib]), "lo": float(lo), "hi": float(hi),
                             "p_a_better": float(np.mean(db < 0)), "excludes_zero": bool(hi < 0 or lo > 0)}
    return out


def never_tested_keys() -> set:
    """Holdout test tiles that were not a test tile in any development or confirmation seed (from the tile tables only)."""
    import pandas as pd

    from src.split import TILES_CONFIRM_CSV, TILES_CSV, TILES_HOLDOUT_CSV

    def test_tiles(path):
        df = pd.read_csv(path)
        cols = [c for c in df.columns if c.startswith("seed")]
        return set((df.lon_min[(df[cols] == "test").any(axis=1)] * 1000 + df.lat_min[(df[cols] == "test").any(axis=1)]))
    return test_tiles(TILES_HOLDOUT_CSV) - test_tiles(TILES_CSV) - test_tiles(TILES_CONFIRM_CSV)


# --------------------------------------------------------------------------------------- the models
@lru_cache(maxsize=1)
def _context() -> dict:
    from src.dataset import FEATURES, load_cells
    from src.linear_baseline import read
    from src.split import load_labels
    cells = load_cells()
    depth, _, t = load_labels()
    return {"cells": cells, "y": cells["depth"].astype("float64"), "depth64": depth.astype("float64"),
            "depth32": depth.astype("float32"), "transform": t, "g": read("grav_bp_480m.tif"), "w": depth.shape[1],
            "X": np.column_stack([cells[f] for f in FEATURES]).astype("float32"),
            "Xg": np.column_stack([cells[f] for f in GEOLOGY]).astype("float32")}


def predict_seed(seed: int, device) -> tuple:
    """(test-cell indices, {model: predictions at those cells}, lightgbm-on-geology metrics) for one seed."""
    import lightgbm as lgb
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import SplineTransformer

    import src.cnn as cnn
    from experiments.location_features import fit_eval
    from src.linear_baseline import add_gravity, sounding_trend
    from src.split import load_roles
    from src.tabular_models import LGB_PARAMS, TRAIN_SAMPLE, VAL_SAMPLE, make_ridge, sample

    c = _context()
    row, col, y, X, Xg = c["cells"]["row"], c["cells"]["col"], c["y"], c["X"], c["Xg"]
    role_grid = load_roles(seed)
    role = role_grid[row, col]
    rng = np.random.default_rng(seed)
    tr = sample(np.flatnonzero(role == ROLE_TRAIN), TRAIN_SAMPLE, rng)
    va = sample(np.flatnonzero(role == ROLE_VAL), VAL_SAMPLE, rng)
    te = np.flatnonzero(role == ROLE_TEST)
    p = {}
    trend = sounding_trend(c["depth64"], role_grid, c["transform"])
    lin, _ = add_gravity(c["depth64"], role_grid, trend, c["g"])
    p["linear"] = lin[row[te], col[te]]
    train = role_grid == ROLE_TRAIN
    spl = make_pipeline(SplineTransformer(n_knots=10, degree=3, knots="quantile", extrapolation="linear"), Ridge(alpha=1e-3))
    spl.fit(c["g"][train].reshape(-1, 1), c["depth64"][train] - trend[train])
    p["spline"] = trend[row[te], col[te]] + spl.predict(c["g"][row[te], col[te]].reshape(-1, 1))
    p["ridge"] = make_ridge(0.01).fit(X[tr], y[tr]).predict(X[te])
    p["ridge_geology"] = make_ridge(0.01).fit(Xg[tr], y[tr]).predict(Xg[te])
    gbm = lgb.LGBMRegressor(random_state=seed, **LGB_PARAMS)
    gbm.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], callbacks=[lgb.early_stopping(100, verbose=False)])
    p["lgbm"] = gbm.predict(X[te])
    x_raw = cnn.load_inputs(cnn.INPUTS + cnn.GEOLOGY)
    ridge_g = cnn.ridge_grid(c["cells"], role, seed, c["depth32"].shape)
    for arch in ("pointwise", "unet"):
        grid = cnn.train_one("residual", seed, x_raw, c["depth32"], role_grid, ridge_g, c["transform"], device,
                             cnn.MAX_EPOCHS, return_model=True, arch=arch)[0]
        p[arch] = grid[row[te], col[te]]
    return te, p, fit_eval(Xg, y, role, seed)["lgbm"]


# --------------------------------------------------------------------------------------- the run
# saved development results to compare with in --dev mode: model -> (file, run name)
SAVED = {"linear": ("tabular_models", "Baseline 1: classical linear"), "ridge": ("tabular_models", "Ridge (all features)"),
         "lgbm": ("tabular_models", "LightGBM (all features)"), "spline": ("spline_baseline", "Baseline 1 (spline f)"),
         "ridge_geology": ("geology_only", "ridge | geology only"), "lgbm_geology": ("geology_only", "lgbm | geology only"),
         "pointwise": ("context_vs_pointwise", "Ridge + pointwise MLP (1x1)"),
         "unet": ("context_vs_pointwise", "Ridge + residual U-Net")}


NETWORKS = ("pointwise", "unet")


def compare_with_saved(runs: dict, seeds: tuple) -> None:
    """CPU models must match the saved numbers (0.05 m). The two networks are only reported: they are not
    bit-reproducible across machines (GPU and library versions); E30 measured a training-seed std of 5-20 m."""
    print("\ndevelopment check: per-seed test RMSE against the saved results (CPU models: MATCH = within 0.05 m)")
    for m, (fname, key) in SAVED.items():
        saved = json.load(open(RESULTS / f"{fname}.json"))["runs"][key]
        diffs = [runs[m][i]["rmse"] - saved[s]["rmse"] for i, s in enumerate(seeds)]
        worst = max(abs(d) for d in diffs)
        if m in NETWORKS:
            status = f"network, reported only (mean diff {np.mean(diffs):+.2f} m)"
        else:
            status = "MATCH" if worst < 0.05 else "DIFFERENT"
        print(f"  {m:14s} max |diff| {worst:7.3f} m  -> {status}   (diffs {' '.join(f'{d:+.2f}' for d in diffs)})")


def provenance() -> dict:
    import lightgbm
    import sklearn
    import torch
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    return {"commit": git("rev-parse", "HEAD"), "protocol_sha256": hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
            "python": sys.version.split()[0], "numpy": np.__version__, "torch": torch.__version__,
            "lightgbm": lightgbm.__version__, "sklearn": sklearn.__version__,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def main(dev: bool = False) -> None:
    if not dev:
        check_ready(PROTOCOL.read_text(encoding="utf-8"), dirty_tracked_files(), RESULT.exists())
    import torch
    seeds = seeds_for(dev)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    c = _context()
    runs = {m: [] for m in MODELS + ("lgbm_geology",)}
    parts, saved = [], {}
    for seed in seeds:
        te, p, geo_lgbm = predict_seed(seed, device)
        flat = (c["cells"]["row"][te].astype("int64") * c["w"] + c["cells"]["col"][te]).astype("int64")
        truth = c["y"][te]
        for m in MODELS:
            runs[m].append(metrics(truth, p[m]))
        runs["lgbm_geology"].append(geo_lgbm)
        parts.append({"flat": flat, "truth": truth, **p})
        saved[f"s{seed}_flat"] = flat
        saved.update({f"s{seed}_{m}": p[m].astype("float32") for m in MODELS})
        print(f"seed {seed}: " + ", ".join(f"{m} {runs[m][-1]['rmse']:.1f}" for m in MODELS), flush=True)

    tiles, S, N = tile_table(parts, list(MODELS), c["w"], c["transform"])
    claim_pairs = [(a, b) for _, a, b, _ in CLAIMS]
    tl = tile_level(S, N, list(MODELS), TILE_PAIRS)
    boot = bootstrap_pairs(S, N, list(MODELS), claim_pairs)
    claims = {}
    for name, a, b, role in CLAIMS:
        d = np.array([rb["rmse"] - ra["rmse"] for ra, rb in zip(runs[a], runs[b])])
        claims[f"{name} {a} < {b}"] = {"role": role, "rmse_b_minus_a": d.round(2).tolist(), "verdict": verdict(d)}
        print(f"{name} [{role}] {a} < {b}: gain {d.mean():+.1f} m (per seed {' '.join(f'{x:+.0f}' for x in d)}), "
              f"better in {(d > 0).sum()}/{d.size} -> {verdict(d).upper()}")
    print("tile level:", json.dumps(tl, indent=1))
    if dev:
        compare_with_saved(runs, seeds)
        print("\n(--dev: nothing written)")
        return

    never = never_tested_keys()
    sel = np.isin(tiles, list(never))
    rm = np.sqrt(S[sel] / N[sel][:, None])
    never_out = {"n_tiles": int(sel.sum()), "cells": [int(x) for x in N[sel]],
                 "rmse": {m: rm[:, i].round(1).tolist() for i, m in enumerate(MODELS)}}
    np.savez_compressed(PREDS, **saved)
    save_runs("holdout", runs, seeds=list(seeds), claims=claims, tile_level=tl, bootstrap=boot,
              never_tested_tiles=never_out, provenance=provenance())
    print("saved results/holdout.json")


if __name__ == "__main__":
    main(dev="--dev" in sys.argv)
