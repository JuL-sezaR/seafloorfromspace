"""
E44. Ridge + 1x1 MLP in the far-region tests (descriptive; plan in docs/report_notes.md 7.35, written before
running). Closes the gap left after the progress-report feedback: the product model was missing from both tests.

(a) latitude bands  same bands, roles and validation tiles as experiments/leave_region_out.py (seed = band
                    index). Ridge + 1x1 MLP (E25 settings), training seeds k, k+100, k+200 (as in E30).
(b) Aegean          transfer models trained on NW Africa seeds 0-4 (before: seed 0 only): ridge (all),
                    LightGBM (all), ridge + 1x1 MLP on the transfer channel stack; in-region ridge + 1x1 MLP on
                    Aegean seeds 0-4. All scored on the test cells of every Aegean seed.

    python -m experiments.far_region_mlp           # both parts -> results/far_region_mlp.json
    python -m experiments.far_region_mlp bands     # or: aegean
"""
import json
import sys
import time

import numpy as np
import rasterio
import torch

import src.cnn as cnn
from experiments.aegean_prepare import AEG
from experiments.aegean_transfer import AEG_SEEDS, aegean_roles, fit_tabular, load_stack
from experiments.aegean_transfer import read as aread
from experiments.leave_region_out import FOLDS, band_roles
from src.dataset import FEATURES, load_cells
from src.evaluate import RESULTS, metrics
from src.split import DATA, ROLE_TEST, ROLE_TRAIN, ROLE_VAL, TILE_DEG, load_labels, load_roles
from src.tabular_models import TRAIN_SAMPLE, VAL_SAMPLE, sample

OUT = RESULTS / "far_region_mlp.json"
TRAIN_SEED_OFFSETS = (0, 100, 200)
NW_SEEDS = range(5)


def rmse_list(runs):
    return [round(r["rmse"], 1) for r in runs]


def part_bands(device):
    depth, labelled, t = load_labels()
    d32, d64 = depth.astype("float32"), depth.astype("float64")
    cells = load_cells()
    row, col = cells["row"], cells["col"]
    x_geo = cnn.load_inputs(cnn.INPUTS + cnn.GEOLOGY)
    out = {"ridge": [], "mlp": {}, "mlp_mean": []}
    for k, (fold, band) in enumerate(FOLDS.items()):
        t0 = time.time()
        role = band_roles(depth, labelled, t, band, seed=k)
        test = role == ROLE_TEST
        ridge = cnn.ridge_grid(cells, role[row, col], k, depth.shape)
        out["ridge"].append(metrics(d64[test], ridge[test]))
        band_tiles = [(lo, la) for lo in range(-30, -8, TILE_DEG) for la in range(band[0], band[1], TILE_DEG)]
        orig = cnn.read_tiles
        cnn.read_tiles = lambda: [{"lon_min": lo, "lat_min": la, f"seed{k}": "test"} for lo, la in band_tiles]
        try:
            per_ts = []
            for off in TRAIN_SEED_OFFSETS:
                pred, best, ep, _ = cnn.train_one("residual", k, x_geo, d32, role, ridge, t, device, cnn.MAX_EPOCHS,
                                                  arch="pointwise", train_seed=k + off)
                per_ts.append(metrics(d64[test], pred[test]))
                print(f"  {fold} MLP train seed {k + off}: {per_ts[-1]['rmse']:.1f} m ({ep} epochs)", flush=True)
        finally:
            cnn.read_tiles = orig
        out["mlp"][fold] = per_ts
        out["mlp_mean"].append(float(np.mean([r["rmse"] for r in per_ts])))
        print(f"{fold}: ridge {out['ridge'][-1]['rmse']:.1f}, MLP mean {out['mlp_mean'][-1]:.1f} "
              f"± {np.std([r['rmse'] for r in per_ts], ddof=1):.1f} m ({time.time() - t0:.0f} s)", flush=True)
    saved = json.load(open(RESULTS / "leave_region_out.json"))["runs"]
    out["ridge_matches_saved"] = bool(np.allclose(rmse_list(out["ridge"]), rmse_list(saved["Ridge (all)"]),
                                                  atol=0.5))
    out["saved_unet"] = rmse_list(saved["U-Net residual + geology"])
    out["saved_lgbm"] = rmse_list(saved["LightGBM (all)"])
    out["folds"] = list(FOLDS)
    return out


def part_aegean(device):
    nw = load_cells()
    ynw = nw["depth"].astype("float64")
    Xnw = np.column_stack([nw[f] for f in FEATURES]).astype("float32")
    with rasterio.open(DATA / "depth_480m.tif") as s:
        nw_depth, nw_t = s.read(1).astype("float32"), s.transform
    x_nw = load_stack(DATA)

    ae = dict(np.load(AEG / "cells.npz"))
    depth = aread(AEG, "depth_480m.tif")
    frac = aread(AEG, "validfrac_480m.tif")
    labelled = (frac >= 0.5) & np.isfinite(depth)
    with rasterio.open(AEG / "depth_480m.tif") as s:
        ae_t = s.transform
    yae = ae["depth"].astype("float64")
    Xae = np.column_stack([ae[f] for f in FEATURES]).astype("float32")
    x_ae = load_stack(AEG)
    row, col = ae["row"], ae["col"]
    roles = {s: aegean_roles(depth, labelled, s) for s in AEG_SEEDS}
    tests = {s: np.flatnonzero(roles[s][row, col] == ROLE_TEST) for s in AEG_SEEDS}

    # transfer: one set of models per NW Africa seed; each scored on every Aegean seed's test cells
    transfer = {}  # model -> [nw_seed][aegean_seed] rmse
    for nws in NW_SEEDS:
        t0 = time.time()
        role_grid = load_roles(nws)
        nw_role = role_grid[nw["row"], nw["col"]]
        rng = np.random.default_rng(nws)
        tr = sample(np.flatnonzero(nw_role == ROLE_TRAIN), TRAIN_SAMPLE, rng)
        va = sample(np.flatnonzero(nw_role == ROLE_VAL), VAL_SAMPLE, rng)
        ridge, gbm = fit_tabular(Xnw, ynw, tr, va, nws)
        nw_ridge_grid = np.full(nw_depth.shape, np.nan, dtype="float32")
        nw_ridge_grid[nw["row"], nw["col"]] = ridge.predict(Xnw)
        *_, mlp = cnn.train_one("residual", nws, x_nw, nw_depth, role_grid, nw_ridge_grid, nw_t, device,
                                cnn.MAX_EPOCHS, return_model=True, arch="pointwise")
        p_ridge = ridge.predict(Xae)
        rg = np.full(depth.shape, np.nan, dtype="float32")
        rg[row, col] = p_ridge
        preds = {"T ridge (all)": p_ridge, "T LightGBM (all)": gbm.predict(Xae),
                 "T ridge + MLP": cnn.apply_model(mlp, x_ae, rg, device)[row, col]}
        for name, p in preds.items():
            transfer.setdefault(name, []).append([metrics(yae[te], p[te]) for te in tests.values()])
        print(f"NW Africa seed {nws}: " + ", ".join(
            f"{n} {np.mean([r['rmse'] for r in v[-1]]):.0f}" for n, v in transfer.items())
            + f" ({time.time() - t0:.0f} s)", flush=True)

    # in-region ridge + MLP
    region = {"R ridge (all)": [], "R ridge + MLP": []}
    for s in AEG_SEEDS:
        role = roles[s]
        rc = role[row, col]
        rng = np.random.default_rng(s)
        atr = sample(np.flatnonzero(rc == ROLE_TRAIN), TRAIN_SAMPLE, rng)
        ava = sample(np.flatnonzero(rc == ROLE_VAL), VAL_SAMPLE, rng)
        r_ridge, _ = fit_tabular(Xae, yae, atr, ava, s)
        rg = np.full(depth.shape, np.nan, dtype="float32")
        rg[row, col] = r_ridge.predict(Xae)
        orig = cnn.read_tiles
        cnn.read_tiles = lambda: []
        try:
            *_, m = cnn.train_one("residual", s, x_ae, depth.astype("float32"), role, rg, ae_t, device,
                                  cnn.MAX_EPOCHS, return_model=True, arch="pointwise")
        finally:
            cnn.read_tiles = orig
        te = tests[s]
        region["R ridge (all)"].append(metrics(yae[te], rg[row[te], col[te]]))
        region["R ridge + MLP"].append(metrics(yae[te], cnn.apply_model(m, x_ae, rg, device)[row[te], col[te]]))
        print(f"Aegean seed {s}: in-region ridge {region['R ridge (all)'][-1]['rmse']:.0f}, "
              f"ridge + MLP {region['R ridge + MLP'][-1]['rmse']:.0f}", flush=True)

    saved = json.load(open(RESULTS / "aegean_transfer.json"))["runs"]
    checks = {name: bool(np.allclose([r["rmse"] for r in transfer[name][0]],
                                     [r["rmse"] for r in saved[name]], atol=0.5))
              for name in ("T ridge (all)", "T LightGBM (all)")}
    checks["R ridge (all)"] = bool(np.allclose([r["rmse"] for r in region["R ridge (all)"]],
                                               [r["rmse"] for r in saved["R ridge (all)"]], atol=0.5))
    return {"transfer": transfer, "region": region, "reproduces_saved_seed0": checks,
            "nw_seeds": list(NW_SEEDS), "aegean_seeds": list(AEG_SEEDS)}


def main():
    parts = sys.argv[1:] or ["bands", "aegean"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    out = json.loads(OUT.read_text()) if OUT.exists() else {}
    if "bands" in parts:
        out["bands"] = part_bands(device)
        OUT.write_text(json.dumps(out, indent=1))
    if "aegean" in parts:
        out["aegean"] = part_aegean(device)
        OUT.write_text(json.dumps(out, indent=1))
    print("saved", OUT)


if __name__ == "__main__":
    main()
