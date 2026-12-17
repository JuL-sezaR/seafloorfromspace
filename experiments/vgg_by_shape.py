"""
E55. VGG gain by seamount shape: the proposal's hypothesis 2 ("VGG helps most over small, steep features").
Plan in docs/report_notes.md 7.46, written before running. Exploratory follow-up on examined seeds 0-9.

Features: the E27 census (experiments/feature_census.py rules, incl. steepness) in E27's four groups (median
width 3.35 km, median steepness 9.03 deg). Metric: E45 detrended height recovery per feature-seed pair.
VGG gain = recovery with VGG - recovery without VGG, for LightGBM (primary), ridge and ridge + 1x1 MLP.
With-VGG predictions are the saved ones; without-VGG models are trained here with the same protocol.

    python -m experiments.vgg_by_shape     # -> results/vgg_by_shape.json
"""
import json
import time
import warnings

import lightgbm as lgb
import numpy as np
import torch
from scipy import ndimage

import src.cnn as cnn
from experiments.feature_census import (CELL_KM, MIN_CELLS, MIN_SIDE_COVER, TERRAIN, TPI_MIN, crossing,
                                        side_profile)
from src.dataset import FEATURES, load_cells
from src.evaluate import RESULTS
from src.split import CONFIRM_SEEDS, ROLE_TEST, ROLE_TRAIN, ROLE_VAL, SEEDS, cell_lonlat, load_labels, load_roles
from src.tabular_models import LGB_PARAMS, TRAIN_SAMPLE, VAL_SAMPLE, make_ridge, sample

NO_VGG = [f for f in FEATURES if f not in ("vgg", "vgg_s20")]
MODELS = ["LightGBM", "Ridge", "Ridge + MLP"]
GROUPS = ["narrow-steep", "wide-steep", "narrow-less steep", "wide-less steep"]
MIN_PER_GROUP = 3


def census(d, tpi, slope, lat):
    """E27 features (same rules, incl. >= 3 slope values) with peak/base positions and detrended height."""
    regions, n = ndimage.label(np.isfinite(d) & np.isfinite(tpi) & (tpi >= TPI_MIN), structure=np.ones((3, 3)))
    sizes = ndimage.sum(np.ones_like(regions), regions, index=np.arange(1, n + 1))
    slices = ndimage.find_objects(regions)
    feats = []
    for k in range(n):
        if sizes[k] < MIN_CELLS:
            continue
        rr, cc = np.nonzero(regions[slices[k]] == k + 1)
        rr, cc = rr + slices[k][0].start, cc + slices[k][1].start
        i = np.argmax(d[rr, cc])
        r0, c0 = rr[i], cc[i]
        coslat = np.cos(np.radians(lat[r0, c0]))
        xy = np.column_stack([cc * CELL_KM * coslat, -rr * CELL_KM])
        xy -= xy.mean(0)
        u = np.linalg.eigh(np.cov(xy.T))[1][:, 0]
        sides = [side_profile(d, r0, c0, sgn * u[0], sgn * u[1], coslat) for sgn in (1, -1)]
        if min(np.isfinite(v).mean() for _, v, _, _ in sides) < MIN_SIDE_COVER:
            continue
        bidx = [int(np.nanargmin(v)) for _, v, _, _ in sides]
        bases = [v[j] for (_, v, _, _), j in zip(sides, bidx)]
        height = d[r0, c0] - max(bases)
        if height < TPI_MIN:
            continue
        cross = [crossing(v, d[r0, c0] - height / 2) for _, v, _, _ in sides]
        if None in cross:
            continue
        sl = [slope[r0, c0]]
        for (s, v, rows, cols), j in zip(sides, cross):
            sl += list(slope[rows[:j + 1], cols[:j + 1]])
        sl = np.array(sl, dtype="float64")
        if np.isfinite(sl).sum() < 3:
            continue
        dist = [float(s[j]) for (s, _, _, _), j in zip(sides, bidx)]
        wts = (dist[1] / sum(dist), dist[0] / sum(dist))
        feats.append(dict(peak=(int(r0), int(c0)),
                          bases=[(int(rows[j]), int(cols[j])) for (_, _, rows, cols), j in zip(sides, bidx)],
                          wts=wts, width_km=float(sides[0][0][cross[0]] + sides[1][0][cross[1]]),
                          steep_deg=float(np.nanpercentile(sl, 75)),
                          det_height_m=float(d[r0, c0] - (wts[0] * bases[0] + wts[1] * bases[1]))))
    return feats


def recovery(g, f):
    (pr, pc), (b0, b1) = f["peak"], f["bases"]
    vals = [g[pr, pc], g[b0], g[b1]]
    if not np.all(np.isfinite(vals)):
        return None
    return (vals[0] - (f["wts"][0] * vals[1] + f["wts"][1] * vals[2])) / f["det_height_m"]


def main():
    warnings.filterwarnings("ignore")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    depth, labelled, t = load_labels()
    d = np.where(labelled, depth, np.nan).astype("float64")
    z = np.load(TERRAIN)
    _, lat = cell_lonlat(t, d.shape)
    feats = census(d, z["tpi"], z["slope"], np.broadcast_to(lat, d.shape))
    census_meta = json.load(open(RESULTS / "feature_census.json"))
    w_med, s_med = census_meta["width_median_km"], census_meta["steep_median_deg"]
    for f in feats:
        f["group"] = ("narrow" if f["width_km"] <= w_med else "wide") + "-" + \
                     ("steep" if f["steep_deg"] > s_med else "less steep")
    print(f"census: {len(feats)} features (E27: {census_meta['n_features']})", flush=True)

    cells = load_cells()
    row, col = cells["row"], cells["col"]
    y = cells["depth"].astype("float64")
    X = np.column_stack([cells[f] for f in NO_VGG]).astype("float32")
    x_nv = cnn.load_inputs(("grav_480m.tif",) + cnn.GEOLOGY)
    main_p = np.load(RESULTS / "main_preds.npz")
    ctx_p = np.load(RESULTS / "context_vs_pointwise_preds.npz")
    h, w = depth.shape
    pairs = []  # (seed, feature index, {model: (with, without)})
    for seed in list(SEEDS) + list(CONFIRM_SEEDS):
        t0 = time.time()
        role_grid = load_roles(seed)
        role = role_grid[row, col]
        rng = np.random.default_rng(seed)
        tr = sample(np.flatnonzero(role == ROLE_TRAIN), TRAIN_SAMPLE, rng)
        va = sample(np.flatnonzero(role == ROLE_VAL), VAL_SAMPLE, rng)
        te = np.flatnonzero(role == ROLE_TEST)

        def grid(vals, idx_r, idx_c):
            g = np.full((h, w), np.nan)
            g[idx_r, idx_c] = vals
            return g

        flat = main_p[f"s{seed}_flat"]
        fr, fc = flat // w, flat % w
        with_vgg = {"LightGBM": grid(main_p[f"s{seed}_lgbm"], fr, fc), "Ridge": grid(main_p[f"s{seed}_ridge"], fr, fc),
                    "Ridge + MLP": grid(ctx_p[f"s{seed}_pointwise"], fr, fc)}
        ridge_nv = make_ridge(0.01).fit(X[tr], y[tr])
        gbm = lgb.LGBMRegressor(random_state=seed, **LGB_PARAMS)
        gbm.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], callbacks=[lgb.early_stopping(100, verbose=False)])
        rg = cnn.ridge_grid(cells, role, seed, depth.shape, features=NO_VGG)
        mlp, *_ = cnn.train_one("residual", seed, x_nv, depth.astype("float32"), role_grid, rg, t, device,
                                cnn.MAX_EPOCHS, arch="pointwise")
        test = role_grid == ROLE_TEST
        without = {"LightGBM": grid(gbm.predict(X[te]), row[te], col[te]),
                   "Ridge": grid(ridge_nv.predict(X[te]), row[te], col[te]),
                   "Ridge + MLP": np.where(test, mlp, np.nan)}
        n = 0
        for i, f in enumerate(feats):
            rec = {m: (recovery(with_vgg[m], f), recovery(without[m], f)) for m in MODELS}
            if all(a is not None and b is not None for a, b in rec.values()):
                pairs.append((seed, i, rec))
                n += 1
        print(f"seed {seed}: {n} feature pairs ({time.time() - t0:.0f} s)", flush=True)

    out = {"n_features": len(feats), "n_pairs": len(pairs), "groups": {}, "claims": {}, "matched_height": {}}
    print("\nVGG gain in height recovery (with - without), feature-seed pairs, seeds 0-9")
    for gname in GROUPS:
        sel = [p for p in pairs if feats[p[1]]["group"] == gname]
        row_ = {"pairs": len(sel), "features": len({p[1] for p in sel}),
                "median_height_m": float(np.median([feats[p[1]]["det_height_m"] for p in sel])) if sel else None}
        for m in MODELS:
            g = np.array([p[2][m][0] - p[2][m][1] for p in sel])
            row_[m] = {"median_gain": float(np.median(g)) if g.size else None,
                       "mean_gain": float(np.mean(g)) if g.size else None,
                       "share_helped": float(np.mean(g > 0)) if g.size else None,
                       "median_recovery_with": float(np.median([p[2][m][0] for p in sel])) if sel else None}
        out["groups"][gname] = row_
        print(f"  {gname:18s} pairs {row_['pairs']:3d} features {row_['features']:3d} height {row_['median_height_m'] or 0:4.0f} m  "
              + "  ".join(f"{m}: {row_[m]['median_gain']:+.3f} ({row_[m]['share_helped']:.0%} helped)"
                          for m in MODELS if row_[m]["median_gain"] is not None))

    def verdict(dv):
        wins = int((dv > 0).sum())
        if dv.size == 0:
            return "no seeds"
        if wins == dv.size:
            return "confirmed"
        if wins >= dv.size - 2 and dv.size > 1 and dv.mean() > dv.std(ddof=1):
            return "supported"
        return "not confirmed"

    for m in MODELS:
        diffs, used = [], []
        for seed in list(SEEDS) + list(CONFIRM_SEEDS):
            gains = {}
            for gname in ("narrow-steep", "wide-less steep"):
                gains[gname] = [p[2][m][0] - p[2][m][1] for p in pairs if p[0] == seed and feats[p[1]]["group"] == gname]
            if min(len(v) for v in gains.values()) >= MIN_PER_GROUP:
                diffs.append(np.mean(gains["narrow-steep"]) - np.mean(gains["wide-less steep"]))
                used.append(seed)
        dv = np.array(diffs)
        name = f"V1 {m}: VGG gain narrow-steep > wide-less steep" + (" (primary)" if m == "LightGBM" else "")
        out["claims"][name] = {"seeds_used": used, "diffs": dv.round(4).tolist(),
                               "mean": float(dv.mean()) if dv.size else None, "verdict": verdict(dv)}
        print(f"{name}: seeds used {len(used)}, mean diff {dv.mean() if dv.size else float('nan'):+.3f}, "
              f"holds in {(dv > 0).sum()}/{dv.size} -> {verdict(dv).upper()}")

    print("\nmatched height (150-450 m), median VGG gain by width")
    for label, keep in (("narrow (<= median width)", lambda f: f["width_km"] <= w_med),
                        ("wide (> median width)", lambda f: f["width_km"] > w_med)):
        sel = [p for p in pairs if 150 <= feats[p[1]]["det_height_m"] <= 450 and keep(feats[p[1]])]
        row_ = {"pairs": len(sel)}
        for m in MODELS:
            g = np.array([p[2][m][0] - p[2][m][1] for p in sel])
            row_[m] = float(np.median(g)) if g.size else None
        out["matched_height"][label] = row_
        print(f"  {label:26s} pairs {len(sel):3d}  " + "  ".join(f"{m} {row_[m]:+.3f}" for m in MODELS if row_[m] is not None))
    (RESULTS / "vgg_by_shape.json").write_text(json.dumps(out, indent=1))
    print("saved results/vgg_by_shape.json")


if __name__ == "__main__":
    main()
