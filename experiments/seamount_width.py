"""
E45. How small a seamount can the models see? (descriptive; plan in docs/report_notes.md 7.35, written before
running). Answers the feedback point on the limits of satellite-gravity resolution with a feature-scale test.

Features: the seamounts/ridges of the shape census (E27, experiments/feature_census.py) with both flanks
measured. For every feature whose peak lies in a test tile of seeds 0-9:
    true height       = true depth at the peak - the shallower true depth at the two flank bases (E27 rule)
    predicted height  = prediction at the peak - the shallower prediction at the same two base positions
    height recovery   = predicted / true height   (1 = full height, 0 = flat, < 0 = a hollow)
Added after the first run (post hoc, see notes 7.36): the rule above is biased on a sloping margin, where the
up-slope base is shallow even without a seamount. "Detrended" uses instead the height of the peak above the
straight line between the two bases (distance-weighted), for the truth and the predictions alike.
The census here skips E27's steepness rule (>= 3 slope values), which is not needed: 369 features instead of 365.
Saved test predictions only (no retraining). A feature-seed pair counts only if all three positions have a
prediction. Width bins: half-height width < 2, 2-4, 4-8, >= 8 km.

    python -m experiments.seamount_width     # -> results/seamount_width.json
"""
import json

import numpy as np
from scipy import ndimage

from experiments.feature_census import (CELL_KM, MIN_CELLS, MIN_SIDE_COVER, TERRAIN, TPI_MIN, crossing,
                                        side_profile)
from src.evaluate import RESULTS
from src.split import CONFIRM_SEEDS, SEEDS, cell_lonlat, load_labels

MODELS = [("Classical", "main", "linear"), ("Ridge", "main", "ridge"), ("LightGBM", "main", "lgbm"),
          ("Ridge + MLP", "ctx", "pointwise"), ("Ridge + U-Net", "ctx", "unet")]
WIDTH_EDGES = [0, 2, 4, 8, np.inf]
WIDTH_LABELS = ["< 2 km", "2-4 km", "4-8 km", ">= 8 km"]


def census(d, tpi, lat):
    """E27 features with the grid positions of the peak and the two flank bases (same rules as feature_census)."""
    regions, n = ndimage.label(np.isfinite(d) & np.isfinite(tpi) & (tpi >= TPI_MIN), structure=np.ones((3, 3)))
    sizes = ndimage.sum(np.ones_like(regions), regions, index=np.arange(1, n + 1))
    slices = ndimage.find_objects(regions)
    feats = []
    for k in range(n):
        if sizes[k] < MIN_CELLS:
            continue
        sl = slices[k]
        rr, cc = np.nonzero(regions[sl] == k + 1)
        rr, cc = rr + sl[0].start, cc + sl[1].start
        i = np.argmax(d[rr, cc])
        r0, c0 = rr[i], cc[i]
        coslat = np.cos(np.radians(lat[r0, c0]))
        xy = np.column_stack([cc * CELL_KM * coslat, -rr * CELL_KM])
        xy -= xy.mean(0)
        _, evecs = np.linalg.eigh(np.cov(xy.T))
        u = evecs[:, 0]
        sides = [side_profile(d, r0, c0, sgn * u[0], sgn * u[1], coslat) for sgn in (1, -1)]
        if min(np.isfinite(v).mean() for _, v, _, _ in sides) < MIN_SIDE_COVER:
            continue
        base_idx = [int(np.nanargmin(v)) for _, v, _, _ in sides]
        bases = [v[j] for (_, v, _, _), j in zip(sides, base_idx)]
        height = d[r0, c0] - max(bases)
        if height < TPI_MIN:
            continue
        cross = [crossing(v, d[r0, c0] - height / 2) for _, v, _, _ in sides]
        if None in cross:
            continue
        width = sides[0][0][cross[0]] + sides[1][0][cross[1]]
        base_rc = [(int(rows[j]), int(cols[j])) for (_, _, rows, cols), j in zip(sides, base_idx)]
        dist = [float(s[j]) for (s, _, _, _), j in zip(sides, base_idx)]
        wts = (dist[1] / sum(dist), dist[0] / sum(dist))  # linear interpolation of the bases at the peak
        det = d[r0, c0] - (wts[0] * bases[0] + wts[1] * bases[1])
        feats.append(dict(peak=(int(r0), int(c0)), bases=base_rc, width_km=float(width), height_m=float(height),
                          wts=wts, det_height_m=float(det)))
    return feats


def main():
    depth, labelled, transform = load_labels()
    d = np.where(labelled, depth, np.nan).astype("float64")
    tpi = np.load(TERRAIN)["tpi"]
    _, lat = cell_lonlat(transform, d.shape)
    lat = np.broadcast_to(lat, d.shape)
    feats = census(d, tpi, lat)
    print(f"census features with both flanks measured: {len(feats)} (E27: 365)")

    main_p = np.load(RESULTS / "main_preds.npz")
    ctx_p = np.load(RESULTS / "context_vs_pointwise_preds.npz")
    h, w = d.shape
    rec = {m: {b: [] for b in WIDTH_LABELS} for m, _, _ in MODELS}
    rec_det = {m: {b: [] for b in WIDTH_LABELS} for m, _, _ in MODELS}
    records = []  # one per feature-seed pair: feature index, detrended recovery per model
    used = {b: set() for b in WIDTH_LABELS}
    pairs = {b: 0 for b in WIDTH_LABELS}
    for seed in list(SEEDS) + list(CONFIRM_SEEDS):
        flat = main_p[f"s{seed}_flat"]
        grids = {}
        for m, src, key in MODELS:
            g = np.full(h * w, np.nan)
            g[flat] = (main_p if src == "main" else ctx_p)[f"s{seed}_{key}"]
            grids[m] = g.reshape(h, w)
        for i, f in enumerate(feats):
            pos = [f["peak"]] + f["bases"]
            if not all(np.isfinite(grids[m][r, c]) for m, _, _ in MODELS for r, c in pos):
                continue
            b = WIDTH_LABELS[int(np.digitize(f["width_km"], WIDTH_EDGES[1:-1]))]
            used[b].add(i)
            pairs[b] += 1
            for m, _, _ in MODELS:
                g = grids[m]
                ph = g[pos[0]] - max(g[pos[1]], g[pos[2]])
                rec[m][b].append(ph / f["height_m"])
                pd = g[pos[0]] - (f["wts"][0] * g[pos[1]] + f["wts"][1] * g[pos[2]])
                rec_det[m][b].append(pd / f["det_height_m"])
            records.append((i, {m: rec_det[m][b][-1] for m, _, _ in MODELS}))

    out = {"n_census_features": len(feats), "width_bins": WIDTH_LABELS}
    for metric, R, hkey in (("plan rule (shallower base)", rec, "height_m"),
                            ("detrended (line between bases)", rec_det, "det_height_m")):
        out[metric] = summarise(metric, R, hkey, feats, used, pairs)
    out["checks (post hoc, after an external review)"] = checks(feats, records)
    (RESULTS / "seamount_width.json").write_text(json.dumps(out, indent=1))
    print("\nsaved results/seamount_width.json")


def checks(feats, records):
    """(a) each feature counted once (median over its seeds first); (b) width effect at matched height: only
    features whose detrended true height is 150-450 m, the range shared by all width bins."""
    per_feat = {}
    for i, r in records:
        per_feat.setdefault(i, []).append(r)
    out = {}
    for name, keep in (("each feature once", lambda f: True),
                       ("each feature once, height 150-450 m", lambda f: 150 <= f["det_height_m"] <= 450)):
        print(f"\ncheck: {name} (detrended recovery, median over features)")
        out[name] = {}
        for b in WIDTH_LABELS:
            ids = [i for i in per_feat if keep(feats[i]) and WIDTH_LABELS[int(np.digitize(
                feats[i]["width_km"], WIDTH_EDGES[1:-1]))] == b]
            row = {"features": len(ids),
                   "median_height_m": float(np.median([feats[i]["det_height_m"] for i in ids])) if ids else None}
            for m, _, _ in MODELS:
                v = [np.median([r[m] for r in per_feat[i]]) for i in ids]
                row[m] = float(np.median(v)) if v else None
            out[name][b] = row
            print(f"  {b:8s} features {row['features']:3d}  median height {row['median_height_m'] or 0:5.0f} m  "
                  + "  ".join(f"{m} {row[m]:.2f}" for m, _, _ in MODELS if row[m] is not None))
    # (c) by detrended true height, all widths
    print("\ncheck: by true height, each feature once (detrended recovery, median over features)")
    out["by height, each feature once"] = {}
    for lo, hi in ((0, 300), (300, 600), (600, np.inf)):
        ids = [i for i in per_feat if lo <= feats[i]["det_height_m"] < hi]
        row = {"features": len(ids),
               "median_width_km": float(np.median([feats[i]["width_km"] for i in ids])) if ids else None}
        for m, _, _ in MODELS:
            v = [np.median([r[m] for r in per_feat[i]]) for i in ids]
            row[m] = float(np.median(v)) if v else None
        out["by height, each feature once"][f"{lo}-{hi} m"] = row
        print(f"  {lo:>4}-{hi:<5} m features {row['features']:3d}  median width {row['median_width_km'] or 0:4.1f} km  "
              + "  ".join(f"{m} {row[m]:.2f}" for m, _, _ in MODELS if row[m] is not None))
    return out


def summarise(metric, rec, hkey, feats, used, pairs):
    out = {}
    print(f"\nheight recovery, {metric}: median [IQR] over feature-seed pairs, seeds 0-9")
    print(f"  {'width':8s} {'pairs':>5s} {'feat':>4s} {'true h':>6s} " + " ".join(f"{m:>20s}" for m, _, _ in MODELS))
    for b in WIDTH_LABELS:
        hs = [feats[i][hkey] for i in used[b]]
        row = {"pairs": pairs[b], "features": len(used[b]),
               "median_true_height_m": float(np.median(hs)) if hs else None, "models": {}}
        cols = []
        for m, _, _ in MODELS:
            v = np.array(rec[m][b])
            if v.size:
                q1, q2, q3 = np.percentile(v, [25, 50, 75])
                row["models"][m] = {"median": float(q2), "q25": float(q1), "q75": float(q3)}
                cols.append(f"{q2:5.2f} [{q1:5.2f},{q3:5.2f}]")
            else:
                cols.append(f"{'—':>20s}")
        print(f"  {b:8s} {pairs[b]:5d} {len(used[b]):4d} {row['median_true_height_m'] or 0:6.0f} "
              + " ".join(f"{c:>20s}" for c in cols))
        out[b] = row
    return out


if __name__ == "__main__":
    main()
