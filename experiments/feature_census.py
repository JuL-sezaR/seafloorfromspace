"""
Shape census (step 1 of a suggested H3 follow-up): how many seamounts/ridges have BOTH flanks surveyed by
multibeam, so that their width and steepness can be measured? Uses the TRUE depth only; no model is trained
and no model error is looked at.

Features
    connected regions (8-neighbour) of labelled cells with TPI >= 100 m (the E14 seamount/ridge rule),
    at least 4 cells. Peak = shallowest cell of the region.
Cross-section
    through the peak, perpendicular to the region's long axis (principal axis of its cells, in km);
    sampled every cell (~0.48 km) out to 15 km on each side.
Per side
    base = deepest labelled sample on that side; height = peak - the SHALLOWER of the two bases;
    half-height crossing = first sample from the peak outward that is at or below peak - height / 2.
"Both flanks measured" requires, on each side:
    a half-height crossing, no gap of more than 2 unsurveyed samples between the peak and the crossing,
    and >= 70% of that side's samples surveyed; and height >= 100 m.
Measures
    width = horizontal distance between the two half-height crossings (km)
    steepness = 75th percentile of the cell slope (src.terrain) on the profile from the crossing on one
                side to the crossing on the other side (degrees)
Groups
    narrow/wide and steep/less steep split at the MEDIANS of the measured features (descriptive thresholds,
    "relative to this NW Africa sample").
Counts
    features and distinct 2-degree tiles per group, overall and in the test tiles of each seed 0-9.

    python -m experiments.feature_census     # -> results/feature_census.json, figures/feature_census.png
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

from src.evaluate import RESULTS
from src.split import CONFIRM_SEEDS, ROLE_TEST, SEEDS, TILE_DEG, cell_lonlat, load_labels, load_roles

TERRAIN = "data/terrain_480m.npz"
TPI_MIN = 100.0
MIN_CELLS = 4
HALF_LEN_KM = 15.0
MAX_GAP = 2
MIN_SIDE_COVER = 0.7
CELL_KM = 0.4787  # north-south size of a 1/231 degree cell


def side_profile(d, r0, c0, u_east, u_north, coslat):
    """Depth samples from the peak outward along a unit direction (east, north) in km; NaN if unsurveyed."""
    n = int(HALF_LEN_KM / CELL_KM)
    s = np.arange(1, n + 1) * CELL_KM
    rows = np.rint(r0 - s * u_north / CELL_KM).astype(int)
    cols = np.rint(c0 + s * u_east / (CELL_KM * coslat)).astype(int)
    h, w = d.shape
    ok = (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)
    vals = np.full(n, np.nan)
    vals[ok] = d[rows[ok], cols[ok]]
    return s, vals, rows, cols


def crossing(vals, level):
    """Index of the first sample at or below level; None if a gap > MAX_GAP comes first or never reached."""
    gap = 0
    for i, v in enumerate(vals):
        if np.isnan(v):
            gap += 1
            if gap > MAX_GAP:
                return None
            continue
        gap = 0
        if v <= level:
            return i
    return None


def main():
    depth, labelled, transform = load_labels()
    d = np.where(labelled, depth, np.nan).astype("float64")
    z = np.load(TERRAIN)
    tpi, slope = z["tpi"], z["slope"]
    lon, lat = cell_lonlat(transform, d.shape)
    lon, lat = np.broadcast_to(lon, d.shape), np.broadcast_to(lat, d.shape)

    regions, n_regions = ndimage.label(labelled & np.isfinite(tpi) & (tpi >= TPI_MIN), structure=np.ones((3, 3)))
    sizes = ndimage.sum(np.ones_like(regions), regions, index=np.arange(1, n_regions + 1))
    slices = ndimage.find_objects(regions)
    reasons = {"too small": 0, "no crossing / gap on a side": 0, "side < 70% surveyed": 0, "height < 100 m": 0,
               "< 3 slope values on the profile": 0}
    feats = []
    for k in range(n_regions):
        if sizes[k] < MIN_CELLS:
            reasons["too small"] += 1
            continue
        sl = slices[k]
        rr, cc = np.nonzero(regions[sl] == k + 1)
        rr, cc = rr + sl[0].start, cc + sl[1].start
        i = np.argmax(d[rr, cc])
        r0, c0 = rr[i], cc[i]
        coslat = np.cos(np.radians(lat[r0, c0]))
        xy = np.column_stack([cc * CELL_KM * coslat, -rr * CELL_KM])
        xy -= xy.mean(0)
        evals, evecs = np.linalg.eigh(np.cov(xy.T))
        u = evecs[:, 0]  # minor axis = across the feature
        aspect = float(np.sqrt(evals[1] / max(evals[0], 1e-9)))
        peak = d[r0, c0]
        sides = [side_profile(d, r0, c0, sgn * u[0], sgn * u[1], coslat) for sgn in (1, -1)]
        cover = [np.isfinite(v).mean() for _, v, _, _ in sides]
        if min(cover) < MIN_SIDE_COVER:
            reasons["side < 70% surveyed"] += 1
            continue
        bases = [np.nanmin(v) for _, v, _, _ in sides]
        height = peak - max(bases)
        if height < TPI_MIN:
            reasons["height < 100 m"] += 1
            continue
        level = peak - height / 2
        cross = [crossing(v, level) for _, v, _, _ in sides]
        if None in cross:
            reasons["no crossing / gap on a side"] += 1
            continue
        width = sides[0][0][cross[0]] + sides[1][0][cross[1]]
        sl_vals = [slope[r0, c0]]
        for (s, v, rows, cols), j in zip(sides, cross):
            sl_vals += list(slope[rows[:j + 1], cols[:j + 1]])
        sl_vals = np.array(sl_vals, dtype="float64")
        if np.isfinite(sl_vals).sum() < 3:  # slope needs all 4 neighbours surveyed
            reasons["< 3 slope values on the profile"] += 1
            continue
        steep = float(np.nanpercentile(sl_vals, 75))
        tile = (int(np.floor(lon[r0, c0] / TILE_DEG) * TILE_DEG), int(np.floor(lat[r0, c0] / TILE_DEG) * TILE_DEG))
        feats.append(dict(row=int(r0), col=int(c0), width_km=float(width), steep_deg=steep, height_m=float(height),
                          peak_m=float(peak), n_cells=int(sizes[k]), aspect=aspect, tile=tile))

    print(f"TPI >= {TPI_MIN:.0f} m regions: {n_regions:,}")
    for k, v in reasons.items():
        print(f"   rejected, {k}: {v:,}")
    n = len(feats)
    print(f"features with both flanks measured: {n:,} in {len({f['tile'] for f in feats})} tiles")
    W = np.array([f["width_km"] for f in feats])
    S = np.array([f["steep_deg"] for f in feats])
    H = np.array([f["height_m"] for f in feats])
    w_med, s_med = float(np.median(W)), float(np.median(S))
    print(f"width km: median {w_med:.1f} (p10 {np.percentile(W, 10):.1f}, p90 {np.percentile(W, 90):.1f}); "
          f"steepness deg: median {s_med:.1f} (p10 {np.percentile(S, 10):.1f}, p90 {np.percentile(S, 90):.1f}); "
          f"height m: median {np.median(H):.0f}")
    groups = {}
    for f in feats:
        g = ("narrow" if f["width_km"] <= w_med else "wide") + "-" + ("steep" if f["steep_deg"] > s_med else "less steep")
        f["group"] = g
        groups.setdefault(g, []).append(f)
    order = ["narrow-steep", "wide-steep", "narrow-less steep", "wide-less steep"]
    summary = {g: {"features": len(groups.get(g, [])), "tiles": len({f["tile"] for f in groups.get(g, [])})}
               for g in order}

    per_seed = {g: [] for g in order}
    per_seed_tiles = {g: [] for g in order}
    seeds = list(SEEDS) + list(CONFIRM_SEEDS)
    for seed in seeds:
        role = load_roles(seed)
        for g in order:
            fs = [f for f in groups.get(g, []) if role[f["row"], f["col"]] == ROLE_TEST]
            per_seed[g].append(len(fs))
            per_seed_tiles[g].append(len({f["tile"] for f in fs}))
    print(f"\n{'group':18s} {'features':>8s} {'tiles':>6s}   test features per seed 0-9 (test tiles)")
    for g in order:
        print(f"{g:18s} {summary[g]['features']:8d} {summary[g]['tiles']:6d}   "
              + " ".join(f"{a}({b})" for a, b in zip(per_seed[g], per_seed_tiles[g])))
        summary[g]["test_features_per_seed"] = per_seed[g]
        summary[g]["test_tiles_per_seed"] = per_seed_tiles[g]

    fig, ax = plt.subplots(figsize=(7.5, 5.5), constrained_layout=True)
    colors = {"narrow-steep": "#d62828", "wide-steep": "#f77f00", "narrow-less steep": "#2f6fd0",
              "wide-less steep": "#7f7f7f"}
    for g in order:
        fs = groups.get(g, [])
        ax.scatter([f["width_km"] for f in fs], [f["steep_deg"] for f in fs], s=10, alpha=0.6, color=colors[g],
                   label=f"{g} ({len(fs)} features, {summary[g]['tiles']} tiles)")
    ax.axvline(w_med, color="k", lw=0.8, ls="--")
    ax.axhline(s_med, color="k", lw=0.8, ls="--")
    ax.set_xscale("log")
    ax.set_xlabel("Width at half height (km)")
    ax.set_ylabel("Steepness: 75th percentile of flank slope (°)")
    ax.set_title("Seamounts/ridges with both flanks surveyed (true depth only; lines = medians)", loc="left",
                 fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.3)
    fig.savefig("figures/feature_census.png", dpi=150)
    print("saved figures/feature_census.png")

    out = dict(n_regions=int(n_regions), rejected=reasons, n_features=n, width_median_km=w_med,
               steep_median_deg=s_med, groups=summary, seeds=seeds,
               rules=dict(tpi_min=TPI_MIN, min_cells=MIN_CELLS, half_len_km=HALF_LEN_KM, max_gap=MAX_GAP,
                          min_side_cover=MIN_SIDE_COVER))
    (RESULTS / "feature_census.json").write_text(json.dumps(out, indent=1))
    print("saved results/feature_census.json")


if __name__ == "__main__":
    main()
