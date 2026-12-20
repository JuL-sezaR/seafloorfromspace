"""
E62. Extended error analysis (plan: docs/report_notes.md 7.63; descriptive, no retraining).

Saved test predictions of the five main models, seeds 0-9:
    results/main_preds.npz                   classical linear, ridge, LightGBM
    results/context_vs_pointwise_preds.npz   ridge + MLP, ridge + U-Net
Per model: RMSE, MAE, bias (prediction - measurement), share within +/-100 m, P90/P99 of |error| (mean over seeds);
bias by water depth; RMSE by sediment thickness and by satellite gravity error; per-tile RMSE spread.

    python -m experiments.error_breakdown_extended      # -> results/error_breakdown_extended.json
"""
import json

import numpy as np

from src.evaluate import RESULTS
from src.linear_baseline import read
from src.split import CONFIRM_SEEDS, SEEDS, cell_lonlat, load_labels, tile_corner

SEEDS_ALL = list(SEEDS) + list(CONFIRM_SEEDS)
MODELS = [("Classical", "main", "linear"), ("Ridge", "main", "ridge"), ("LightGBM", "main", "lgbm"),
          ("Ridge + MLP", "ctx", "pointwise"), ("Ridge + U-Net", "ctx", "unet")]
BINS = {
    "depth": ([0, 1000, 2000, 3000, 4000, 5000, np.inf], ["<1 km", "1-2 km", "2-3 km", "3-4 km", "4-5 km", ">5 km"]),
    "sediment": ([0, 500, 1000, 2000, 4000, np.inf], ["<0.5 km", "0.5-1 km", "1-2 km", "2-4 km", ">4 km"]),
    "grav_error": ([0, 1, 2, 4, np.inf], ["<1 mGal", "1-2 mGal", "2-4 mGal", ">4 mGal"]),
}
MIN_CELLS = 500


def main():
    depth, _, t = load_labels()
    d = depth.ravel().astype("float64")
    sed = read("sed_480m.tif").ravel()
    gerr = read("grav_error_480m.tif").ravel()
    lon, lat = cell_lonlat(t, depth.shape)
    lo0, la0 = tile_corner(lon.ravel(), lat.ravel())
    tile = lo0 * 1000 + la0
    mp, cp = np.load(RESULTS / "main_preds.npz"), np.load(RESULTS / "context_vs_pointwise_preds.npz")

    names = [m for m, _, _ in MODELS]
    stats = {m: {k: [] for k in ("rmse", "mae", "bias", "within100", "p90", "p99")} for m in names}
    by = {g: {m: {b: [] for b in labels} for m in names} for g, (_, labels) in BINS.items()}
    bias_depth = {m: {b: [] for b in BINS["depth"][1]} for m in names}
    tile_err = {m: {} for m in names}     # tile -> list of squared errors (all seeds)
    share = {g: {b: 0 for b in labels} for g, (_, labels) in BINS.items()}
    for seed in SEEDS_ALL:
        flat = mp[f"s{seed}_flat"]
        assert np.array_equal(flat, cp[f"s{seed}_flat"])
        y = d[flat]
        vals = {"depth": -y, "sediment": sed[flat], "grav_error": gerr[flat]}
        idx = {g: np.digitize(vals[g], edges[1:-1]) for g, (edges, _) in BINS.items()}
        ok = {g: np.isfinite(vals[g]) for g in BINS}
        for g, (_, labels) in BINS.items():
            for i, b in enumerate(labels):
                share[g][b] += int(((idx[g] == i) & ok[g]).sum())
        tl = tile[flat]
        for m, src, key in MODELS:
            p = (mp if src == "main" else cp)[f"s{seed}_{key}"].astype("float64")
            e = p - y
            a = np.abs(e)
            for k, v in (("rmse", np.sqrt(np.mean(e * e))), ("mae", a.mean()), ("bias", e.mean()),
                         ("within100", np.mean(a <= 100)), ("p90", np.percentile(a, 90)), ("p99", np.percentile(a, 99))):
                stats[m][k].append(float(v))
            for g, (_, labels) in BINS.items():
                for i, b in enumerate(labels):
                    s = (idx[g] == i) & ok[g]
                    by[g][m][b].append(float(np.sqrt(np.mean(e[s] ** 2))) if s.sum() >= MIN_CELLS else None)
                    if g == "depth":
                        bias_depth[m][b].append(float(e[s].mean()) if s.sum() >= MIN_CELLS else None)
            for k in np.unique(tl):
                tile_err[m].setdefault(int(k), []).append(e[tl == k] ** 2)

    def mean(v):
        v = [x for x in v if x is not None]
        return float(np.mean(v)) if v else None

    out = {"overall": {m: {k: mean(v) for k, v in s.items()} for m, s in stats.items()},
           "overall_std": {m: {k: float(np.std(v)) for k, v in s.items()} for m, s in stats.items()},
           "bias_by_depth": {m: {b: mean(v) for b, v in bd.items()} for m, bd in bias_depth.items()},
           "rmse_by": {g: {m: {b: mean(v) for b, v in mb.items()} for m, mb in gm.items()} for g, gm in by.items()},
           "share": {g: {b: n / max(1, sum(s.values())) for b, n in s.items()} for g, s in share.items()},
           "tiles": {}}
    print("overall, mean over seeds 0-9")
    print(f"  {'model':14s} {'RMSE':>6s} {'MAE':>6s} {'bias':>6s} {'+-100m':>7s} {'P90':>6s} {'P99':>6s}")
    for m in names:
        o = out["overall"][m]
        print(f"  {m:14s} {o['rmse']:6.0f} {o['mae']:6.0f} {o['bias']:+6.0f} {o['within100']:7.1%} {o['p90']:6.0f} {o['p99']:6.0f}")
    print("\nbias (m) by water depth, mean over seeds; negative = too deep")
    for m in names:
        print(f"  {m:14s} " + " ".join(f"{b}: {v:+5.0f}" for b, v in out["bias_by_depth"][m].items()))
    for g in ("sediment", "grav_error"):
        print(f"\nRMSE by {g} (share of test cells)")
        print("  " + " ".join(f"{b} ({out['share'][g][b]:.0%})" for b in BINS[g][1]))
        for m in names:
            print(f"  {m:14s} " + " ".join(f"{v:6.0f}" for v in out["rmse_by"][g][m].values()))
    print("\nper tile (pooled over its test seeds)")
    for m in names:
        rm = {k: (np.sqrt(np.mean(np.concatenate(v))), np.concatenate(v).sum()) for k, v in tile_err[m].items()}
        r = np.array([x[0] for x in rm.values()])
        sse = np.array([x[1] for x in rm.values()])
        worst = np.argsort(-r)[: max(1, round(0.1 * r.size))]
        o = {"n_tiles": int(r.size), "median": float(np.median(r)), "p10": float(np.percentile(r, 10)),
             "p90": float(np.percentile(r, 90)), "min": float(r.min()), "max": float(r.max()),
             "worst10pct_share_sq_error": float(sse[worst].sum() / sse.sum()),
             "worst_tiles": [int(list(rm)[i]) for i in worst]}
        out["tiles"][m] = o
        print(f"  {m:14s} tiles {o['n_tiles']}, median {o['median']:.0f}, P10-P90 {o['p10']:.0f}-{o['p90']:.0f}, "
              f"range {o['min']:.0f}-{o['max']:.0f}, worst 10% of tiles hold {o['worst10pct_share_sq_error']:.0%} "
              f"of the squared error")
    (RESULTS / "error_breakdown_extended.json").write_text(json.dumps(out, indent=1))
    print("saved results/error_breakdown_extended.json")


if __name__ == "__main__":
    main()
