"""
Test error of all five main models broken down by water depth and by terrain class, seeds 0-9 (descriptive,
not a hypothesis test). Asked for in the progress-report feedback ("break down errors by depth and terrain").

Nothing is retrained: the predictions come from the files that produced the published numbers.
    results/main_preds.npz              classical linear, ridge, LightGBM      (experiments/main_preds.py)
    results/context_vs_pointwise_preds.npz   ridge + 1x1 MLP, ridge + U-Net    (experiments/context_vs_pointwise.py)
Depth bins use the TRUE multibeam depth; terrain classes are those of src/terrain.py (fixed in section 7.11).

    python -m experiments.depth_terrain_breakdown      # -> results/depth_terrain_breakdown.json
"""
import json

import numpy as np

from src.evaluate import RESULTS
from src.split import CONFIRM_SEEDS, SEEDS, load_labels
from src.terrain import CLASS_NAMES, load_classes

SEEDS_ALL = list(SEEDS) + list(CONFIRM_SEEDS)
MODELS = [("Classical", "main", "linear"), ("Ridge", "main", "ridge"), ("LightGBM", "main", "lgbm"),
          ("Ridge + MLP", "ctx", "pointwise"), ("Ridge + U-Net", "ctx", "unet")]
DEPTH_EDGES = [0, 1000, 2000, 3000, 4000, 5000, np.inf]
DEPTH_LABELS = ["<1 km", "1-2 km", "2-3 km", "3-4 km", "4-5 km", ">5 km"]
TERRAIN = [1, 2, 3, 0]  # seamount/ridge, slope/canyon, abyssal plain, other
MIN_CELLS = 500


def rmse(e):
    return float(np.sqrt(np.mean(e * e)))


def main():
    depth, _, _ = load_labels()
    depth_flat = depth.ravel().astype("float64")
    cls_flat = load_classes().ravel()
    main_p = np.load(RESULTS / "main_preds.npz")
    ctx_p = np.load(RESULTS / "context_vs_pointwise_preds.npz")

    groups = {"depth": DEPTH_LABELS, "terrain": [CLASS_NAMES[k] for k in TERRAIN]}
    per_seed = {g: {m: {b: [] for b in labels} for m, _, _ in MODELS} for g, labels in groups.items()}
    overall = {m: [] for m, _, _ in MODELS}
    pooled_err = {g: {m: {b: [] for b in labels} for m, _, _ in MODELS} for g, labels in groups.items()}
    counts = {g: {b: 0 for b in labels} for g, labels in groups.items()}

    for seed in SEEDS_ALL:
        flat = main_p[f"s{seed}_flat"]
        assert np.array_equal(flat, ctx_p[f"s{seed}_flat"]), f"seed {seed}: test cells differ between files"
        y = depth_flat[flat]
        water = -y
        dbin = np.digitize(water, DEPTH_EDGES[1:-1])
        tcls = cls_flat[flat]
        sel = {"depth": {lab: dbin == i for i, lab in enumerate(DEPTH_LABELS)},
               "terrain": {CLASS_NAMES[k]: tcls == k for k in TERRAIN}}
        for g in groups:
            for b, s in sel[g].items():
                counts[g][b] += int(s.sum())
        for m, src, key in MODELS:
            p = (main_p if src == "main" else ctx_p)[f"s{seed}_{key}"].astype("float64")
            e = p - y
            overall[m].append(rmse(e))
            for g in groups:
                for b, s in sel[g].items():
                    per_seed[g][m][b].append(rmse(e[s]) if s.sum() >= MIN_CELLS else None)
                    pooled_err[g][m][b].append(e[s])

    print("overall test RMSE, mean of seeds 0-9 (check against the report: 674 / 328 / 370 / 286 / 298):")
    for m in overall:
        print(f"  {m:14s} {np.mean(overall[m]):6.1f}")

    out = {"overall_mean": {m: float(np.mean(v)) for m, v in overall.items()}, "groups": {}}
    for g, labels in groups.items():
        total = sum(counts[g].values())
        print(f"\nby {g}: RMSE pooled over the test cells of seeds 0-9  [mean ± std over seeds]")
        print(f"  {'bin':16s} {'share':>6s} " + " ".join(f"{m:>22s}" for m, _, _ in MODELS) + "   best (seeds)")
        out["groups"][g] = {}
        for b in labels:
            row = {"share": counts[g][b] / total, "models": {}}
            cols = []
            for m, _, _ in MODELS:
                pooled = rmse(np.concatenate(pooled_err[g][m][b]))
                vals = [v for v in per_seed[g][m][b] if v is not None]
                row["models"][m] = {"pooled": pooled, "per_seed": per_seed[g][m][b],
                                    "mean": float(np.mean(vals)) if vals else None,
                                    "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else None}
                cols.append(f"{pooled:6.0f} [{np.mean(vals):5.0f}±{np.std(vals, ddof=1):4.0f}]" if len(vals) > 1
                            else f"{pooled:6.0f} [   n/a    ]")
            # in how many seeds (with enough cells) each model has the lowest RMSE in this bin
            wins = {m: 0 for m, _, _ in MODELS}
            n_ok = 0
            for i in range(len(SEEDS_ALL)):
                vals = {m: per_seed[g][m][b][i] for m, _, _ in MODELS}
                if all(v is not None for v in vals.values()):
                    n_ok += 1
                    wins[min(vals, key=vals.get)] += 1
            row["lowest_rmse_seeds"] = wins
            row["seeds_with_enough_cells"] = n_ok
            best = max(wins, key=wins.get)
            print(f"  {b:16s} {row['share']:6.1%} " + " ".join(f"{c:>22s}" for c in cols)
                  + f"   {best} {wins[best]}/{n_ok}")
            out["groups"][g][b] = row

    path = RESULTS / "depth_terrain_breakdown.json"
    path.write_text(json.dumps(out, indent=1))
    print("\nsaved", path)


if __name__ == "__main__":
    main()
