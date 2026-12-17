"""
E49. Coordinates baseline: is geology just location? (plan in docs/report_notes.md 7.41, written before running)

Coordinates = raw lat, lon + sin/cos of local km coordinates at 2000, 1000, 400, 200 km (E19 coarse + medium).
Input sets: coordinates only; gravity + VGG; gravity + VGG + coordinates; gravity + VGG + geology (= all 12);
all 12 + coordinates; geology only. Ridge and LightGBM, protocol of src/tabular_models.py.
Splits: block seeds 0-9, random seeds 0-4, the three latitude bands of experiments/leave_region_out.py.

    python -m experiments.coords_baseline     # -> results/coords_baseline.json
"""
import json
import time

import numpy as np

from experiments.leave_region_out import FOLDS, band_roles
from experiments.location_features import fit_eval, location_features
from src.dataset import FEATURES, load_cells
from src.evaluate import RESULTS
from src.split import CONFIRM_SEEDS, SEEDS, load_labels, load_roles, random_roles

GRAV_VGG = [f for f in FEATURES if f.startswith("grav") or f.startswith("vgg")]
GEOLOGY = ["dist_coast", "sed", "age"]


def coords(lon, lat):
    return np.hstack([location_features(lon, lat, "coarse"), location_features(lon, lat, "medium")])


def verdict(d):  # d > 0: the claim holds in that seed
    wins = int((d > 0).sum())
    if wins == d.size:
        return "confirmed"
    if wins >= d.size - (2 if d.size >= 10 else 1) and d.mean() > d.std(ddof=1):
        return "supported"
    return "not confirmed"


def main():
    cells = load_cells()
    row, col = cells["row"], cells["col"]
    y = cells["depth"].astype("float64")
    col_of = lambda names: np.column_stack([cells[f] for f in names]).astype("float32")
    C = coords(cells["lon"], cells["lat"])
    gv, geo, all12 = col_of(GRAV_VGG), col_of(GEOLOGY), col_of(FEATURES)
    sets = {"coordinates only": C, "gravity + VGG": gv, "gravity + VGG + coordinates": np.hstack([gv, C]),
            "gravity + VGG + geology (all 12)": all12, "all 12 + coordinates": np.hstack([all12, C]),
            "geology only": geo}
    depth, labelled, t = load_labels()
    splits = {"block": [(s, lambda s=s: load_roles(s)) for s in list(SEEDS) + list(CONFIRM_SEEDS)],
              "random": [(s, lambda s=s: random_roles(s)) for s in SEEDS],
              "band": [(k, lambda k=k, b=b: band_roles(depth, labelled, t, b, seed=k))
                       for k, b in enumerate(FOLDS.values())]}
    rmse = {sp: {name: {"ridge": [], "lgbm": []} for name in sets} for sp in splits}
    for sp, items in splits.items():
        for seed, roles_fn in items:
            t0 = time.time()
            role = roles_fn()[row, col]
            for name, X in sets.items():
                for model, m in fit_eval(X, y, role, seed).items():
                    rmse[sp][name][model].append(m["rmse"])
            print(f"{sp} {seed}: " + " | ".join(f"{n[:22]} {rmse[sp][n]['ridge'][-1]:.0f}/{rmse[sp][n]['lgbm'][-1]:.0f}"
                                                for n in sets) + f" ({time.time() - t0:.0f} s)", flush=True)

    print("\nmean test RMSE (m), ridge / LightGBM")
    print(f"  {'inputs':34s} " + " ".join(f"{sp:>14s}" for sp in splits))
    for name in sets:
        print(f"  {name:34s} " + " ".join(
            f"{np.mean(rmse[sp][name]['ridge']):6.0f}/{np.mean(rmse[sp][name]['lgbm']):<6.0f}" for sp in splits))

    claims = {}
    for model in ("ridge", "lgbm"):
        d = (np.array(rmse["block"]["gravity + VGG + coordinates"][model])
             - np.array(rmse["block"]["gravity + VGG + geology (all 12)"][model]))
        claims[f"C1 {model}: geology beats coordinates (block)"] = {
            "coords_minus_geology_m": d.round(1).tolist(), "mean": float(d.mean()), "std": float(d.std(ddof=1)),
            "seeds": int((d > 0).sum()), "verdict": verdict(d)}
        print(f"C1 {model}: RMSE(grav+VGG+coords) - RMSE(grav+VGG+geology) = {d.mean():+.1f} ± {d.std(ddof=1):.1f}, "
              f"geology better in {(d > 0).sum()}/10 -> {verdict(d).upper()}")
    r_rand = np.mean(rmse["random"]["coordinates only"]["lgbm"])
    r_blk = np.mean(rmse["block"]["coordinates only"]["lgbm"])
    claims["C2 coordinates-only LightGBM: block / random"] = {"random": r_rand, "block": r_blk,
                                                             "ratio": r_blk / r_rand, "holds": bool(r_blk > 2 * r_rand)}
    print(f"C2 coordinates-only LightGBM: random {r_rand:.0f} m, block {r_blk:.0f} m, ratio {r_blk / r_rand:.1f}")
    (RESULTS / "coords_baseline.json").write_text(json.dumps({"rmse": rmse, "claims": claims,
                                                              "band_folds": list(FOLDS)}, indent=1))
    print("saved results/coords_baseline.json")


if __name__ == "__main__":
    main()
