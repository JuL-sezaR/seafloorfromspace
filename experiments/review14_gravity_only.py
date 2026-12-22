"""
Review 14. Gravity anomaly only versus gravity + vertical gradient on the ten development seeds (post hoc, for the
report; proposal ablation 1, so far only on seeds 0-4 in results/ablation.json).

Ridge and LightGBM with the protocol of experiments/coords_baseline.py (fit_eval of experiments/location_features),
block seeds 0-9, test cells. "gravity only" = the seven gravity inputs of src/ablation.py; "gravity + VGG" adds the
vertical gradient and its 20 km smoothed version and is re-run as a check against results/coords_baseline.json.

    python -m experiments.review14_gravity_only      # -> results/review14_gravity_only.json
"""
import json
import time

import numpy as np

from experiments.coords_baseline import GRAV_VGG
from experiments.location_features import fit_eval
from src.ablation import GRAVITY
from src.dataset import load_cells
from src.evaluate import RESULTS
from src.split import CONFIRM_SEEDS, SEEDS, load_roles


def main():
    cells = load_cells()
    row, col = cells["row"], cells["col"]
    y = cells["depth"].astype("float64")
    sets = {"gravity only": GRAVITY, "gravity + VGG": GRAV_VGG}
    X = {k: np.column_stack([cells[f] for f in v]).astype("float32") for k, v in sets.items()}
    seeds = list(SEEDS) + list(CONFIRM_SEEDS)
    runs = {k: {"ridge": [], "lgbm": []} for k in sets}
    for seed in seeds:
        t0 = time.time()
        role = load_roles(seed)[row, col]
        for k in sets:
            for model, m in fit_eval(X[k], y, role, seed).items():
                runs[k][model].append(m)
        print(f"seed {seed}: " + " | ".join(f"{k} {runs[k]['ridge'][-1]['rmse']:.0f}/{runs[k]['lgbm'][-1]['rmse']:.0f}"
                                            for k in sets) + f" ({time.time() - t0:.0f} s)", flush=True)

    saved = json.load(open(RESULTS / "coords_baseline.json"))["rmse"]["block"]["gravity + VGG"]
    check = {m: float(np.max(np.abs(np.array([r["rmse"] for r in runs["gravity + VGG"][m]]) - np.array(saved[m]))))
             for m in ("ridge", "lgbm")}
    summary = {}
    for m in ("ridge", "lgbm"):
        g = np.array([r["rmse"] for r in runs["gravity only"][m]])
        v = np.array([r["rmse"] for r in runs["gravity + VGG"][m]])
        d = g - v
        summary[m] = {"gravity only": [float(g.mean()), float(g.std(ddof=1))],
                      "gravity + VGG": [float(v.mean()), float(v.std(ddof=1))],
                      "gain of VGG": [float(d.mean()), float(d.std(ddof=1))], "VGG better in": int((d > 0).sum())}
        s = summary[m]
        print(f"{m}: gravity only {g.mean():.1f} +/- {g.std(ddof=1):.1f}, + VGG {v.mean():.1f} +/- {v.std(ddof=1):.1f}, "
              f"gain {d.mean():+.1f} +/- {d.std(ddof=1):.1f} m, VGG better in {s['VGG better in']}/10")
    print("max |RMSE - saved coords_baseline RMSE| for gravity + VGG:", check)
    (RESULTS / "review14_gravity_only.json").write_text(json.dumps(
        {"runs": runs, "summary": summary, "seeds": seeds, "features": sets,
         "max_abs_rmse_diff_vs_coords_baseline_m": check}, indent=1))
    print("saved results/review14_gravity_only.json")


if __name__ == "__main__":
    main()
