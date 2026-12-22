"""
Review 18 (post hoc, 22 Dec 2026). Missing rows of the input table on the three latitude bands.

results/coords_baseline.json (E49) already holds gravity + gradient, + location, geology only and all inputs on the
bands of experiments/leave_region_out.py. This script adds the mean training depth and all inputs without one
geological input, with the same folds, samples and models. Descriptive (three folds, no decision rule).
"All inputs" is rerun as a check against E49 (ridge 419 / 338 / 522 m, LightGBM 500 / 485 / 518 m).

    python -m experiments.review18_bands_inputs     # -> results/review18_bands_inputs.json
"""
import json
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from experiments.leave_region_out import FOLDS, band_roles
from experiments.location_features import fit_eval
from src.dataset import FEATURES, load_cells
from src.evaluate import RESULTS
from src.split import ROLE_TEST, ROLE_TRAIN, load_labels

GEO = {"sediment": "sed", "age": "age", "distance to coast": "dist_coast"}


def one_fold(k):
    warnings.filterwarnings("ignore")
    cells = load_cells()
    y = cells["depth"].astype("float64")
    depth, labelled, t = load_labels()
    role = band_roles(depth, labelled, t, list(FOLDS.values())[k], seed=k)[cells["row"], cells["col"]]
    m = y[role == ROLE_TRAIN].mean()
    out = {"mean training depth": {"rmse": float(np.sqrt(np.mean((y[role == ROLE_TEST] - m) ** 2)))}}
    sets = {"all": FEATURES} | {f"without {n}": [f for f in FEATURES if f != c] for n, c in GEO.items()}
    for name, feats in sets.items():
        X = np.column_stack([cells[f] for f in feats]).astype("float32")
        out[name] = {model: r["rmse"] for model, r in fit_eval(X, y, role, k).items()}
    return out


def main():
    t0 = time.time()
    with ProcessPoolExecutor(3) as ex:
        res = list(ex.map(one_fold, range(3)))
    for name in res[0]:
        for model in res[0][name]:
            v = [r[name][model] for r in res]
            print(f"{name:28s} {model:6s} {np.round(v).tolist()}  mean {np.mean(v):.0f}")
    (RESULTS / "review18_bands_inputs.json").write_text(json.dumps({"folds": list(FOLDS), "per_fold": res}, indent=1))
    print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
