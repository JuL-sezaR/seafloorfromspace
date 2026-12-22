"""
E71. Training error of ridge regression (seventh external review): is its stability across splits a sign of
underfitting? Same model and training sample as experiments/main_preds.py, development seeds 0-9; RMSE on the
training sample, on all training cells and on the test cells.

    python -m experiments.review7_ridge_train_error     # -> results/review7_ridge_train_error.json
"""
import json

import numpy as np

from src.dataset import FEATURES, load_cells
from src.evaluate import RESULTS
from src.split import CONFIRM_SEEDS, ROLE_TEST, ROLE_TRAIN, SEEDS, load_roles
from src.tabular_models import TRAIN_SAMPLE, make_ridge, sample


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def main():
    cells = load_cells()
    row, col = cells["row"], cells["col"]
    y = cells["depth"].astype("float64")
    X = np.column_stack([cells[f] for f in FEATURES]).astype("float32")
    seeds = list(SEEDS) + list(CONFIRM_SEEDS)
    rows = []
    for seed in seeds:
        role = load_roles(seed)[row, col]
        rng = np.random.default_rng(seed)
        tr_all = np.flatnonzero(role == ROLE_TRAIN)
        tr = sample(tr_all, TRAIN_SAMPLE, rng)
        te = np.flatnonzero(role == ROLE_TEST)
        m = make_ridge(0.01).fit(X[tr], y[tr])
        r = {"seed": seed, "train_sample": rmse(y[tr], m.predict(X[tr])), "all_train": rmse(y[tr_all], m.predict(X[tr_all])),
             "test": rmse(y[te], m.predict(X[te]))}
        rows.append(r)
        print(r, flush=True)
    out = {"seeds": seeds, "runs": rows,
           "mean": {k: float(np.mean([r[k] for r in rows])) for k in ("train_sample", "all_train", "test")}}
    print(out["mean"])
    (RESULTS / "review7_ridge_train_error.json").write_text(json.dumps(out, indent=1))
    print("saved results/review7_ridge_train_error.json")


if __name__ == "__main__":
    main()
