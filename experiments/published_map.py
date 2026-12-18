"""
E61. Published map (GEBCO_2026) on our test cells (plan: docs/report_notes.md 7.61, written before running).

GEBCO_2026 on our 480 m grid (data/gebco_480m.tif, never a model input) is scored on the test cells of seeds 0-9:
all test cells, and the test cells that GEBCO's type grid marks as not directly measured (measured fraction 0).
Ridge regression (600k sample, lambda 0.01) is scored on the same cells for reference.

    python -m experiments.published_map      # -> results/published_map.json
"""
import json

import numpy as np

from src.dataset import FEATURES, load_cells
from src.evaluate import RESULTS
from src.linear_baseline import read
from src.split import CONFIRM_SEEDS, ROLE_TEST, ROLE_TRAIN, SEEDS, load_roles
from src.tabular_models import TRAIN_SAMPLE, make_ridge, sample


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def main():
    cells = load_cells()
    row, col = cells["row"], cells["col"]
    X = np.column_stack([cells[f] for f in FEATURES]).astype("float32")
    y = cells["depth"].astype("float64")
    gebco = read("gebco_480m.tif")[row, col]
    measured = read("tid_measured_frac_480m.tif")[row, col]
    res = {k: [] for k in ("gebco all", "gebco unmeasured", "ridge all", "ridge unmeasured", "share unmeasured")}
    for seed in list(SEEDS) + list(CONFIRM_SEEDS):
        role = load_roles(seed)[row, col]
        rng = np.random.default_rng(seed)  # same draw as src.tabular_models
        tr = sample(np.flatnonzero(role == ROLE_TRAIN), TRAIN_SAMPLE, rng)
        te = np.flatnonzero((role == ROLE_TEST) & np.isfinite(gebco))
        un = te[measured[te] == 0]
        p = make_ridge(0.01).fit(X[tr], y[tr]).predict(X[te])
        res["gebco all"].append(rmse(gebco[te], y[te]))
        res["gebco unmeasured"].append(rmse(gebco[un], y[un]))
        res["ridge all"].append(rmse(p, y[te]))
        res["ridge unmeasured"].append(rmse(p[measured[te] == 0], y[un]))
        res["share unmeasured"].append(float(un.size / te.size))
        print(f"seed {seed}: " + ", ".join(f"{k} {v[-1]:.3g}" for k, v in res.items()), flush=True)
    print("\nseeds 0-9, mean +/- std")
    for k, v in res.items():
        print(f"  {k:18s} {np.mean(v):8.3f} +/- {np.std(v):.3f}")
    (RESULTS / "published_map.json").write_text(json.dumps(res, indent=1))
    print("saved results/published_map.json")


if __name__ == "__main__":
    main()
