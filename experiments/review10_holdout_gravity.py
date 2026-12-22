"""
Review 10 (post hoc, after the holdout run). Ridge regression on gravity and its vertical gradient only
(the "Gravity and gradient" row of Table 2), evaluated on the holdout seeds 10-14 with the same training
sample as experiments/holdout.py. Seeds 0-9 are rerun first as a check against Table 2 (about 1,030 m).
Compared with ridge on all 12 inputs and with the simplified Smith and Sandwell method from results/holdout.json.

    python -m experiments.review10_holdout_gravity   # -> results/review10_holdout_gravity.json
"""
import json

import numpy as np

from src.dataset import FEATURES, load_cells
from src.evaluate import RESULTS
from src.split import CONFIRM_SEEDS, HOLDOUT_SEEDS, ROLE_TEST, ROLE_TRAIN, SEEDS, load_roles
from src.tabular_models import TRAIN_SAMPLE, make_ridge, sample

GRAV_VGG = ["grav", "grav_bp", "grav_s5", "grav_s20", "grav_s50", "grav_dx", "grav_dy", "vgg", "vgg_s20"]


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def main():
    cells = load_cells()
    y = cells["depth"].astype("float64")
    X = np.column_stack([cells[f] for f in FEATURES]).astype("float32")
    Xg = np.column_stack([cells[f] for f in GRAV_VGG]).astype("float32")
    row, col = cells["row"], cells["col"]
    out = {"features": GRAV_VGG, "seeds": {}}
    for seed in list(SEEDS) + list(CONFIRM_SEEDS) + list(HOLDOUT_SEEDS):
        role = load_roles(seed)[row, col]
        rng = np.random.default_rng(seed)
        tr = sample(np.flatnonzero(role == ROLE_TRAIN), TRAIN_SAMPLE, rng)
        te = np.flatnonzero(role == ROLE_TEST)
        g = rmse(make_ridge(0.01).fit(Xg[tr], y[tr]).predict(Xg[te]), y[te])
        a = rmse(make_ridge(0.01).fit(X[tr], y[tr]).predict(X[te]), y[te])
        out["seeds"][seed] = {"ridge_grav_vgg": g, "ridge_all": a}
        print(f"seed {seed}: ridge gravity+VGG {g:7.1f}  ridge all inputs {a:7.1f}")
    h = json.loads((RESULTS / "holdout.json").read_text())
    lin = [r["rmse"] for r in h["runs"]["linear"]]
    ho = [out["seeds"][s] for s in HOLDOUT_SEEDS]
    gv = np.array([d["ridge_grav_vgg"] for d in ho]); al = np.array([d["ridge_all"] for d in ho])
    dev = np.array([out["seeds"][s]["ridge_grav_vgg"] for s in list(SEEDS) + list(CONFIRM_SEEDS)])
    out["summary"] = {
        "dev_grav_vgg_mean_sd": [float(dev.mean()), float(dev.std())],
        "holdout_grav_vgg_mean_sd": [float(gv.mean()), float(gv.std())],
        "holdout_all_mean_sd": [float(al.mean()), float(al.std())],
        "holdout_linear_mean": float(np.mean(lin)),
        "holdout_gain_all_vs_grav_vgg": (gv - al).tolist(),
        "holdout_all_better_in": int((al < gv).sum()),
    }
    print(json.dumps(out["summary"], indent=1))
    (RESULTS / "review10_holdout_gravity.json").write_text(json.dumps(out, indent=1))
    print("saved results/review10_holdout_gravity.json")


if __name__ == "__main__":
    main()
