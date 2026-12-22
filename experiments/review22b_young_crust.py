"""
Review 22b (post hoc, 22 Dec 2026). Why is the full map wrong in the northwest corner?

Follow-up of experiments/review22_map_vs_gebco.py: where the crust younger than every labelled cell lies, and how much
each input adds to the ridge prediction there (coefficient times standardised input, summed over groups of inputs,
relative to the mean training cell). Descriptive.

    GRIDS=<folder written by review19_direct_networks grids> python -m experiments.review22b_young_crust
"""
import json

import numpy as np
from scipy.spatial import cKDTree

from experiments.review22_map_vs_gebco import GRAV, GRIDS, STEP
from src.dataset import FEATURES, load_cells
from src.evaluate import RESULTS
from src.linear_baseline import read
from src.split import load_labels
from src.tabular_models import TRAIN_SAMPLE, make_ridge, sample


def main():
    cells = load_cells()
    y = cells["depth"].astype("float64")
    tr = sample(np.arange(y.size), TRAIN_SAMPLE, np.random.default_rng(0))
    Xtr = np.column_stack([cells[f][tr] for f in FEATURES]).astype("float32")
    age_min = float(np.nanmin(cells["age"]))
    ranges = {f: (float(np.nanmin(cells[f])), float(np.nanmax(cells[f]))) for f in ("sed", "age", "dist_coast")}
    model = make_ridge(0.01).fit(Xtr, y[tr])
    lin, pre = model[-1], model[:-1]
    base = pre.transform(Xtr).mean(0)
    n_out = lin.coef_.size
    names = list(FEATURES) + [f"missing {f}" for f in FEATURES if np.isnan(Xtr[:, FEATURES.index(f)]).any()]
    names = names[:n_out] if len(names) >= n_out else names + [f"extra {i}" for i in range(n_out - len(names))]
    print("steps:", [type(s).__name__ for _, s in model.steps], "coefficients (m per SD):",
          {n: round(float(c)) for n, c in zip(names, lin.coef_)})
    del cells
    _, labelled, t = load_labels()
    ocean = ~(read("land_mask_480m.tif")[::STEP, ::STEP] > 0.5)
    lab = labelled[::STEP, ::STEP][ocean]
    gebco = read("gebco_480m.tif")[::STEP, ::STEP][ocean]
    tid = read("tid_measured_frac_480m.tif")[::STEP, ::STEP][ocean]
    X = np.column_stack([np.load(GRIDS / f"in_{i:02d}.npy", mmap_mode="r")[::STEP, ::STEP][ocean] for i in range(12)])
    ok = np.isfinite(X[:, :9]).all(1) & np.isfinite(X[:, 11])
    R, C = np.nonzero(ocean)
    lon, lat = t.c + t.a * (C * STEP + 0.5), t.f + t.e * (R * STEP + 0.5)
    xy = np.column_stack([lon * 111.32 * np.cos(np.radians(21.5)), lat * 110.57])
    dist = cKDTree(xy[lab & ok]).query(xy)[0]
    young = X[:, FEATURES.index("age")] < age_min
    out = {"ranges of the labelled cells": ranges, "groups": {}}
    for g, m in (("young crust", ok & ~lab & (tid >= 0.5) & (dist >= 16) & young),
                 ("other", ok & ~lab & (tid >= 0.5) & (dist >= 16) & ~young)):
        Z = pre.transform(X[m].astype("float32"))
        part = (Z - base) * lin.coef_
        by = {"gravity and gradient": part[:, [i for i, n in enumerate(names) if n in GRAV]].sum(1).mean()}
        for f in ("sed", "age", "dist_coast"):
            by[f] = part[:, [i for i, n in enumerate(names) if n in (f, f"missing {f}")]].sum(1).mean()
        d = model.predict(X[m].astype("float32")) - gebco[m]
        q = lambda v: [round(float(a), 1) for a in np.percentile(v, [0, 5, 50, 95, 100])]
        out["groups"][g] = {"n": int(m.sum()), "mean parts (m)": {k: round(float(v)) for k, v in by.items()},
                            "sum": round(float(sum(by.values()))), "mean training depth": round(float(y[tr].mean())),
                            "mean GEBCO": round(float(gebco[m].mean())), "mean difference": round(float(d.mean())),
                            "share too deep": round(float((d < 0).mean()), 3), "lon": q(lon[m]), "lat": q(lat[m]),
                            "age": q(X[m, 10]), "sed": q(X[m, 9]), "dist_coast": q(X[m, 11]),
                            "beyond the largest labelled distance": round(float((X[m, 11] > ranges["dist_coast"][1]).mean()), 3)}
        print(g, json.dumps(out["groups"][g], indent=0))
    print(ranges)
    ally = ok & young
    print("all cells with younger crust: share of the ocean %.3f, share of unlabelled %.3f; lon %s lat %s" % (
        ally.sum() / ok.sum(), (ally & ~lab).sum() / (ok & ~lab).sum(), np.percentile(lon[ally], [0, 50, 100]).round(1),
        np.percentile(lat[ally], [0, 50, 100]).round(1)))
    (RESULTS / "review22b_young_crust.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
