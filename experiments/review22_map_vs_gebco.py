"""
Review 22 (post hoc, 22 Dec 2026). How good is the full map where we have no labels?

experiments/prediction_map.py gives an RMS difference to GEBCO of 338 m on labelled and 581 m on unlabelled ocean
cells. A first look showed that GEBCO marks 40% of the unlabelled cells as directly measured (type identifier 10-17,
other surveys than ours) and that the difference is larger there (752 m) than where GEBCO is predicted (422 m), with
most of it in the northwest corner. These measured cells are an outside test of the map.

This script repeats the map (ridge regression, same sample of all labelled cells, every 4th row and column) for several
input sets and splits the unlabelled cells by
  * measured (at least half of the cell) or predicted (no measured part) in GEBCO,
  * distance to the nearest labelled cell (at least 16 km for the outside test, as in the tile split),
  * crust younger than every labelled cell ("young"), where the model has to extrapolate seafloor age.

Reading fixed before running the input sets: geology also helps outside our labels if ridge regression with all inputs
has a lower RMS difference than with gravity and gradient on measured cells at least 16 km from our labels. Both parts
(young crust, other) are reported whatever the result.

    GRIDS=<folder written by review19_direct_networks grids> python -m experiments.review22_map_vs_gebco
"""
import json
import os
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from src.dataset import FEATURES, load_cells
from src.evaluate import RESULTS
from src.linear_baseline import read
from src.split import load_labels
from src.tabular_models import TRAIN_SAMPLE, make_ridge, sample

STEP = 4
GRIDS = Path(os.environ["GRIDS"])
GEO = ["sed", "age", "dist_coast"]
GRAV = [f for f in FEATURES if f not in GEO]
SETS = {"all inputs": FEATURES, "gravity and gradient": GRAV, "geology only": GEO,
        "all without age": [f for f in FEATURES if f != "age"], "all without sediment": [f for f in FEATURES if f != "sed"],
        "all without distance": [f for f in FEATURES if f != "dist_coast"]}


def main():
    cells = load_cells()
    y = cells["depth"].astype("float64")
    tr = sample(np.arange(y.size), TRAIN_SAMPLE, np.random.default_rng(0))
    Xtr = {f: cells[f][tr] for f in FEATURES}
    age_lab = cells["age"][np.isfinite(cells["age"])]
    age_min, age_p1 = float(age_lab.min()), float(np.percentile(age_lab, 1))
    y = y[tr]
    del cells
    _, labelled, t = load_labels()
    ocean = ~(read("land_mask_480m.tif")[::STEP, ::STEP] > 0.5)
    lab = labelled[::STEP, ::STEP][ocean]
    gebco = read("gebco_480m.tif")[::STEP, ::STEP][ocean]
    tid = read("tid_measured_frac_480m.tif")[::STEP, ::STEP][ocean]
    X = {f: np.load(GRIDS / f"in_{i:02d}.npy", mmap_mode="r")[::STEP, ::STEP][ocean] for i, f in enumerate(FEATURES)}
    ok = np.isfinite(X["dist_coast"]) & np.all([np.isfinite(X[f]) for f in GRAV], axis=0)
    R, C = np.nonzero(ocean)
    xy = np.column_stack([(t.c + t.a * (C * STEP + 0.5)) * 111.32 * np.cos(np.radians(21.5)),
                          (t.f + t.e * (R * STEP + 0.5)) * 110.57])
    dist = cKDTree(xy[lab & ok]).query(xy)[0]
    young = X["age"] < age_min
    un = ok & ~lab
    meas, pred = un & (tid >= 0.5), un & (tid == 0)
    groups = {"labelled (in sample)": ok & lab, "unlabelled": un, "predicted in GEBCO": pred, "measured in GEBCO": meas,
              "measured, 16 km away": meas & (dist >= 16), "measured, 16 km away, young crust": meas & (dist >= 16) & young,
              "measured, 16 km away, other": meas & (dist >= 16) & ~young,
              "measured, 16 km away, other, below 1 km": meas & (dist >= 16) & ~young & (gebco < -1000),
              "predicted, young crust": pred & young, "predicted, other": pred & ~young}
    out = {"youngest labelled cell (Ma)": age_min, "1st percentile (Ma)": age_p1,
           "groups": {g: {"n": int(m.sum()), "share of unlabelled": float(m.sum() / un.sum()),
                          "mean GEBCO depth": float(gebco[m].mean()), "SD of GEBCO depth": float(gebco[m].std())}
                      for g, m in groups.items()}, "rms": {}, "mean difference": {}}
    print(f"youngest labelled cell {age_min:.1f} Ma, 1st percentile {age_p1:.1f} Ma, youngest crust in the area "
          f"{np.nanmin(X['age']):.1f} Ma")
    for g, v in out["groups"].items():
        print(f"{g:45s} n {v['n']:8,d}  {v['share of unlabelled']:.3f}  mean depth {v['mean GEBCO depth']:7.0f}  SD {v['SD of GEBCO depth']:6.0f}")
    dmain = None
    for name, feats in SETS.items():
        model = make_ridge(0.01).fit(np.column_stack([Xtr[f] for f in feats]).astype("float32"), y)
        d = np.full(ok.size, np.nan)
        d[ok] = model.predict(np.column_stack([X[f][ok] for f in feats]).astype("float32")) - gebco[ok]
        out["rms"][name] = {g: float(np.sqrt(np.mean(d[m] ** 2))) for g, m in groups.items()}
        out["mean difference"][name] = {g: float(d[m].mean()) for g, m in groups.items()}
        if dmain is None:
            dmain = d
        print(f"\n{name}: " + ", ".join(f"{g} {v:.0f}" for g, v in out["rms"][name].items()))
    sq = dmain ** 2
    out["share of squared difference on measured cells"] = {
        "young crust": float(sq[meas & young].sum() / sq[meas].sum()),
        "shallower than 1 km": float(sq[meas & (gebco >= -1000)].sum() / sq[meas].sum())}
    out["share of measured cells"] = {"young crust": float((meas & young).sum() / meas.sum()),
                                      "shallower than 1 km": float((meas & (gebco >= -1000)).sum() / meas.sum())}
    print("\n", out["share of squared difference on measured cells"], out["share of measured cells"])
    print("mean difference, all inputs:", {g: round(v) for g, v in out["mean difference"]["all inputs"].items()})
    (RESULTS / "review22_map_vs_gebco.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
