"""
Review 23 (post hoc, 22 Dec 2026). Do the correction networks also help where we have no labels?

E42 (experiments/independent_soundings.py, 22 Nov, one training run) found ridge + MLP closer to GEBCO than ridge on
cells measured by other surveys, in every depth and distance group. A referee noted that the report does not say this,
although it bears on the sentence "the gain of the correction models does not survive larger gaps". One run is little
evidence where the inputs leave the range of the training data, so the test is repeated here with three training seeds,
for the MLP and the U-Net, on the cells and groups of experiments/review22_map_vs_gebco.py.

Set-up as in E42: ridge regression on a sample of all labelled cells (the map of Figure 4e), networks trained on all
labelled cells except the validation tiles of seed 0, which serve for early stopping.

Reading fixed before running: a network is closer to GEBCO than ridge regression outside our labels if its RMS
difference on measured cells at least 16 km from our labels is lower in all three runs. The groups by crustal age and by
distance are reported whatever the result.

    GRIDS=<folder> python -m experiments.review23_networks_outside_labels    # -> results/review23_networks_outside.json
"""
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

import src.cnn as cnn
from experiments.review19_direct_networks import tif, train
from src.dataset import FEATURES, load_cells
from src.evaluate import RESULTS
from src.linear_baseline import read
from src.split import ROLE_TRAIN, ROLE_VAL, TILE_DEG, load_labels, load_roles
from src.tabular_models import TRAIN_SAMPLE, make_ridge, sample

STEP = 4
GRIDS = Path(os.environ["GRIDS"])
OUT = RESULTS / "review23_networks_outside.json"


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # inputs of the correction networks, one file per channel (order of src.cnn.load_inputs)
    paths = [GRIDS / f"net_{i:02d}.npy" for i in range(7)]
    if not all(p.exists() for p in paths):
        k = 0
        masks = []
        for name in cnn.INPUTS + cnn.GEOLOGY:
            a = tif(name)
            np.save(paths[k], a)
            k += 1
            if np.isnan(a).any():
                masks.append(np.isnan(a).astype("float32"))
            del a
        for m in masks:
            np.save(paths[k], m)
            k += 1
        assert k == 7
        del masks
    depth, labelled, t = load_labels()
    shape = depth.shape
    cells = load_cells()
    y = cells["depth"].astype("float64")
    tr = sample(np.arange(y.size), TRAIN_SAMPLE, np.random.default_rng(0))
    model = make_ridge(0.01).fit(np.column_stack([cells[f][tr] for f in FEATURES]).astype("float32"), y[tr])
    age_lab = cells["age"][np.isfinite(cells["age"])]
    age_min = float(age_lab.min())
    target = np.full(shape, np.nan, "float32")
    n = y.size
    res = np.empty(n, "float32")
    for k in range(0, n, 500_000):
        s = slice(k, k + 500_000)
        res[s] = (y[s] - model.predict(np.column_stack([cells[f][s] for f in FEATURES]).astype("float32"))).astype("float32")
    target[cells["row"], cells["col"]] = res
    del cells, res, depth

    # reference cells and groups, as in review22
    ocean = ~(read("land_mask_480m.tif")[::STEP, ::STEP] > 0.5)
    lab = labelled[::STEP, ::STEP][ocean]
    gebco = read("gebco_480m.tif")[::STEP, ::STEP][ocean]
    tid = read("tid_measured_frac_480m.tif")[::STEP, ::STEP][ocean]
    X = np.column_stack([np.load(GRIDS / f"in_{i:02d}.npy", mmap_mode="r")[::STEP, ::STEP][ocean] for i in range(len(FEATURES))])
    ok = np.isfinite(X[:, [i for i, f in enumerate(FEATURES) if f not in ("sed", "age")]]).all(1)
    base = np.full(ok.size, np.nan)
    base[ok] = model.predict(X[ok].astype("float32"))
    young = X[:, FEATURES.index("age")] < age_min
    R, C = np.nonzero(ocean)
    xy = np.column_stack([(t.c + t.a * (C * STEP + 0.5)) * 111.32 * np.cos(np.radians(21.5)), (t.f + t.e * (R * STEP + 0.5)) * 110.57])
    dist = cKDTree(xy[lab & ok]).query(xy)[0]
    meas = ok & ~lab & (tid >= 0.5)
    far = meas & (dist >= 16)
    groups = {"measured": meas, "measured, 16 km away": far, "young crust": far & young, "other": far & ~young,
              "other, 16-50 km": far & ~young & (dist < 50), "other, 50-100 km": far & ~young & (dist >= 50) & (dist < 100),
              "other, 100 km or more": far & ~young & (dist >= 100), "other, below 1 km": far & ~young & (gebco < -1000)}
    rms = lambda d: {g: float(np.sqrt(np.mean(d[m] ** 2))) for g, m in groups.items()}
    mean = lambda d: {g: float(np.mean(d[m])) for g, m in groups.items()}
    d0 = base - gebco
    out = {"n": {g: int(m.sum()) for g, m in groups.items()}, "ridge": {"rms": rms(d0), "mean": mean(d0)}, "mlp": [], "unet": []}
    print("ridge", {g: round(v) for g, v in out["ridge"]["rms"].items()}, flush=True)

    role = np.where(labelled, ROLE_TRAIN, -1).astype("int8")
    role[labelled & (load_roles(0) == ROLE_VAL)] = ROLE_VAL
    del labelled
    tiles = [(lo, la) for lo in range(-30, -8, TILE_DEG) for la in range(8, 34, TILE_DEG)]
    for name, arch in (("mlp", "pointwise"), ("unet", "unet")):
        for seed in (0, 100, 200):
            t0 = time.time()
            corr, best, epochs, _ = train(paths, target, role, 0, tiles, t, device, arch, train_seed=seed)
            d = base + corr[::STEP, ::STEP][ocean] - gebco
            assert np.isfinite(d[meas]).all()
            out[name].append({"train_seed": seed, "val_rmse": best, "epochs": epochs, "rms": rms(d), "mean": mean(d)})
            print(name, seed, {g: round(v) for g, v in out[name][-1]["rms"].items()}, f"{epochs} epochs, {time.time() - t0:.0f} s", flush=True)
            OUT.write_text(json.dumps(out, indent=1))
    print("saved", OUT)


if __name__ == "__main__":
    main()
