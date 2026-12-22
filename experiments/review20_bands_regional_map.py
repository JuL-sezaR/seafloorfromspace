"""
Review 20 (post hoc, 22 Dec 2026). The regional depth map T on the three latitude bands.

A reviewer noted that the fairest measure of what geology adds starts from a model that already knows the regional
depth. results/regional_trend_input.json (E59) has this comparison on held-out tiles (ridge 650 -> 320 m). This script
adds the same rows for the latitude bands: gravity + gradient + T, and all inputs + T. T is the regional map of the
classical method; training cells get the map built without their own tile (cross-fitted, as in E59).
"All inputs" is rerun as a check (ridge 419 / 338 / 522 m, LightGBM 500 / 485 / 518 m).
Descriptive: three folds, no decision rule.

    python -m experiments.review20_bands_regional_map     # -> results/review20_bands_regional_map.json
"""
import json
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from experiments.leave_region_out import FOLDS, band_roles
from experiments.location_features import fit_eval
from experiments.regional_trend_input import GRAV, rmse, trend_feature
from src.dataset import FEATURES, load_cells
from src.evaluate import RESULTS
from src.split import ROLE_TEST, cell_lonlat, load_labels, tile_corner


def one_fold(k):
    warnings.filterwarnings("ignore")
    t0 = time.time()
    cells = load_cells()
    row, col = cells["row"], cells["col"]
    y = cells["depth"].astype("float64")
    depth, labelled, t = load_labels()
    depth = depth.astype("float64")
    lon, lat = cell_lonlat(t, depth.shape)
    lo0, la0 = tile_corner(lon, lat)
    role_grid = band_roles(depth, labelled, t, list(FOLDS.values())[k], seed=k)
    cols = dict(cells)
    cols["T"] = trend_feature(depth, role_grid, t, lon, lat, lo0, la0, row, col)
    role = role_grid[row, col]
    te = role == ROLE_TEST
    out = {"T only": {"rmse": rmse(cols["T"][te], y[te])}}
    for name, feats in (("all", FEATURES), ("grav + T", GRAV + ["T"]), ("all + T", FEATURES + ["T"])):
        X = np.column_stack([cols[f] for f in feats]).astype("float32")
        out[name] = {m: r["rmse"] for m, r in fit_eval(X, y, role, k).items()}
    print(list(FOLDS)[k], {n: {m: round(x) for m, x in v.items()} for n, v in out.items()},
          f"{time.time() - t0:.0f} s", flush=True)
    return out


def main():
    with ProcessPoolExecutor(2) as ex:   # two at a time, to keep memory use low
        res = list(ex.map(one_fold, range(3)))
    for name in res[0]:
        for m in res[0][name]:
            v = [r[name][m] for r in res]
            print(f"{name:10s} {m:6s} {np.round(v).tolist()}  mean {np.mean(v):.0f}")
    (RESULTS / "review20_bands_regional_map.json").write_text(
        json.dumps({"folds": list(FOLDS), "per_fold": res}, indent=1))


if __name__ == "__main__":
    main()
