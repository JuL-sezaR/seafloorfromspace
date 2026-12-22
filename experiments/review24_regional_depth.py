"""
Review 24 (descriptive, post hoc). Facts behind the statement "gravity does not show the regional depth, geology does",
over all labelled cells. No model of the paper is trained or changed.

(a) correlation of depth with gravity and with the three geological inputs: over all cells, between the means of the
    2 x 2 degree tiles (the regional part) and for the deviations from the tile means (the local part);
(b) cells without a seafloor age: share and how many are shallower than 2 km;
(c) cells with thin sediment (< 0.5 km): share in water deeper than 5 km;
(d) isolated test cells of the distance test (E48): share shallower than 1 km, and the error of the classical method at
    d = 0 with and without these cells.

    python -m experiments.review24_regional_depth   # -> results/review24_regional_depth.json
"""
import json
import warnings

import numpy as np
from scipy.spatial import cKDTree  # noqa: F401  (same environment as E48)

from experiments.controlled_leakage import DRAWS, VAL_SHARE, draw_test, km_xy
from src.dataset import load_cells
from src.evaluate import RESULTS
from src.linear_baseline import fit_predict as linear_fit_predict
from src.linear_baseline import read
from src.split import ROLE_BUFFER, ROLE_TEST, ROLE_TRAIN, ROLE_VAL, load_labels


def corr(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def main():
    warnings.filterwarnings("ignore")
    c = load_cells()
    y = c["depth"].astype("float64")
    lon, lat = c["lon"].astype("float64"), c["lat"].astype("float64")
    out = {"cells": int(y.size), "correlation_with_depth": {}}

    # (a) all cells, between tiles, within tiles
    tile = (np.floor((lat - 8) / 2) * 1000 + np.floor((lon + 40) / 2)).astype(int)
    ids, inv, n = np.unique(tile, return_inverse=True, return_counts=True)
    big = n >= 2000
    out["tiles_with_2000_cells"] = int(big.sum())
    for k in ("grav", "grav_bp", "vgg", "sed", "age", "dist_coast"):
        v = c[k].astype("float64")
        ok = np.isfinite(v)
        cnt = np.bincount(inv[ok], minlength=ids.size)
        mv = np.bincount(inv[ok], v[ok], minlength=ids.size) / np.maximum(cnt, 1)
        my = np.bincount(inv[ok], y[ok], minlength=ids.size) / np.maximum(cnt, 1)
        use = big & (cnt >= 2000)
        inside = ok & use[inv]
        out["correlation_with_depth"][k] = {
            "all cells": corr(v, y), "between tile means": corr(mv[use], my[use]), "tiles": int(use.sum()),
            "within tiles": corr(v[inside] - mv[inv[inside]], y[inside] - my[inv[inside]])}

    # (b) no seafloor age
    no = ~np.isfinite(c["age"].astype("float64"))
    out["no_age"] = {"share": float(no.mean()), "share shallower than 2 km": float((y[no] > -2000).mean()),
                     "mean depth": float(y[no].mean()), "mean depth with age": float(y[~no].mean()),
                     "share shallower than 2 km with age": float((y[~no] > -2000).mean())}
    # (c) thin sediment
    thin = c["sed"].astype("float64") < 500
    out["thin_sediment"] = {"share": float(thin.mean()), "share deeper than 5 km": float((y[thin] < -5000).mean()),
                            "share deeper than 5 km elsewhere": float((y[~thin] < -5000).mean())}
    # (d) isolated test cells
    xy = km_xy(lon, lat)
    depth, _, t = load_labels()
    d64, g_bp = depth.astype("float64"), read("grav_bp_480m.tif")
    row, col = c["row"], c["col"]
    rms = lambda e: float(np.sqrt(np.mean(e ** 2)))
    iso = {"share shallower than 1 km, all cells": float((y > -1000).mean()), "share shallower than 1 km": [],
           "classical, all": [], "classical, deeper than 1 km": []}
    for draw in range(DRAWS):
        te = draw_test(xy, np.random.default_rng(500 + draw))
        pool = np.setdiff1d(np.arange(y.size), te)
        is_val = np.random.default_rng(10_000 * draw).random(pool.size) < VAL_SHARE
        role = np.full(depth.shape, ROLE_BUFFER, dtype="int8")
        role[row[pool[~is_val]], col[pool[~is_val]]] = ROLE_TRAIN
        role[row[pool[is_val]], col[pool[is_val]]] = ROLE_VAL
        role[row[te], col[te]] = ROLE_TEST
        e = linear_fit_predict(d64, role, t, g_bp)["sounding trend + k * g_bp"][row[te], col[te]] - y[te]
        deep = y[te] <= -1000
        iso["share shallower than 1 km"].append(float((~deep).mean()))
        iso["classical, all"].append(rms(e))
        iso["classical, deeper than 1 km"].append(rms(e[deep]))
        print(draw, round(rms(e)), round(rms(e[deep])), round(float((~deep).mean()), 3), flush=True)
    out["isolated_test_cells"] = iso
    print(json.dumps({k: v for k, v in out.items() if k != "isolated_test_cells"}, indent=1))
    print({k: float(np.mean(v)) for k, v in iso.items()})
    (RESULTS / "review24_regional_depth.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
