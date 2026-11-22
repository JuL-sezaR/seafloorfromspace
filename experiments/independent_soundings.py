"""
E42. Check against soundings that are NOT in our multibeam compilation. Plan: docs/report_notes.md 7.31, committed
before running.

GEBCO's type-identifier grid marks cells based on direct measurements. Cells that GEBCO marks as measured
(TID share >= 0.5) but where our compilation has no multibeam pixel at all (validfrac = 0) carry depths from other
surveys (other cruises, single-beam lines, ...). The GEBCO depth there is used as the reference ("truth").
Models (trained on ALL our labelled cells, i.e. the product versions behind the E36 map):
    classical method   sounding trend from all labelled cells + a + k * g_bp
    ridge              12 features, 600,000 sampled labelled cells (as E36)
Reported on 400,000 sampled reference cells, deeper than 200 m (primary) and on the shelf (<= 200 m) separately,
by distance to the nearest labelled cell (0-16, 16-50, 50-100, >= 100 km) and inside / outside the area of
applicability (E40 rule, reference = 60,000 labelled cells).
Caveats: the reference is GEBCO's gridded value, not raw soundings; TID gives the source type, not the cruise;
"measured" cells may still be partly interpolated.

    python -m experiments.independent_soundings     # -> results/independent_soundings.json
"""
import json

import numpy as np
from scipy.ndimage import distance_transform_edt

from experiments.aoa import fit_aoa
from experiments.bootstrap_tiles import tiles_of
from src.dataset import FEATURES, SMOOTH_KM, _at_cells, _gradients, _load_crop, _smooth, load_cells
from src.evaluate import RESULTS, metrics
from src.features import bandpass
from src.linear_baseline import fit_predict, read
from src.split import ROLE_TRAIN, load_labels
from src.tabular_models import TRAIN_SAMPLE, make_ridge, sample

N_REF = 400_000
BANDS = [(0, 16), (16, 50), (50, 100), (100, 1e9)]
CELL_KM = 0.4787


def features_at(r, c, t):
    lon, lat = t.c + t.a * (c + 0.5), t.f + t.e * (r + 0.5)
    f = {}
    grav, vgg = _load_crop("grav"), _load_crop("vgg")
    f["grav"] = _at_cells(grav, lon, lat)
    f["grav_bp"] = _at_cells(bandpass(grav), lon, lat)
    for k in SMOOTH_KM:
        f[f"grav_s{k}"] = _at_cells(_smooth(grav, k), lon, lat)
    gx, gy = _gradients(grav)
    f["grav_dx"], f["grav_dy"] = _at_cells(gx, lon, lat), _at_cells(gy, lon, lat)
    f["vgg"] = _at_cells(vgg, lon, lat)
    f["vgg_s20"] = _at_cells(_smooth(vgg, 20), lon, lat)
    for name, tif in (("sed", "sed_480m.tif"), ("age", "age_480m.tif"), ("dist_coast", "dist_coast_km_480m.tif")):
        f[name] = read(tif)[r, c].astype("float32")
    return np.column_stack([f[k] for k in FEATURES]).astype("float64")


def main():
    depth, labelled, t = load_labels()
    depth = depth.astype("float64")
    tid = read("tid_measured_frac_480m.tif")
    vf = np.nan_to_num(read("validfrac_480m.tif"))
    gebco = read("gebco_480m.tif")
    land = read("land_mask_480m.tif") > 0.5
    cand = (tid >= 0.5) & (vf == 0) & (gebco < 0) & ~land
    print(f"GEBCO-measured cells without any multibeam pixel of ours: {cand.sum():,}")
    rng = np.random.default_rng(0)
    flat = rng.choice(np.flatnonzero(cand), N_REF, replace=False)
    r, c = np.divmod(flat, depth.shape[1])
    truth = gebco[r, c]
    dist = distance_transform_edt(~labelled, sampling=(CELL_KM, CELL_KM * np.cos(np.radians(21.5))))[r, c]

    Xr = features_at(r, c, t)
    ok = np.isfinite(Xr[:, :9]).all(1) & np.isfinite(Xr[:, 11])
    cells = load_cells()
    X = np.column_stack([cells[k] for k in FEATURES]).astype("float64")
    y = cells["depth"].astype("float64")
    tr = sample(np.arange(y.size), TRAIN_SAMPLE, np.random.default_rng(0))
    pred = {"ridge": np.full(N_REF, np.nan)}
    pred["ridge"][ok] = make_ridge(0.01).fit(X[tr], y[tr]).predict(Xr[ok])
    role = np.where(labelled, ROLE_TRAIN, -1).astype("int8")
    grid = fit_predict(depth, role, t, read("grav_bp_480m.tif"))["sounding trend + k * g_bp"]
    pred["classical"] = grid[r, c]
    w = depth.shape[1]
    cflat = cells["row"].astype("int64") * w + cells["col"]
    ref = rng.choice(len(X), 60_000, replace=False)
    di_of, thr, _ = fit_aoa(X[ref], tiles_of(cflat[ref], w, t), rng)
    outside = np.zeros(N_REF, bool)
    outside[ok] = di_of(Xr[ok]) > thr

    out = {"candidates": int(cand.sum()), "sampled": N_REF, "usable": int(ok.sum()), "groups": {}}

    def report(name, sel):
        res = {}
        for m in ("classical", "ridge"):
            s = sel & ok & np.isfinite(pred[m])
            res[m] = metrics(truth[s], pred[m][s]) if s.sum() > 0 else None
        out["groups"][name] = res
        if res["ridge"] is not None:
            print(f"  {name:34s} n {res['ridge']['n']:8,d} | classical RMSE {res['classical']['rmse']:6.0f} "
                  f"| ridge RMSE {res['ridge']['rmse']:6.0f}, MAE {res['ridge']['mae']:5.0f}, bias {res['ridge']['bias']:+5.0f}, "
                  f"within 100 m {res['ridge']['within_100m']:.1%}")

    deep = truth < -200
    print("reference = GEBCO depth at GEBCO-measured cells outside our compilation:")
    report("deeper than 200 m (primary)", deep)
    report("shelf, 0-200 m", ~deep)
    for lo, hi in BANDS:
        report(f"deep, {lo}-{hi if hi < 1e9 else 'inf'} km from our labels", deep & (dist >= lo) & (dist < hi))
    report("deep, inside the AOA", deep & ~outside)
    report("deep, outside the AOA", deep & outside)
    (RESULTS / "independent_soundings.json").write_text(json.dumps(out, indent=1, default=float))
    print("saved results/independent_soundings.json")


if __name__ == "__main__":
    main()
