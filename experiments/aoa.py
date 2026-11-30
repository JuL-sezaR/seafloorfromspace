"""
E40. Area of applicability (AOA; Meyer & Pebesma 2021). Plan: docs/report_notes.md 7.30, committed before running.

Dissimilarity index DI of a point = distance in the (standardised) input space to the nearest training point,
divided by the mean distance between training points. Inputs: the 12 features with missing age / sediment filled
with the training median plus two 0/1 missing flags, all standardised on the training points, equal weights.
Threshold: the training points' DI is computed against training points of OTHER 2-degree tiles (spatial CV
folds); the AOA threshold is the largest training DI not above Q3 + 1.5 IQR. Points with DI above it are outside
the AOA (the model has not seen similar inputs).

(a) Map (for E36): reference = 60,000 cells sampled from all labelled cells; every 8th ocean cell (~3.8 km).
(b) Check on test tiles, seeds 0-9: reference = 60,000 of that seed's training cells; 100,000 sampled test cells;
    RMSE of ridge and ridge + 1x1 MLP inside vs outside the AOA. Claim AOA1: ridge RMSE outside > inside
    (confirmed 10/10; supported >= 8/10 and mean > std), over seeds with >= 200 test cells outside.

    python -m experiments.aoa     # -> results/aoa.json, figures/aoa_map.png
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.distance import pdist
from sklearn.neighbors import NearestNeighbors

from experiments.bootstrap_tiles import load_all, tiles_of
from src.dataset import FEATURES, SMOOTH_KM, _at_cells, _gradients, _load_crop, _smooth, load_cells
from src.evaluate import RESULTS
from src.features import bandpass
from src.linear_baseline import read
from src.split import CONFIRM_SEEDS, ROLE_TRAIN, SEEDS, load_labels, load_roles

N_REF = 60_000
N_TEST = 100_000
STEP = 8
K = 100


class Space:
    """Input space defined by a reference (training) set: median fill + missing flags + standardisation."""

    def __init__(self, Xref):
        self.med = np.nanmedian(Xref, axis=0)
        Z = self._raw(Xref)
        self.mu, self.sd = Z.mean(0), Z.std(0)
        self.sd[self.sd == 0] = 1

    def _raw(self, X):
        miss = np.isnan(X[:, [FEATURES.index("age"), FEATURES.index("sed")]]).astype("float64")
        Xf = np.where(np.isnan(X), self.med, X)
        return np.column_stack([Xf, miss])

    def __call__(self, X):
        return (self._raw(X) - self.mu) / self.sd


def fit_aoa(Xref, folds, rng):
    sp = Space(Xref)
    Z = sp(Xref)
    sub = rng.choice(len(Z), min(3000, len(Z)), replace=False)
    dmean = float(pdist(Z[sub]).mean())
    nn = NearestNeighbors(n_neighbors=K + 1, n_jobs=-1).fit(Z)
    dist, idx = nn.kneighbors(Z)
    di = np.full(len(Z), np.nan)
    other = folds[idx] != folds[:, None]
    other[:, 0] = False
    has = other.any(1)
    first = np.argmax(other, axis=1)
    di[has] = dist[has, first[has]] / dmean
    for i in np.flatnonzero(~has):   # no other-fold neighbour among the K nearest: exact search
        m = folds != folds[i]
        di[i] = np.min(np.linalg.norm(Z[m] - Z[i], axis=1)) / dmean
    q1, q3 = np.percentile(di, [25, 75])
    thr = float(di[di <= q3 + 1.5 * (q3 - q1)].max())
    nn1 = NearestNeighbors(n_neighbors=1, n_jobs=-1).fit(Z)
    return lambda X: nn1.kneighbors(sp(X))[0][:, 0] / dmean, thr, di


def map_features(t, shape):
    land = read("land_mask_480m.tif") > 0.5
    R, C = np.meshgrid(np.arange(0, shape[0], STEP), np.arange(0, shape[1], STEP), indexing="ij")
    ocean = ~land[R, C]
    r, c = R[ocean], C[ocean]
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
    X = np.column_stack([f[k] for k in FEATURES]).astype("float64")
    ok = np.isfinite(X[:, :9]).all(1) & np.isfinite(X[:, 11])
    return R, C, ocean, X, ok


def verdict(d):
    if d.size == 0:
        return "not testable"
    wins = int((d > 0).sum())
    if wins == d.size:
        return "confirmed"
    if wins >= d.size - (2 if d.size >= 10 else 1) and d.size > 2 and d.mean() > d.std(ddof=1):
        return "supported"
    return "not confirmed"


def main():
    depth, labelled, t = load_labels()
    cells = load_cells()
    X = np.column_stack([cells[f] for f in FEATURES]).astype("float64")
    w = depth.shape[1]
    cflat = cells["row"].astype("int64") * w + cells["col"]
    ctile = tiles_of(cflat, w, t)
    rng = np.random.default_rng(0)

    # (b) check on test tiles
    preds = load_all()
    rows, diffs = [], []
    for seed in list(SEEDS) + list(CONFIRM_SEEDS):
        role = load_roles(seed)[cells["row"], cells["col"]]
        tr = np.flatnonzero(role == ROLE_TRAIN)
        ref = rng.choice(tr, N_REF, replace=False)
        di_of, thr, _ = fit_aoa(X[ref], ctile[ref], rng)
        p = preds[seed]
        pick = rng.choice(p["flat"].size, min(N_TEST, p["flat"].size), replace=False)
        ci = np.searchsorted(cflat, p["flat"][pick])
        di = di_of(X[ci])
        outside = di > thr
        truth = depth.ravel()[p["flat"][pick]].astype("float64")
        rr = {}
        for m in ("ridge", "pointwise"):
            e2 = (p[m][pick].astype("float64") - truth) ** 2
            rr[m] = (float(np.sqrt(e2[~outside].mean())), float(np.sqrt(e2[outside].mean())) if outside.any() else None)
        rows.append(dict(seed=seed, threshold=thr, share_outside=float(outside.mean()), n_outside=int(outside.sum()),
                         ridge_in_out=rr["ridge"], pointwise_in_out=rr["pointwise"]))
        if outside.sum() >= 200:
            diffs.append(rr["ridge"][1] - rr["ridge"][0])
        print(f"seed {seed}: threshold {thr:.3f}, outside AOA {outside.mean():.1%} ({outside.sum():,} of {pick.size:,}); "
              f"ridge RMSE inside {rr['ridge'][0]:.0f}, outside {rr['ridge'][1] if rr['ridge'][1] is None else round(rr['ridge'][1])}; "
              f"1x1 inside {rr['pointwise'][0]:.0f}, outside {rr['pointwise'][1] if rr['pointwise'][1] is None else round(rr['pointwise'][1])}",
              flush=True)
    d = np.array(diffs)
    v = verdict(d)
    print(f"AOA1 ridge RMSE outside > inside: {d.mean() if d.size else float('nan'):+.0f} m over {d.size} seeds with >= 200 "
          f"outside cells, holds in {(d > 0).sum()} -> {v.upper()}")

    # (a) map
    ref = rng.choice(len(X), N_REF, replace=False)
    di_of, thr, _ = fit_aoa(X[ref], ctile[ref], rng)
    R, C, ocean, Xm, ok = map_features(t, depth.shape)
    dim = np.full(len(Xm), np.nan)
    dim[ok] = di_of(Xm[ok])
    out_map = dim > thr
    print(f"map: threshold {thr:.3f}; {np.mean(out_map[ok]):.1%} of {ok.sum():,} ocean points outside the AOA")
    g = np.full(R.shape, np.nan)
    g[ocean] = dim
    ext = [t.c, t.c + t.a * depth.shape[1], t.f + t.e * depth.shape[0], t.f]
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 6.2), constrained_layout=True, sharey=True)
    im = axs[0].imshow(g, extent=ext, cmap="magma_r", vmin=0, vmax=max(2 * thr, 0.5))
    fig.colorbar(im, ax=axs[0], shrink=0.7, label="dissimilarity index DI")
    axs[0].set_title("Dissimilarity to the training inputs", loc="left", fontsize=10)
    a = np.where(np.isnan(g), np.nan, (g > thr).astype(float))
    axs[1].imshow(a, extent=ext, cmap="RdYlGn_r", vmin=0, vmax=1)
    axs[1].contour(np.flipud(labelled[::STEP, ::STEP].astype(float)), levels=[0.5], colors="black",
                   linewidths=0.3, extent=ext, origin="lower")
    axs[1].set_title(f"Area of applicability (green inside, red outside; DI > {thr:.2f})", loc="left", fontsize=10)
    for ax in axs:
        ax.set_xlabel("Longitude (°)")
    axs[0].set_ylabel("Latitude (°)")
    fig.savefig("figures/aoa_map.png", dpi=130)
    out = {"check": rows, "AOA1": {"diff_m": d.round(1).tolist(), "verdict": v},
           "map": {"threshold": thr, "share_outside": float(np.mean(out_map[ok])), "points": int(ok.sum())}}
    (RESULTS / "aoa.json").write_text(json.dumps(out, indent=1))
    print("saved results/aoa.json, figures/aoa_map.png")


if __name__ == "__main__":
    main()
