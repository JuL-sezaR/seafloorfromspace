"""
E68. Do the geological inputs carry more than spatial structure? (fourth external review, 19 Dec 2026)

Each geological grid (sediment thickness, seafloor age, distance to the coast) is replaced by a surrogate with the
same power spectrum, so the same spatial correlation and smoothness, but random phases: the Fourier amplitudes of
the grid are kept and its phases are taken from white noise, and the result is rank-mapped back to the values of
the original grid (amplitude-adjusted surrogate). Missing values (age on the margin, land) are filled with the
grid mean before the transform, so the surrogates carry no missing-value pattern. Ridge and LightGBM are trained
on the nine gravity inputs plus the three surrogates, with the usual samples and settings, seeds 0-9, three
surrogate realisations each.
Reading fixed before running: if the surrogates lower the RMSE far less than the real geology does (gravity only
1030 / 912 m, all inputs 328 / 370 m), the geological inputs carry information beyond their spatial structure.

    python -m experiments.review4_surrogate_geology      # -> results/review4_surrogate_geology.json
"""
import json
import time

import lightgbm as lgb
import numpy as np
import rasterio
from scipy import fft

from src.dataset import FEATURES, load_cells
from src.evaluate import RESULTS
from src.split import CONFIRM_SEEDS, ROLE_TEST, ROLE_TRAIN, ROLE_VAL, SEEDS, load_roles
from src.tabular_models import LGB_PARAMS, TRAIN_SAMPLE, VAL_SAMPLE, make_ridge, sample

GEO = {"sed": "sed_480m.tif", "age": "age_480m.tif", "dist_coast": "dist_coast_km_480m.tif"}
GRAV = [f for f in FEATURES if f not in GEO]
REALISATIONS = 3


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def surrogate(grid, rng):
    """Amplitude-adjusted phase-randomised surrogate of a 2-D grid (NaN filled with the mean first)."""
    x = np.where(np.isfinite(grid), grid, np.nanmean(grid)).astype("float64")
    m = x.mean()
    amp = np.abs(fft.rfft2(x - m, workers=-1))
    phase = np.angle(fft.rfft2(rng.standard_normal(x.shape), workers=-1))
    s = fft.irfft2(amp * np.exp(1j * phase), s=x.shape, workers=-1)
    out = np.empty(x.size)
    out[np.argsort(s, axis=None)] = np.sort(x, axis=None)    # rank-map to the original values
    return out.reshape(x.shape).astype("float32")


def main():
    cells = load_cells()
    row, col = cells["row"], cells["col"]
    y = cells["depth"].astype("float64")
    Xg = np.column_stack([cells[f] for f in GRAV]).astype("float32")
    grids = {}
    for k, f in GEO.items():
        with rasterio.open("data/" + f) as src:
            grids[k] = src.read(1).astype("float32")
    sur = []
    for r in range(REALISATIONS):
        t0 = time.time()
        rng = np.random.default_rng(1000 + r)
        cols = [surrogate(grids[k], rng)[row, col] for k in GEO]
        real = [cells[k] for k in GEO]
        corr = [float(np.corrcoef(a, np.nan_to_num(b, nan=np.nanmean(b)))[0, 1]) for a, b in zip(cols, real)]
        print(f"realisation {r}: correlation with the real input at labelled cells "
              + ", ".join(f"{k} {c:+.2f}" for k, c in zip(GEO, corr)) + f" ({time.time() - t0:.0f} s)", flush=True)
        sur.append(np.column_stack(cols).astype("float32"))
    res = {"ridge": [], "lgbm": []}
    per_real = {"ridge": [], "lgbm": []}
    for seed in list(SEEDS) + list(CONFIRM_SEEDS):
        t0 = time.time()
        role = load_roles(seed)[row, col]
        rng = np.random.default_rng(seed)
        tr = sample(np.flatnonzero(role == ROLE_TRAIN), TRAIN_SAMPLE, rng)
        va = sample(np.flatnonzero(role == ROLE_VAL), VAL_SAMPLE, rng)
        te = np.flatnonzero(role == ROLE_TEST)
        rr, rl = [], []
        for S in sur:
            X = np.column_stack([Xg, S])
            rr.append(rmse(make_ridge(0.01).fit(X[tr], y[tr]).predict(X[te]), y[te]))
            gbm = lgb.LGBMRegressor(random_state=seed, **LGB_PARAMS)
            gbm.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], callbacks=[lgb.early_stopping(100, verbose=False)])
            rl.append(rmse(gbm.predict(X[te]), y[te]))
        per_real["ridge"].append(rr)
        per_real["lgbm"].append(rl)
        res["ridge"].append(float(np.mean(rr)))
        res["lgbm"].append(float(np.mean(rl)))
        print(f"seed {seed}: ridge {res['ridge'][-1]:.0f} ({' '.join(f'{v:.0f}' for v in rr)}), "
              f"LightGBM {res['lgbm'][-1]:.0f} ({' '.join(f'{v:.0f}' for v in rl)})  ({time.time() - t0:.0f} s)", flush=True)
    ref = json.load(open(RESULTS / "coords_baseline.json"))["rmse"]["block"]
    summary = {}
    for m in ("ridge", "lgbm"):
        v = np.array(res[m])
        g = np.array(ref["gravity + VGG"][m])
        a = np.array(ref["gravity + VGG + geology (all 12)"][m])
        summary[m] = {"surrogate": {"mean": float(v.mean()), "std": float(v.std(ddof=1))},
                      "gravity only": float(g.mean()), "all inputs": float(a.mean()),
                      "gain of surrogates over gravity only": float((g - v).mean()),
                      "gain of real geology over surrogates": float((v - a).mean()),
                      "real better than surrogate in": int((a < v).sum())}
        s = summary[m]
        print(f"{m}: surrogate {s['surrogate']['mean']:.1f} +/- {s['surrogate']['std']:.1f} m | gravity only "
              f"{s['gravity only']:.1f} | all inputs {s['all inputs']:.1f} | real geology better in "
              f"{s['real better than surrogate in']}/10")
    (RESULTS / "review4_surrogate_geology.json").write_text(json.dumps(
        {"per_seed_mean_over_realisations": res, "per_realisation": per_real, "summary": summary,
         "realisations": REALISATIONS}, indent=1))
    print("saved results/review4_surrogate_geology.json")


if __name__ == "__main__":
    main()
