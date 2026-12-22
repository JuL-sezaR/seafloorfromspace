"""
Review 12 (post hoc). Does the sediment gain come from short-scale detail that could copy the bathymetry?
GlobSed in our region is the Divins (2003) compilation (seismic, drilling, isopach maps; no bathymetry grid),
but how old isopach maps were contoured in data gaps is unknown. If the sediment input copied the seafloor,
its gain should come mostly from short scales. Here the sediment grid is smoothed with a Gaussian of sigma
20, 50 and 100 km (normalised convolution over the valid cells) before it enters ridge regression; all other
inputs, the training sample and the test cells are as in the main runs (seeds 0-9).

    python -m experiments.review12_smoothed_sediment   # -> results/review12_smoothed_sediment.json
"""
import json

import numpy as np
import rasterio

from src.dataset import FEATURES, load_cells
from src.evaluate import RESULTS
from src.features import gaussian_lowpass_km
from src.split import CONFIRM_SEEDS, DATA, ROLE_TEST, ROLE_TRAIN, SEEDS, load_roles
from src.tabular_models import TRAIN_SAMPLE, make_ridge, sample

SIGMAS_KM = (20, 50, 100)


def smooth_sediment(sigma_km):
    with rasterio.open(DATA / "sed_480m.tif") as src:
        a, t = src.read(1).astype("float64"), src.transform
    lats = t.f + t.e * (np.arange(a.shape[0]) + 0.5)
    m = np.isfinite(a)
    num = gaussian_lowpass_km(np.where(m, a, 0.0), sigma_km, lats, abs(t.e), t.a)
    den = gaussian_lowpass_km(m.astype("float64"), sigma_km, lats, abs(t.e), t.a)
    out = np.full_like(a, np.nan)
    ok = den > 1e-3
    out[ok] = num[ok] / den[ok]
    return out


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def main():
    cells = load_cells()
    y = cells["depth"].astype("float64")
    row, col = cells["row"], cells["col"]
    X = np.column_stack([cells[f] for f in FEATURES]).astype("float32")
    j = FEATURES.index("sed")
    variants = {"all inputs": X, "no sediment": np.delete(X, j, axis=1)}
    raw = cells["sed"].astype("float64")
    for s in SIGMAS_KM:
        sm = smooth_sediment(s)[row, col]
        sm[~np.isfinite(raw)] = np.nan          # keep the same missing cells as the raw input
        Xs = X.copy()
        Xs[:, j] = sm
        variants[f"sediment sigma {s} km"] = Xs
        ok = np.isfinite(raw) & np.isfinite(sm)
        print(f"sigma {s} km: corr(raw, smoothed) {np.corrcoef(raw[ok], sm[ok])[0, 1]:.3f}")
    seeds = list(SEEDS) + list(CONFIRM_SEEDS)
    res = {k: [] for k in variants}
    for seed in seeds:
        role = load_roles(seed)[row, col]
        rng = np.random.default_rng(seed)
        tr = sample(np.flatnonzero(role == ROLE_TRAIN), TRAIN_SAMPLE, rng)
        te = np.flatnonzero(role == ROLE_TEST)
        for k, Xv in variants.items():
            res[k].append(rmse(make_ridge(0.01).fit(Xv[tr], y[tr]).predict(Xv[te]), y[te]))
        print(f"seed {seed}: " + "  ".join(f"{k} {v[-1]:.1f}" for k, v in res.items()))
    base, nosed = np.array(res["all inputs"]), np.array(res["no sediment"])
    summary = {}
    for k, v in res.items():
        v = np.array(v)
        summary[k] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)),
                      "gain_vs_no_sediment": float((nosed - v).mean()),
                      "share_of_raw_gain": float((nosed - v).mean() / (nosed - base).mean()),
                      "better_than_no_sediment": int((v < nosed).sum())}
        print(f"{k:22s} {v.mean():6.1f} +/- {v.std(ddof=1):5.1f}  gain vs no sediment "
              f"{summary[k]['gain_vs_no_sediment']:6.1f} m ({summary[k]['share_of_raw_gain']:.0%} of raw), "
              f"better in {summary[k]['better_than_no_sediment']}/10")
    out = {"seeds": seeds, "rmse": res, "summary": summary}
    (RESULTS / "review12_smoothed_sediment.json").write_text(json.dumps(out, indent=1))
    print("saved results/review12_smoothed_sediment.json")


if __name__ == "__main__":
    main()
