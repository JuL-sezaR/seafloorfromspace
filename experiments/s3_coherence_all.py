"""
S3b. Spectral coherence for all five models on all ten development seeds (S3 ran all five on seed 0 only).

Same method as experiments/s3_coherence.py: non-overlapping windows of consecutive labelled TEST cells along grid
rows (EW) and columns (NS), linearly detrended and Hann-tapered, ensemble coherence per wavelength. Instead of
retraining, it reads the saved test predictions used for Tables 1 and 3:
    results/main_preds.npz                   classical linear, ridge, LightGBM   (seeds 0-9)
    results/context_vs_pointwise_preds.npz   ridge + MLP, ridge + U-Net          (seeds 0-9)
Reported per model, configuration and seed: mean coherence for wavelengths shorter than 12 km and between 15 and
60 km (SHORT_KM, LONG_KM), and the largest single coherence value below 12 km.

    python -m experiments.s3_coherence_all      # -> results/s3_coherence_all.json
"""
import json

import numpy as np

from experiments.s3_coherence import CONFIGS, MIN_WINDOWS, cell_km, cut_windows, ensemble_coherence, extract_windows
from experiments.s_common import ALL_SEEDS
from src.evaluate import RESULTS
from src.split import ROLE_TEST, load_labels, load_roles

MODELS = [("Smith & Sandwell*", "main", "linear"), ("Ridge", "main", "ridge"), ("LightGBM", "main", "lgbm"),
          ("Ridge + MLP", "cvp", "pointwise"), ("Ridge + U-Net", "cvp", "unet")]
SHORT_KM = (0.0, 12.0)    # below the resolution limit quoted in the report
LONG_KM = (15.0, 60.0)


def band(res, lo, hi):
    sel = (res["wavelength_km"] >= lo) & (res["wavelength_km"] < hi)
    if res["n"] < MIN_WINDOWS or not sel.any():
        return None
    return float(res["coherence"][sel].mean())


def main():
    depth, _, transform = load_labels()
    depth = depth.astype("float64")
    arch = {"main": np.load(RESULTS / "main_preds.npz"), "cvp": np.load(RESULTS / "context_vs_pointwise_preds.npz")}
    out = {"configs": {k: {"axis": a, "length": n} for k, (a, n) in CONFIGS.items()},
           "bands_km": {"short": SHORT_KM, "long": LONG_KM}, "n_windows": {}, "short": {}, "long": {}, "max_short": {}}
    for seed in ALL_SEEDS:
        flat = arch["main"][f"s{seed}_flat"]
        assert np.array_equal(flat, arch["cvp"][f"s{seed}_flat"])
        test = load_roles(seed) == ROLE_TEST
        assert np.array_equal(np.sort(flat), np.flatnonzero(test.ravel())), f"seed {seed}: test cells differ"
        grids = {}
        for name, src, key in MODELS:
            g = np.full(depth.size, np.nan)
            g[flat] = arch[src][f"s{seed}_{key}"]
            grids[name] = g.reshape(depth.shape)
        out["n_windows"][seed] = {}
        for cfg, (axis, length) in CONFIGS.items():
            w = extract_windows(test, length, axis)
            out["n_windows"][seed][cfg] = int(len(w))
            truth = cut_windows(depth, w, length, axis)
            for name, g in grids.items():
                pred = cut_windows(g, w, length, axis)
                assert np.isfinite(pred).all(), f"{name}: non-finite prediction inside a window"
                r = ensemble_coherence(pred, truth, cell_km(transform, axis))
                out["short"].setdefault(cfg, {}).setdefault(name, {})[seed] = band(r, *SHORT_KM)
                out["long"].setdefault(cfg, {}).setdefault(name, {})[seed] = band(r, *LONG_KM)
                below = r["coherence"][r["wavelength_km"] < SHORT_KM[1]]
                out["max_short"].setdefault(cfg, {}).setdefault(name, {})[seed] = (
                    float(below.max()) if r["n"] >= MIN_WINDOWS and below.size else None)
        print(f"seed {seed}: windows " + ", ".join(f"{k} {v}" for k, v in out["n_windows"][seed].items()), flush=True)

    print(f"\nmean coherence below {SHORT_KM[1]:g} km | {LONG_KM[0]:g}-{LONG_KM[1]:g} km | max single value below "
          f"{SHORT_KM[1]:g} km, over seeds with >= {MIN_WINDOWS} windows")
    for cfg in CONFIGS:
        print(f"  {cfg}")
        for name, _, _ in MODELS:
            s = [v for v in out["short"][cfg][name].values() if v is not None]
            l = [v for v in out["long"][cfg][name].values() if v is not None]
            m = [v for v in out["max_short"][cfg][name].values() if v is not None]
            print(f"    {name:18s} short {np.mean(s):.3f} (max seed {max(s):.3f}, {len(s)} seeds) | "
                  f"long {np.mean(l):.3f} (min seed {min(l):.3f}) | max single {max(m):.3f}")
    json.dump(out, open(RESULTS / "s3_coherence_all.json", "w"), indent=1)
    print("saved results/s3_coherence_all.json")


if __name__ == "__main__":
    main()
