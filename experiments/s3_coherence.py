"""
S3. Spectral coherence by wavelength. At which wavelengths does each model agree with the true depth?
The labels are sparse ship tracks, so the analysis is along-track: non-overlapping windows of consecutive
labelled TEST cells, linearly detrended and Hann-tapered, ensemble coherence and gain per wavelength.
    EW128 / NS128   128-cell windows (about 57 / 61 km), east-west / north-south
    EW256           256-cell windows (about 114 km), east-west only
Plan: docs/experiments_s.md (committed before running). Seed 0: Baseline 1, ridge, LightGBM (saved predictions),
ridge + 1x1 MLP and ridge + U-Net (trained here); seeds 1-9: Baseline 1 and ridge.
Limit: wavelengths above about 120 km (the classical method's trend) cannot be seen with these tracks.

    python -m experiments.s3_coherence      # -> results/s3_coherence.json, figures/s3_coherence.png
"""
import json

import numpy as np
from scipy.signal import detrend

from experiments.s_common import ALL_SEEDS, load_table
from src.evaluate import RESULTS
from src.split import ROLE_TEST, load_labels, load_roles

MIN_WINDOWS = 30
BANDS = ((15, 20), (20, 30), (30, 40), (40, 60), (60, 120))
CONFIGS = {"EW128": (1, 128), "NS128": (0, 128), "EW256": (1, 256)}     # name: (axis, window length)
MEAN_LAT = 21.5                                                         # study-area mean latitude


def cell_km(transform, axis: int) -> float:
    """Cell size in km along a window: east-west (axis 1) shrinks with latitude, north-south (axis 0) does not."""
    if axis == 1:
        return abs(transform.a) * 111.32 * np.cos(np.radians(MEAN_LAT))
    return abs(transform.e) * 110.57


def extract_windows(mask: np.ndarray, length: int, axis: int) -> np.ndarray:
    """(n, 2) int array of (line, start): non-overlapping windows lying entirely inside runs of consecutive True
    along `axis` (axis 1 = along rows, i.e. east-west)."""
    m = mask if axis == 1 else mask.T
    out = []
    for line, r in enumerate(m):
        if not r.any():
            continue
        d = np.diff(np.concatenate(([0], r.astype(np.int8), [0])))
        for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
            out.extend((line, s) for s in range(a, b - length + 1, length))
    return np.array(out, dtype=int).reshape(-1, 2)


def cut_windows(grid: np.ndarray, windows: np.ndarray, length: int, axis: int) -> np.ndarray:
    """(n, length) array of the grid values in each window."""
    if axis == 1:
        return np.stack([grid[line, s:s + length] for line, s in windows]) if len(windows) else np.empty((0, length))
    return np.stack([grid[s:s + length, line] for line, s in windows]) if len(windows) else np.empty((0, length))


def ensemble_coherence(pred: np.ndarray, truth: np.ndarray, dx_km: float) -> dict:
    """pred, truth: (n_windows, length). Each window is linearly detrended and Hann-tapered. Returns wavelength (km,
    zero frequency excluded), coherence |sum P T*|^2 / (sum |P|^2 sum |T|^2), gain |sum P T*| / sum |T|^2, and n."""
    length = pred.shape[1]
    taper = np.hanning(length)

    def spec(x):
        return np.fft.rfft(detrend(np.asarray(x, dtype="float64"), axis=1) * taper, axis=1)[:, 1:]

    P, T = spec(pred), spec(truth)
    cross = (P * T.conj()).sum(axis=0)
    spp, stt = (np.abs(P) ** 2).sum(axis=0), (np.abs(T) ** 2).sum(axis=0)
    wavelength = 1.0 / np.fft.rfftfreq(length, dx_km)[1:]
    return {"wavelength_km": wavelength, "coherence": np.abs(cross) ** 2 / (spp * stt),
            "gain": np.abs(cross) / stt, "n": int(pred.shape[0])}


def band_mean(res: dict, lo_km: float, hi_km: float, min_windows: int = MIN_WINDOWS):
    """Mean coherence over wavelengths in [lo, hi); None if the band is empty or has fewer windows than allowed."""
    sel = (res["wavelength_km"] >= lo_km) & (res["wavelength_km"] < hi_km)
    if res["n"] < min_windows or not sel.any():
        return None
    return float(res["coherence"][sel].mean())


# ------------------------------------------------------------------------------------------ the run
def _seed_grids(role, c, ridge, extra):
    from src.linear_baseline import fit_predict
    base = fit_predict(c["depth"].astype("float64"), role, c["transform"], c["g_bp"])["sounding trend + k * g_bp"]
    return {"Baseline 1": base.astype("float32"), "Ridge": ridge, **extra}


def _seed0_extra(c, role, ridge_grid_):
    """Saved LightGBM predictions, plus the two residual networks trained here (seed 0, all training tiles)."""
    import torch

    import src.cnn as cnn
    cells = c["cells"]
    saved = np.load(RESULTS / "predictions_seed0_test.npz")
    rr, cc = cells["row"][saved["idx"]], cells["col"][saved["idx"]]
    # the recomputed ridge differs from the saved one by float noise only (max 0.3 m, RMS 0.014 m, checked 23 Nov)
    assert np.sqrt(np.mean((ridge_grid_[rr, cc] - saved["ridge"]) ** 2)) < 0.1, "ridge differs from the saved seed-0 predictions"
    lgbm = np.full(c["depth"].shape, np.nan, dtype="float32")
    lgbm[rr, cc] = saved["lgbm"]
    extra = {"LightGBM": lgbm}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_raw = cnn.load_inputs(cnn.INPUTS + cnn.GEOLOGY)
    for arch, name in (("pointwise", "Ridge + 1x1 MLP"), ("unet", "Ridge + U-Net")):
        extra[name] = cnn.train_one("residual", 0, x_raw, c["depth"], role, ridge_grid_, c["transform"], device,
                                    cnn.MAX_EPOCHS, return_model=True, arch=arch)[0]
    return extra


def main():
    import src.cnn as cnn
    from src.linear_baseline import read
    X, y, cells = load_table()
    depth, _, transform = load_labels()
    c = {"cells": cells, "depth": depth.astype("float32"), "transform": transform, "g_bp": read("grav_bp_480m.tif")}
    result = {"configs": {k: {"axis": a, "length": n} for k, (a, n) in CONFIGS.items()}, "n_windows": {},
              "seed0": {}, "bands": {}, "p1": {}}
    band_by_seed = {}
    for seed in ALL_SEEDS:
        role = load_roles(seed)
        test = role == ROLE_TEST
        ridge = cnn.ridge_grid(cells, role[cells["row"], cells["col"]], seed, depth.shape)
        extra = _seed0_extra(c, role, ridge) if seed == 0 else {}
        grids = _seed_grids(role, c, ridge, extra)
        result["n_windows"][seed] = {}
        for cfg, (axis, length) in CONFIGS.items():
            w = extract_windows(test, length, axis)
            result["n_windows"][seed][cfg] = int(len(w))
            truth = cut_windows(c["depth"], w, length, axis)
            res = {}
            for model, g in grids.items():
                pred = cut_windows(g, w, length, axis)
                assert np.isfinite(pred).all(), f"{model}: non-finite prediction inside a window"
                res[model] = ensemble_coherence(pred, truth, cell_km(transform, axis))
            for model, r in res.items():
                band_by_seed.setdefault((cfg, model), {})[seed] = {f"{lo}-{hi}": band_mean(r, lo, hi) for lo, hi in BANDS}
            if seed == 0:
                result["seed0"][cfg] = {m: {"wavelength_km": r["wavelength_km"].round(2).tolist(),
                                            "coherence": r["coherence"].round(4).tolist(),
                                            "gain": r["gain"].round(4).tolist(), "n": r["n"]} for m, r in res.items()}
            result.setdefault("_res", {}).setdefault(seed, {})[cfg] = res
        print(f"seed {seed}: windows " + ", ".join(f"{k} {v}" for k, v in result["n_windows"][seed].items()), flush=True)

    # P1: ridge exceeds Baseline 1 by > 0.1 in 40-60 km and is within 0.1 in 15-30 km (per seed; EW128 primary)
    for cfg in ("EW128", "NS128"):
        flags = []
        for seed in ALL_SEEDS:
            r, b = result["_res"][seed][cfg]["Ridge"], result["_res"][seed][cfg]["Baseline 1"]
            hi_r, hi_b, lo_r, lo_b = band_mean(r, 40, 60), band_mean(b, 40, 60), band_mean(r, 15, 30), band_mean(b, 15, 30)
            ok = None if None in (hi_r, hi_b, lo_r, lo_b) else bool(hi_r - hi_b > 0.1 and abs(lo_r - lo_b) <= 0.1)
            flags.append({"seed": seed, "long_diff": None if hi_r is None else round(hi_r - hi_b, 3),
                          "short_diff": None if lo_r is None else round(lo_r - lo_b, 3), "holds": ok})
        result["p1"][cfg] = flags
        print(f"P1 {cfg}: holds in {sum(f['holds'] is True for f in flags)}/10 seeds; "
              f"long-wavelength gap " + " ".join(str(f['long_diff']) for f in flags))
    for (cfg, model), per_seed in band_by_seed.items():
        result["bands"].setdefault(cfg, {})[model] = per_seed

    _print_seed0(result)
    _plot(result, RESULTS.parent / "figures" / "s3_coherence.png")
    result.pop("_res")
    json.dump(result, open(RESULTS / "s3_coherence.json", "w"), indent=1)
    print("saved results/s3_coherence.json")


def _print_seed0(result):
    for cfg in CONFIGS:
        print(f"\nseed 0, {cfg}: coherence by wavelength (n windows {result['seed0'][cfg]['Ridge']['n']})")
        wl = result["seed0"][cfg]["Ridge"]["wavelength_km"][:8]
        print("  wavelength km: " + " ".join(f"{w:7.1f}" for w in wl))
        for m, r in result["seed0"][cfg].items():
            print(f"  {m:16s} " + " ".join(f"{v:7.2f}" for v in r["coherence"][:8]))


def _plot(result, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    for ax, cfg in zip(axes, CONFIGS):
        for m, r in result["seed0"][cfg].items():
            ax.plot(r["wavelength_km"][:10], r["coherence"][:10], marker="o", label=m)
        ax.set_xscale("log")
        ax.set_xticks([8, 12, 20, 30, 50, 100], ["8", "12", "20", "30", "50", "100"])
        ax.minorticks_off()
        ax.set_title(f"{cfg} (seed 0, {result['seed0'][cfg]['Ridge']['n']} windows)", fontsize=9)
        ax.set_xlabel("wavelength (km)")
        ax.set_ylim(0, 1.02)
    axes[0].set_ylabel("coherence with the true depth")
    axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    main()
