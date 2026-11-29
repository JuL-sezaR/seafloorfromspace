"""
S6. A closer Smith & Sandwell baseline. Baseline 1 is  trend + a + k * g_bp  (one slope, no downward continuation).
Here the high-pass gravity is continued down to the regional depth with a stabilising filter and the topography /
gravity slope varies over the region:  trend + a + S(x) * g.  Same sounding trend as Baseline 1, training cells only.
This is OUR version: the filter form and constant were not checked against the 1994 paper, and the final "polishing"
through measured soundings is not reproduced (test tiles have none nearby). Plan: docs/experiments_s.md.

    python -m experiments.s6_sandwell     # -> results/s6_sandwell.json, figures/s6_sandwell.png
"""
import numpy as np
import xarray as xr
from scipy.ndimage import map_coordinates

from experiments.s3_coherence import cell_km
from experiments.s_common import ALL_SEEDS, verdict
from src.evaluate import RESULTS, evaluate_grid, load_runs, print_table, save_runs, summarize_runs
from src.features import KM_PER_DEG_LAT, KM_PER_DEG_LON_EQ, sigma_for_cutoff, to_480m_grid
from src.linear_baseline import add_gravity, read, sounding_trend
from src.split import DATA, ROLE_TEST, ROLE_TRAIN, ROLE_VAL, load_labels, load_roles

A_CHOICES = (2000.0, 6233.0, 9500.0, 20000.0, 50000.0)    # km^4
WINDOWS_KM = (80.0, 160.0, 320.0)
LEVELS_KM = np.arange(0.0, 6.01, 0.5)
HIGHPASS_SIGMA_KM = sigma_for_cutoff(160.0)
FFT_LAT = 21.5                   # latitude at which the east-west spacing of the FFT grid is taken
HUBER_K, HUBER_STEPS = 1.345, 20
MIN_CELLS, WINDOW_SAMPLE, GLOBAL_SAMPLE = 500, 5_000, 200_000
BASE1, GLOBAL_DC, LOCAL_BP, FULL = ("global slope, band-pass (= Baseline 1)", "global slope, continued",
                                    "local slope, band-pass", "local slope, continued (full)")


def transfer(k, depth_km: float, A: float) -> np.ndarray:
    """Gravity filter at wavenumber k (cycles/km): Gaussian high-pass (half response at 160 km) times downward
    continuation exp(2 pi k d), stabilised by 1 / (1 + A k^4 exp(4 pi k d))."""
    k = np.asarray(k, dtype="float64")
    highpass = -np.expm1(-2 * (np.pi * HIGHPASS_SIGMA_KM * k) ** 2)
    return highpass / (np.exp(-2 * np.pi * k * depth_km) + A * k ** 4 * np.exp(2 * np.pi * k * depth_km))


def continue_downward(grav: np.ndarray, depth_km: np.ndarray, A: float, dx_km: float, dy_km: float,
                      pad: int = 100) -> np.ndarray:
    """Filter the grid at each depth level and blend the levels linearly by each pixel's depth."""
    h, w = grav.shape
    g = np.pad(np.asarray(grav, dtype="float64"), pad, mode="reflect")
    spectrum = np.fft.rfft2(g)
    k = np.hypot(np.fft.fftfreq(g.shape[0], d=dy_km)[:, None], np.fft.rfftfreq(g.shape[1], d=dx_km)[None, :])
    d = np.clip(depth_km, LEVELS_KM[0], LEVELS_KM[-1])
    step = LEVELS_KM[1] - LEVELS_KM[0]
    out = np.zeros((h, w))
    for level in LEVELS_KM:
        weight = np.clip(1 - np.abs(d - level) / step, 0, 1)
        if weight.any():
            out += weight * np.fft.irfft2(spectrum * transfer(k, level, A), s=g.shape)[pad:pad + h, pad:pad + w]
    return out


def huber_fit(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """(intercept, slope) of a Huber regression by iteratively reweighted least squares (scale = MAD / 0.6745)."""
    x, y = np.asarray(x, dtype="float64"), np.asarray(y, dtype="float64")
    w = np.ones_like(x)
    a = b = 0.0
    for step in range(HUBER_STEPS + 1):          # the first pass is ordinary least squares
        mx, my = np.average(x, weights=w), np.average(y, weights=w)
        sxx = np.dot(w, (x - mx) ** 2)
        b = float(np.dot(w, (x - mx) * (y - my)) / sxx) if sxx > 0 else 0.0
        a = float(my - b * mx)
        r = y - a - b * x
        scale = np.median(np.abs(r - np.median(r))) / 0.6745
        if scale == 0:
            break
        w = np.minimum(1.0, HUBER_K * scale / np.maximum(np.abs(r), 1e-12))
    return a, b


def local_slope(x: np.ndarray, resid: np.ndarray, train: np.ndarray, window_km: float, transform) -> np.ndarray:
    """Slope of resid on x over TRAIN cells in square windows stepped by half a side, bilinear between the window
    centres. Windows with fewer than MIN_CELLS train cells take the global slope; negative slopes become 0."""
    rng = np.random.default_rng(0)
    h, w = x.shape

    def slope_of(rows, cols, cap):
        if rows.size > cap:
            pick = rng.choice(rows.size, cap, replace=False)
            rows, cols = rows[pick], cols[pick]
        return max(huber_fit(x[rows, cols], resid[rows, cols])[1], 0.0)

    overall = slope_of(*np.nonzero(train), GLOBAL_SAMPLE)
    side = [max(2, round(window_km / cell_km(transform, axis))) for axis in (0, 1)]
    step = [s // 2 for s in side]
    centres = [np.arange(int(np.ceil((n - 1) / st)) + 1) * st for n, st in zip((h, w), step)]
    coarse = np.full((centres[0].size, centres[1].size), overall)
    for i, r in enumerate(centres[0]):
        r0, r1 = max(r - side[0] // 2, 0), min(r + side[0] // 2, h)
        for j, c in enumerate(centres[1]):
            c0, c1 = max(c - side[1] // 2, 0), min(c + side[1] // 2, w)
            rows, cols = np.nonzero(train[r0:r1, c0:c1])
            if rows.size >= MIN_CELLS:
                coarse[i, j] = slope_of(rows + r0, cols + c0, WINDOW_SAMPLE)
    rr, cc = np.meshgrid(np.arange(h) / step[0], np.arange(w) / step[1], indexing="ij", sparse=False)
    return map_coordinates(coarse, [rr, cc], order=1, mode="nearest")


def continued_gravity(trend: np.ndarray, transform, crop: xr.DataArray, A: float) -> np.ndarray:
    """Downward-continued gravity on the 480 m grid; the continuation depth is -trend (nearest value in the margin)."""
    lats, lons = crop["lat"].values, crop["lon"].values
    rows = (lats - transform.f) / transform.e - 0.5
    cols = (lons - transform.c) / transform.a - 0.5
    depth_km = -map_coordinates(trend, np.meshgrid(rows, cols, indexing="ij"), order=1, mode="nearest") / 1000.0
    dy = abs(lats[1] - lats[0]) * KM_PER_DEG_LAT
    dx = abs(lons[1] - lons[0]) * KM_PER_DEG_LON_EQ * np.cos(np.radians(FFT_LAT))
    out = continue_downward(crop.values, depth_km, A, dx, dy)
    return to_480m_grid(crop.copy(data=out))[0].astype("float64")


def slope_prediction(depth, role, trend, g, window_km: float, transform) -> np.ndarray:
    """trend + a + S(x) * g, with S and the intercept a (median residual) from TRAIN cells."""
    train = role == ROLE_TRAIN
    resid = depth - trend
    slope = local_slope(g, resid, train, window_km, transform)
    a = np.median(resid[train] - slope[train] * g[train])
    return trend + a + slope * g


def full_prediction(depth, role, transform, crop: xr.DataArray, A: float, window_km: float) -> np.ndarray:
    trend = sounding_trend(depth, role, transform)
    g = continued_gravity(trend, transform, crop, A)
    return slope_prediction(depth, role, trend, g, window_km, transform)


def main():
    depth, _, t = load_labels()
    depth = depth.astype("float64")
    g_bp = read("grav_bp_480m.tif")
    with xr.open_dataset(DATA / "raw" / "grav_crop.nc") as ds:
        crop = ds["z"].load()

    # 1) A and window for the full method, on VALIDATION cells of seed 0 only
    role = load_roles(0)
    trend = sounding_trend(depth, role, t)
    val = {}
    for A in A_CHOICES:
        g = continued_gravity(trend, t, crop, A)
        for window in WINDOWS_KM:
            pred = slope_prediction(depth, role, trend, g, window, t)
            val[(A, window)] = evaluate_grid(pred, depth, role, ROLE_VAL)["rmse"]
            print(f"seed 0 validation: A {A:7.0f}, window {window:4.0f} km -> {val[(A, window)]:.1f} m", flush=True)
    A, window = min(val, key=val.get)
    print(f"chosen A = {A:.0f} km^4, window = {window:.0f} km")

    # 2) the four variants on TEST cells, seeds 0-9
    saved = load_runs("spline_baseline")
    ridge = load_runs("context_vs_pointwise")
    assert saved["seeds"] == ALL_SEEDS and ridge["seeds"] == ALL_SEEDS
    runs = {n: [] for n in (BASE1, GLOBAL_DC, LOCAL_BP, FULL)}
    for seed in ALL_SEEDS:
        role = load_roles(seed)
        trend = sounding_trend(depth, role, t)
        g = continued_gravity(trend, t, crop, A)
        preds = {BASE1: add_gravity(depth, role, trend, g_bp)[0], GLOBAL_DC: add_gravity(depth, role, trend, g)[0],
                 LOCAL_BP: slope_prediction(depth, role, trend, g_bp, window, t),
                 FULL: slope_prediction(depth, role, trend, g, window, t)}
        for name, pred in preds.items():
            runs[name].append(evaluate_grid(pred, depth, role, ROLE_TEST))
        ref = saved["runs"]["Baseline 1 (linear k)"][seed]
        assert abs(runs[BASE1][-1]["rmse"] - ref["rmse"]) < 0.05 and runs[BASE1][-1]["n"] == ref["n"], seed
        print(f"seed {seed}: " + ", ".join(f"{n} {r[-1]['rmse']:.0f}" for n, r in runs.items()), flush=True)

    others = {"spline baseline (E24)": saved["runs"]["Baseline 1 (spline f)"], "ridge (all features)": ridge["runs"]["Ridge (all)"]}
    print("\nTEST, seeds 0-9 (mean +/- std)")
    print_table({k: summarize_runs(v) for k, v in {**runs, **others}.items()})
    rmse = {k: np.array([m["rmse"] for m in v]) for k, v in {**runs, **others}.items()}
    claims = {}
    for name, d in (("F1 full < Baseline 1", rmse[BASE1] - rmse[FULL]),
                    ("F2 ridge < full", rmse[FULL] - rmse["ridge (all features)"])):
        claims[name] = {"gain_m": d.round(2).tolist(), "verdict": verdict(d)}
        print(f"{name}: gain {d.mean():+.1f} m (per seed {' '.join(f'{x:+.0f}' for x in d)}), better in "
              f"{(d > 0).sum()}/10 -> {claims[name]['verdict'].upper()}")
    d = rmse["spline baseline (E24)"] - rmse[FULL]
    print(f"full against the spline baseline: gain {d.mean():+.1f} m, better in {(d > 0).sum()}/10")
    save_runs("s6_sandwell", runs, seeds=ALL_SEEDS, claims=claims, chosen={"A_km4": A, "window_km": window},
              validation_rmse_seed0={f"A={a:.0f} window={w:.0f}": v for (a, w), v in val.items()},
              full_minus_spline_gain_m=d.round(2).tolist())
    _plot(rmse, RESULTS.parent / "figures" / "s6_sandwell.png")


def _plot(rmse: dict, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    order = [BASE1, "spline baseline (E24)", GLOBAL_DC, LOCAL_BP, FULL, "ridge (all features)"]
    ink, muted, accent = "#52514e", "#b5b3ac", "#2a78d6"
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    for y, name in enumerate(order):
        colour = accent if name == FULL else ink
        ax.plot(rmse[name], np.full(rmse[name].size, y), "o", ms=4, color=muted, mew=0, zorder=2)
        ax.plot(rmse[name].mean(), y, "D", ms=8, color=colour, mec="white", mew=1.5, zorder=3)
        ax.annotate(f"{rmse[name].mean():.0f}", (rmse[name].mean(), y), xytext=(0, 8), textcoords="offset points",
                    ha="center", fontsize=8, color=ink)
    ax.set_yticks(range(len(order)), order, fontsize=8)
    ax.invert_yaxis()
    ax.set_ylim(len(order) - 0.5, -0.7)
    ax.set_xlim(left=0)
    ax.set_xlabel("test RMSE (m): diamond = mean of seeds 0-9, dots = single seeds")
    ax.grid(axis="x", color="#e6e4dd", lw=0.8, zorder=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    main()
