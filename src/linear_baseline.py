"""
Baseline 1: the classical linear gravity-depth method (simplified Smith & Sandwell 1997).

    depth  =  regional depth  +  a + k * g_bp
                                 (15-160 km band-pass gravity, fitted on train cells)

Two ways to get the regional (long-wavelength) depth, both using TRAIN cells only:

* "sounding trend": train depths averaged in ~4.8 km blocks and spread with a normalised Gaussian filter
  (sigma 30 km = half response at 160 km); wider filters (60/120/240 km) fill held-out tiles.
  This is what Smith & Sandwell do, but it needs soundings nearby - inside 2-degree test tiles it fails.

* "physical trend": depth from plate cooling and sediment loading, which needs no soundings:
      d_phys = c0 + c1 * GDH1(age) + c2 * sediment_thickness
  GDH1 is the age-depth curve of Stein & Stein (1992); c0..c2 are fitted on train cells. A sounding
  correction then pulls d_phys towards nearby train depths: the smoothed train residual is divided by
  (smoothed train count + SHRINK), so it fades to zero far from soundings. Cells without crustal age
  (continental margin) or sediment fall back to the sounding trend.

Result (seed 0 validation; test only reported afterwards): the physical trend does NOT help here and the
official Baseline 1 is "sounding trend + k * g_bp". Validation RMSE: sounding 666 m vs physical 711 m
(best correction strength); this is the reason for the choice. Crust in the whole area is 46-194 Ma, but
labelled cells are 90-194 Ma (99% older than 99 Ma); there GDH1 varies only 5451-5640 m (~190 m), while
observed depth spans 0-5900 m because of the continental margin. (Over 46-194 Ma GDH1 would span
4963-5640 m.) The fitted age coefficient has the wrong sign, so age acts as a proxy for margin position.

    python -m src.linear_baseline        # needs data/grav_bp_480m.tif (python -m src.features)
"""
import numpy as np
import rasterio
from scipy.ndimage import map_coordinates

from src.evaluate import evaluate_grid, print_table, save_runs, summarize_runs
from src.features import gaussian_lowpass_km, sigma_for_cutoff
from src.split import DATA, ROLE_TEST, ROLE_TRAIN, ROLE_VAL, SEEDS, load_labels, load_roles

BLOCK = 10                      # 480 m cells per coarse block for the smoothing
TREND_CUTOFF_KM = 160.0         # long-wavelength limit, matches the band-pass
FALLBACK_SIGMAS_KM = (60.0, 120.0, 240.0)
MIN_WEIGHT = 5.0                # smoothed count of train cells needed to trust a sounding-trend estimate
SHRINK_CHOICES = (1.0, 10.0, 100.0, 1000.0, np.inf)   # sounding-correction strength, picked on validation


# ------------------------------------------------------------------ smoothing helpers
def _coarse_sums(values, mask, transform):
    h, w = values.shape
    H, W = -(-h // BLOCK), -(-w // BLOCK)
    pad = ((0, H * BLOCK - h), (0, W * BLOCK - w))
    s = np.pad(np.where(mask, values, 0.0), pad).reshape(H, BLOCK, W, BLOCK).sum(axis=(1, 3))
    n = np.pad(mask.astype("float64"), pad).reshape(H, BLOCK, W, BLOCK).sum(axis=(1, 3))
    lats = transform.f + transform.e * BLOCK * (np.arange(H) + 0.5)
    return s, n, lats, abs(transform.e) * BLOCK, transform.a * BLOCK


def _to_fine(coarse, shape):
    h, w = shape
    rr = (np.arange(h) + 0.5) / BLOCK - 0.5
    cc = (np.arange(w) + 0.5) / BLOCK - 0.5
    R, C = np.meshgrid(rr, cc, indexing="ij")
    return map_coordinates(coarse, [R, C], order=1, mode="nearest")


def sounding_trend(depth, role, transform):
    """Smooth depth surface built only from cells with role == train."""
    train = role == ROLE_TRAIN
    s, n, lats, dlat, dlon = _coarse_sums(depth, train, transform)
    trend = np.full(s.shape, np.nan)
    for sigma in (sigma_for_cutoff(TREND_CUTOFF_KM),) + FALLBACK_SIGMAS_KM:
        num = gaussian_lowpass_km(s.copy(), sigma, lats, dlat, dlon, mode="constant")
        den = gaussian_lowpass_km(n.copy(), sigma, lats, dlat, dlon, mode="constant")
        fill = np.isnan(trend) & (den >= MIN_WEIGHT)
        trend[fill] = num[fill] / den[fill]
    trend[np.isnan(trend)] = depth[train].mean()
    return _to_fine(trend, depth.shape)


def sounding_correction(residual, mask, transform, shrink):
    """Smoothed residual of train cells, shrunk towards 0 where there are few of them."""
    if np.isinf(shrink):
        return np.zeros(residual.shape)
    s, n, lats, dlat, dlon = _coarse_sums(residual, mask, transform)
    sigma = sigma_for_cutoff(TREND_CUTOFF_KM)
    num = gaussian_lowpass_km(s, sigma, lats, dlat, dlon, mode="constant")
    den = gaussian_lowpass_km(n, sigma, lats, dlat, dlon, mode="constant")
    return _to_fine(num / (den + shrink), residual.shape)


# ------------------------------------------------------------------ physical trend
def gdh1(age_ma):
    """Seafloor depth (m, positive down) vs crustal age, Stein & Stein (1992)."""
    age = np.asarray(age_ma, dtype="float64")
    return np.where(age < 20, 2600 + 365 * np.sqrt(np.clip(age, 0, None)),
                    5651 - 2473 * np.exp(-0.0278 * age))


def physical_trend(depth, role, age, sed):
    """c0 + c1 * GDH1(age) + c2 * sediment, fitted on train cells; NaN where age or sediment is missing."""
    ok = np.isfinite(age) & np.isfinite(sed)
    fit = (role == ROLE_TRAIN) & ok
    X = np.column_stack([np.ones(fit.sum()), -gdh1(age[fit]), sed[fit] / 1000.0])
    coef, *_ = np.linalg.lstsq(X, depth[fit], rcond=None)
    out = np.full(depth.shape, np.nan)
    out[ok] = coef[0] - coef[1] * gdh1(age[ok]) + coef[2] * sed[ok] / 1000.0
    return out, coef


def regional_physical(depth, role, transform, age, sed, shrink, fallback):
    phys, coef = physical_trend(depth, role, age, sed)
    ok = np.isfinite(phys)
    train_ok = (role == ROLE_TRAIN) & ok
    corr = sounding_correction(np.where(ok, depth - phys, 0.0), train_ok, transform, shrink)
    return np.where(ok, phys + corr, fallback), coef


# ------------------------------------------------------------------ gravity term
def add_gravity(depth, role, regional, g_bp):
    train = role == ROLE_TRAIN
    X = np.column_stack([np.ones(train.sum()), g_bp[train]])
    coef, *_ = np.linalg.lstsq(X, depth[train] - regional[train], rcond=None)
    return regional + coef[0] + coef[1] * g_bp, coef


def fit_predict(depth, role, transform, g_bp, age=None, sed=None, shrink=np.inf):
    """Prediction grids for one split. Physical variants only if age and sediment grids are given."""
    trend = sounding_trend(depth, role, transform)
    preds = {"sounding trend only": trend}
    preds["sounding trend + k * g_bp"], preds["k (sounding)"] = add_gravity(depth, role, trend, g_bp)
    if age is not None:
        reg, preds["physical coef"] = regional_physical(depth, role, transform, age, sed, shrink, trend)
        preds["physical trend only"] = reg
        preds["physical trend + k * g_bp"], preds["k (physical)"] = add_gravity(depth, role, reg, g_bp)
    return preds


def read(name):
    with rasterio.open(DATA / name) as src:
        return src.read(1).astype("float64")


if __name__ == "__main__":
    depth, _, transform = load_labels()
    depth = depth.astype("float64")
    g_bp, age, sed = read("grav_bp_480m.tif"), read("age_480m.tif"), read("sed_480m.tif")

    # 1) pick the sounding-correction strength on VALIDATION cells of seed 0 only
    role = load_roles(0)
    val_rmse = {}
    for shrink in SHRINK_CHOICES:
        p = fit_predict(depth, role, transform, g_bp, age, sed, shrink)
        val_rmse[shrink] = evaluate_grid(p["physical trend + k * g_bp"], depth, role, ROLE_VAL)["rmse"]
        print(f"shrink {shrink:>6}: validation RMSE {val_rmse[shrink]:.1f} m")
    best = min(val_rmse, key=val_rmse.get)
    print(f"chosen shrink = {best}")

    p = fit_predict(depth, role, transform, g_bp, age, sed, best)
    print("physical trend coef [c0, c1, c2 per km sediment]:", np.round(p["physical coef"], 2).tolist(),
          " k (physical):", np.round(p["k (physical)"], 2).tolist())
    names = ["sounding trend only", "sounding trend + k * g_bp", "physical trend only", "physical trend + k * g_bp"]
    print("\nseed 0, validation cells")
    val_table = {n: evaluate_grid(p[n], depth, role, ROLE_VAL) for n in names}
    print_table(val_table)
    coefs = {"physical coef [c0, c1, c2]": np.asarray(p["physical coef"]).tolist(),
             "k (physical)": np.asarray(p["k (physical)"]).tolist(), "k (sounding)": np.asarray(p["k (sounding)"]).tolist()}

    # 2) the chosen setup on TEST cells, all seeds
    runs = {n: [] for n in names}
    for s in SEEDS:
        role = load_roles(s)
        p = fit_predict(depth, role, transform, g_bp, age, sed, best)
        for n in names:
            runs[n].append(evaluate_grid(p[n], depth, role, ROLE_TEST))
    print(f"\ntest cells, seeds {SEEDS[0]}-{SEEDS[-1]} (mean +/- std)")
    print_table({n: summarize_runs(r) for n, r in runs.items()})
    diff = [a["rmse"] - b["rmse"] for a, b in zip(runs["physical trend + k * g_bp"], runs["sounding trend + k * g_bp"])]
    print("paired RMSE difference physical - sounding, per seed:", np.round(diff, 1).tolist())
    save_runs("linear_baseline", runs, seeds=list(SEEDS), chosen_shrink=str(best),
              validation_rmse_by_shrink={str(k): v for k, v in val_rmse.items()}, seed0_validation=val_table,
              seed0_coefficients=coefs, physical_minus_sounding_test=[float(x) for x in diff])
