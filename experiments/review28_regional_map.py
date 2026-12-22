"""
Review 28 (post hoc, 22 Dec 2026). Why does a regional map from the cooling curve and sediment not improve the classical method?

src/linear_baseline.py builds T = c0 + c1 * curve(age) + c2 * sediment (curve of Stein and Stein 1992, coefficients fitted on training
cells), corrects it towards nearby ships and falls back to the ship map where age or sediment is missing: 697 m against 653 m with the
ship map (seeds 0-4). Ridge regression on sediment, age and distance to the coast, used as T, gives 603 m (seeds 0-9, review26). This
script changes one step at a time between the two. Formula, gravity term and training cells are those of the classical method.

    ship        T from training depths (the simplified classical method, S&S*)
    A curve     c0 + c1 * curve(age) + c2 * sediment, ship correction, ship map where age or sediment is missing  (as in linear_baseline)
    B           A without the ship correction
    C           B with age itself instead of the curve
    D           C with distance to the coast as a third term
    E           D, but cells without age or sediment get the median and a flag instead of the ship map (= geology-only ridge regression)
    A2, C2, D2, E2   the same maps as A, C, D and E with the ship correction of A

All steps work on lists of labelled cells, so one seed takes a few seconds. Checks: "ship" must equal the stored classical method and A
the stored run "physical trend + k * g_bp" (seeds 0-4).

Result: age and its curve give the same error (A 672 m, C2 673 m), so the curve is not the reason. The distance to the coast makes the
largest difference (D2 571 m), then the cells without age (E2 511 m, better than the ship map in 8 of 10 seeds). The second part
("coast") shows when this distance matters: ridge regression on sediment and age with and without it, with and without the long
wavelengths of gravity.

    TMP26=<folder of review26b_why_together prepare> python -m experiments.review28_regional_map          # about 75 s
    TMP26=<same folder> python -m experiments.review28_regional_map coast                                 # about 60 s
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

from src.evaluate import RESULTS
from src.features import gaussian_lowpass_km, sigma_for_cutoff
from src.linear_baseline import BLOCK, FALLBACK_SIGMAS_KM, MIN_WEIGHT, TREND_CUTOFF_KM, gdh1
from src.split import ROLE_TEST, ROLE_TRAIN, load_labels, load_roles

TMP = Path(os.environ["TMP26"])
SHRINK = 1.0                                                                  # chosen on validation cells of seed 0 in linear_baseline


def main():
    v = {k: np.load(TMP / f"{k}.npy").astype("float64") for k in ("y", "age", "sed", "dist_coast", "grav_bp")}
    row, col = np.load(TMP / "row.npy"), np.load(TMP / "col.npy")
    depth, _, t = load_labels()
    h, w = depth.shape
    del depth
    H, W = -(-h // BLOCK), -(-w // BLOCK)
    block = (row // BLOCK) * W + col // BLOCK
    lats, dlat, dlon = t.f + t.e * BLOCK * (np.arange(H) + 0.5), abs(t.e) * BLOCK, t.a * BLOCK
    at = np.vstack([(row + 0.5) / BLOCK - 0.5, (col + 0.5) / BLOCK - 0.5])
    y, g = v["y"], v["grav_bp"]
    smooth = lambda a, s: gaussian_lowpass_km(a.copy(), s, lats, dlat, dlon, mode="constant")
    sums = lambda val, m: (np.bincount(block[m], val[m], H * W).reshape(H, W), np.bincount(block[m], minlength=H * W).astype(float).reshape(H, W))
    fine = lambda c: map_coordinates(c, at, order=1, mode="nearest")

    def ship_map(tr):
        s, n = sums(y, tr)
        out = np.full((H, W), np.nan)
        for sigma in (sigma_for_cutoff(TREND_CUTOFF_KM),) + FALLBACK_SIGMAS_KM:
            num, den = smooth(s, sigma), smooth(n, sigma)
            fill = np.isnan(out) & (den >= MIN_WEIGHT)
            out[fill] = num[fill] / den[fill]
        out[np.isnan(out)] = y[tr].mean()
        return fine(out)

    def corrected(m, tr, ok):
        s, n = sums(np.where(ok, y - m, 0.0), tr & ok)
        sigma = sigma_for_cutoff(TREND_CUTOFF_KM)
        return m + fine(smooth(s, sigma) / (smooth(n, sigma) + SHRINK))

    def linear(terms, tr):
        X = np.column_stack([np.ones(y.size)] + terms)
        return X @ np.linalg.lstsq(X[tr], y[tr], rcond=None)[0]

    ok = np.isfinite(v["age"]) & np.isfinite(v["sed"])
    age0, sed0 = np.where(ok, v["age"], 0.0), np.where(ok, v["sed"], 0.0) / 1000
    curve, coast = gdh1(age0) / 1000, v["dist_coast"] / 1000
    res, coef = {}, []
    for seed in range(10):
        role = load_roles(seed)[row, col]
        tr, te = role == ROLE_TRAIN, role == ROLE_TEST
        ship = ship_map(tr)
        fit = tr & ok
        maps = {"ship": ship}
        for name, terms in (("B", [curve, sed0]), ("C", [age0 / 100, sed0]), ("D", [age0 / 100, sed0, coast])):
            m = linear(terms, fit)
            maps[name] = np.where(ok, m, ship)
            maps[{"B": "A", "C": "C2", "D": "D2"}[name]] = np.where(ok, corrected(m, tr, ok), ship)
        ma, ms = np.nanmedian(v["age"][tr]), np.nanmedian(v["sed"][tr])
        na, ns = ~np.isfinite(v["age"]), ~np.isfinite(v["sed"])
        m = linear([np.where(na, ma, v["age"]) / 100, np.where(ns, ms, v["sed"]) / 1000, coast, na.astype(float), ns.astype(float)], tr)
        maps["E"], maps["E2"] = m, corrected(m, tr, np.ones(y.size, bool))
        for name, m in maps.items():
            A = np.column_stack([np.ones(int(tr.sum())), g[tr]])
            c = np.linalg.lstsq(A, y[tr] - m[tr], rcond=None)[0]
            e = m[te] + c[0] + c[1] * g[te] - y[te]
            r = res.setdefault(name, {"all": [], "with age": [], "without age": []})
            r["all"].append(float(np.sqrt(np.mean(e ** 2))))
            for key, s in (("with age", ok[te]), ("without age", ~ok[te])):
                r[key].append(float(np.sqrt(np.mean(e[s] ** 2))) if s.sum() > 100 else None)
        coef.append({"share of test cells without age or sediment": float((~ok[te]).mean())})
        print(seed, {k: round(x["all"][-1]) for k, x in res.items()}, flush=True)
    print("\nmap   seeds 0-4   seeds 0-9   wins against ship (0-9)")
    s0 = np.array(res["ship"]["all"])
    for k, x in res.items():
        a = np.array(x["all"])
        print(f"{k:5s} {a[:5].mean():8.1f} {a.mean():11.1f} {int((a < s0).sum()):8d}")
    (RESULTS / "review28_regional_map.json").write_text(json.dumps({"rmse": res, "info": coef}, indent=1))


def coast():
    from experiments.review26b_why_together import GEO, fit, load, rmse
    from src.tabular_models import TRAIN_SAMPLE, sample
    V = load()
    y, row, col = np.asarray(V["y"], dtype="float64"), np.asarray(V["row"]), np.asarray(V["col"])
    sets = {"sediment, age": ["sed", "age"], "sediment, age, distance": GEO, "sediment, age, long gravity": ["sed", "age", "long"],
            "sediment, age, distance, long gravity": GEO + ["long"]}
    out = {k: [] for k in sets}
    for seed in range(10):
        role = load_roles(seed)[row, col]
        tr = sample(np.flatnonzero(role == ROLE_TRAIN), TRAIN_SAMPLE, np.random.default_rng(seed))
        te = np.flatnonzero(role == ROLE_TEST)
        for k, f in sets.items():
            out[k].append(rmse(fit(V, f, tr, te, y) - y[te]))
    for k, x in out.items():
        print(f"{k:40s} {np.mean(x):6.0f} +/- {np.std(x, ddof=1):4.0f} m")
    (RESULTS / "review28b_distance_to_coast.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    coast() if sys.argv[1:] == ["coast"] else main()
