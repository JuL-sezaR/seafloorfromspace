"""
Location effect or memorisation? (experiment log E19; plan in docs/report_notes.md 7.17, committed before
this ran). Replaces the planned SatCLIP test: SatCLIP's spherical-harmonic encoders (L=10/40) are far too
coarse for a 2,500 km region, so we build location features ourselves at controlled scales.

Location features: local km coordinates x (east), y (north) turned into sin/cos at wavelengths
    coarse: 2000, 1000 km (+ raw lat, lon)    -> can only encode a regional trend
    medium: 400, 200 km
    fine:   50, 20 km                           -> can single out individual places (memorisation)
Each set is ADDED to the 12 standard features. Ridge and LightGBM, same protocol as src.tabular_models.
Block split: frozen tiles, seeds 0-9. Random cell split: seeds 0-4 (LightGBM runs to the tree cap there).

    python -m experiments.location_features     # -> results/location_features.json
"""
import time

import lightgbm as lgb
import numpy as np

from src.dataset import FEATURES, load_cells
from src.evaluate import metrics, print_table, save_runs, summarize_runs
from src.split import (CONFIRM_SEEDS, ROLE_TEST, ROLE_TRAIN, ROLE_VAL, SEEDS, load_roles, random_roles)
from src.tabular_models import LGB_PARAMS, TRAIN_SAMPLE, VAL_SAMPLE, make_ridge, sample

SCALES = {"coarse": [2000, 1000], "medium": [400, 200], "fine": [50, 20]}
RIDGE_ALPHA = 0.01


def location_features(lon, lat, scale):
    x = (lon + 19.5) * 111.32 * np.cos(np.radians(21.5))
    y = (lat - 21.5) * 110.57
    cols = []
    if scale == "coarse":
        cols += [lon, lat]
    for lam in SCALES[scale]:
        for v in (x, y):
            cols += [np.sin(2 * np.pi * v / lam), np.cos(2 * np.pi * v / lam)]
    return np.column_stack(cols).astype("float32")


def fit_eval(X, y, role, seed):
    rng = np.random.default_rng(seed)
    tr = sample(np.flatnonzero(role == ROLE_TRAIN), TRAIN_SAMPLE, rng)
    va = sample(np.flatnonzero(role == ROLE_VAL), VAL_SAMPLE, rng)
    te = np.flatnonzero(role == ROLE_TEST)
    out = {"ridge": metrics(y[te], make_ridge(RIDGE_ALPHA).fit(X[tr], y[tr]).predict(X[te]))}
    gbm = lgb.LGBMRegressor(random_state=seed, **LGB_PARAMS)
    gbm.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], callbacks=[lgb.early_stopping(100, verbose=False)])
    out["lgbm"] = metrics(y[te], gbm.predict(X[te]))
    return out


def verdict(d, better_is_negative=True):
    wins = int(((d < 0) if better_is_negative else (d >= 0)).sum())
    mean_ok = (-d.mean() if better_is_negative else d.mean()) > d.std(ddof=1)
    if wins == d.size:
        return "confirmed"
    if wins >= d.size - (2 if d.size >= 10 else 1) and mean_ok:
        return "supported"
    return "not confirmed"


def main():
    cells = load_cells()
    row, col = cells["row"], cells["col"]
    y = cells["depth"].astype("float64")
    base = np.column_stack([cells[f] for f in FEATURES]).astype("float32")
    sets = {"base": base}
    for s in SCALES:
        sets[s] = np.hstack([base, location_features(cells["lon"], cells["lat"], s)])

    plan = {"block": (list(SEEDS) + list(CONFIRM_SEEDS), load_roles),
            "random": (list(SEEDS), random_roles)}
    runs = {}  # (split, set, model) -> list of metrics
    for split, (seeds, roles_fn) in plan.items():
        for seed in seeds:
            t0 = time.time()
            role = roles_fn(seed)[row, col]
            for name, X in sets.items():
                for model, m in fit_eval(X, y, role, seed).items():
                    runs.setdefault((split, name, model), []).append(m)
            print(f"{split} seed {seed}: " + ", ".join(
                f"{n}/{mdl} {runs[(split, n, mdl)][-1]['rmse']:.0f}" for n in sets for mdl in ("ridge", "lgbm"))
                + f" ({time.time() - t0:.0f} s)", flush=True)

    for split in plan:
        print(f"\nTEST, {split} split")
        print_table({f"{n} | {m}": summarize_runs(runs[(split, n, m)]) for n in sets for m in ("ridge", "lgbm")})

    def diff(split, name, model):
        return np.array([a["rmse"] - b["rmse"] for a, b in zip(runs[(split, name, model)],
                                                                runs[(split, "base", model)])])

    print("\npaired change in RMSE when adding location features (negative = helps):")
    for split in plan:
        for model in ("ridge", "lgbm"):
            for name in SCALES:
                d = diff(split, name, model)
                print(f"  {split:6s} {model:5s} + {name:6s}: {d.mean():+7.1f} m (helps in {(d < 0).sum()}/{d.size})")

    claims = {
        "L1 random split: fine location helps LightGBM": verdict(diff("random", "fine", "lgbm")),
        "L2 block split: fine location does NOT help LightGBM": verdict(diff("block", "fine", "lgbm"),
                                                                        better_is_negative=False),
        "L3 block split: coarse location helps ridge": verdict(diff("block", "coarse", "ridge")),
        "L3 block split: coarse location helps LightGBM": verdict(diff("block", "coarse", "lgbm")),
    }
    print("\nPre-registered claims:")
    for k, v in claims.items():
        print(f"  {k}: {v.upper()}")
    save_runs("location_features", {"|".join(k): v for k, v in runs.items()}, claims=claims, scales_km=SCALES)


if __name__ == "__main__":
    main()
