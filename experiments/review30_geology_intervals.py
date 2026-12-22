"""
Review 30 (post hoc). How certain is the contribution of the inputs? The uncertainty table of the report compares models
(experiments/review16_seed_analysis.py, review11_block_bootstrap.py). Here the same two paired 95% intervals are computed
for the inputs: all inputs against gravity alone (contribution of geology) and against geology alone (contribution of
gravity), for ridge regression and LightGBM, on the development seeds 0-9 and the holdout seeds 10-14.

    other splits       interval of Nadeau & Bengio (2003) for the mean difference in test RMSE over the seeds
    other test areas   blocks of 4 x 4 degrees resampled 2,000 times, RMSE pooled over all test cells

All inputs and ridge on geology: stored predictions (main_preds.npz, holdout_preds.npz). The other models are trained here
with the protocol of experiments/location_features.fit_eval and compared with the RMSE values saved earlier.

    python -m experiments.review30_geology_intervals     # -> results/review30_geology_intervals.json
"""
import json
import time

import lightgbm as lgb
import numpy as np

from experiments.coords_baseline import GRAV_VGG
from experiments.geology_only import GEOLOGY
from experiments.review11_block_bootstrap import N_BOOT, block_keys
from experiments.review16_seed_analysis import compare
from src.dataset import load_cells
from src.evaluate import RESULTS
from src.split import CONFIRM_SEEDS, HOLDOUT_SEEDS, ROLE_TEST, ROLE_TRAIN, ROLE_VAL, SEEDS, load_labels, load_roles
from src.tabular_models import LGB_PARAMS, TRAIN_SAMPLE, VAL_SAMPLE, make_ridge, sample

MODELS = ("ridge", "ridge_gravity", "ridge_geology", "lgbm", "lgbm_gravity", "lgbm_geology")
PAIRS = {"Ridge, all inputs vs gravity": ("ridge", "ridge_gravity"), "Ridge, all inputs vs geology": ("ridge", "ridge_geology"),
         "LightGBM, all inputs vs gravity": ("lgbm", "lgbm_gravity"), "LightGBM, all inputs vs geology": ("lgbm", "lgbm_geology")}
BLOCK = 4


def main():
    t0 = time.time()
    cells = load_cells()
    y, row, col = cells["depth"].astype("float64"), cells["row"], cells["col"]
    X = {k: np.column_stack([cells[f] for f in v]).astype("float32") for k, v in (("gravity", GRAV_VGG), ("geology", GEOLOGY))}
    depth, _, t = load_labels()
    w = depth.shape[1]
    dev, hold = np.load(RESULTS / "main_preds.npz"), np.load(RESULTS / "holdout_preds.npz")
    parts = {"development 0-9": list(SEEDS) + list(CONFIRM_SEEDS), "holdout 10-14": list(HOLDOUT_SEEDS)}
    out = {"block_degrees": BLOCK, "n_boot": N_BOOT}
    for part, seeds in parts.items():
        store = dev if part.startswith("dev") else hold
        rm, sse, n = {m: [] for m in MODELS}, {}, {}
        for seed in seeds:
            role = load_roles(seed)[row, col]
            rng = np.random.default_rng(seed)
            tr = sample(np.flatnonzero(role == ROLE_TRAIN), TRAIN_SAMPLE, rng)
            va = sample(np.flatnonzero(role == ROLE_VAL), VAL_SAMPLE, rng)
            te = np.flatnonzero(role == ROLE_TEST)
            flat = row[te].astype("int64") * w + col[te]
            order = np.argsort(flat)
            sf = store[f"s{seed}_flat"]
            so = np.argsort(sf)
            assert np.array_equal(flat[order], sf[so]), f"seed {seed}: different test cells"
            back = np.empty_like(order)
            back[order] = so                       # position in the stored arrays of every test cell
            p = {m: store[f"s{seed}_{m}"][back].astype("float64") for m in ("ridge", "ridge_geology", "lgbm")}
            p["ridge_gravity"] = make_ridge(0.01).fit(X["gravity"][tr], y[tr]).predict(X["gravity"][te])
            for k in ("gravity", "geology"):
                gbm = lgb.LGBMRegressor(random_state=seed, **LGB_PARAMS)
                gbm.fit(X[k][tr], y[tr], eval_set=[(X[k][va], y[va])], callbacks=[lgb.early_stopping(100, verbose=False)])
                p[f"lgbm_{k}"] = gbm.predict(X[k][te])
            key = block_keys(flat, w, t, BLOCK)
            blocks, inv = np.unique(key, return_inverse=True)
            for m in MODELS:
                e = (p[m] - y[te]) ** 2
                rm[m].append(float(e.mean() ** 0.5))
                s = np.bincount(inv, e)
                for b, val in zip(blocks, s):
                    sse.setdefault(int(b), dict.fromkeys(MODELS, 0.0))[m] += float(val)
            for b, c in zip(blocks, np.bincount(inv)):
                n[int(b)] = n.get(int(b), 0) + int(c)
            print(f"seed {seed}: " + ", ".join(f"{m} {rm[m][-1]:.0f}" for m in MODELS) + f" ({time.time() - t0:.0f} s)", flush=True)
        ids = sorted(sse)
        S, N = np.array([[sse[b][m] for m in MODELS] for b in ids]), np.array([n[b] for b in ids], "float64")
        W = np.random.default_rng(0).multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=N_BOOT).astype("float64")
        rb, ra = np.sqrt((W @ S) / (W @ N)[:, None]), np.sqrt(S.sum(0) / N.sum())
        res = {}
        for name, (a, b) in PAIRS.items():
            ia, ib = MODELS.index(a), MODELS.index(b)
            c = compare(np.array(rm[a]), np.array(rm[b]))
            lo, hi = np.percentile(rb[:, ib] - rb[:, ia], [2.5, 97.5])
            res[name] = {**c, "pooled gain": float(ra[ib] - ra[ia]), "other test areas": [float(lo), float(hi)]}
            print(f"  {part} {name:34s} {c['gain']:6.1f} +/- {c['sd']:5.1f}  {c['wins']}/{c['n']}  other splits "
                  f"[{c['corrected'][0]:.1f}, {c['corrected'][1]:.1f}]  other test areas [{lo:.1f}, {hi:.1f}] (pooled {ra[ib] - ra[ia]:.1f})")
        out[part] = {"rmse": rm, "n_blocks": len(ids), "pairs": res}

    js = lambda f: json.loads((RESULTS / f"{f}.json").read_text())
    vals = lambda runs: np.array([r["rmse"] for r in runs])
    r14, geo, r10 = js("review14_gravity_only")["runs"]["gravity + VGG"], js("geology_only")["runs"], js("review10_holdout_gravity")["seeds"]
    d = {k: np.array(v) for k, v in out["development 0-9"]["rmse"].items()}
    out["max_abs_diff_to_saved_m"] = {
        "ridge_gravity": float(abs(d["ridge_gravity"] - vals(r14["ridge"])).max()),
        "lgbm_gravity": float(abs(d["lgbm_gravity"] - vals(r14["lgbm"])).max()),
        "lgbm_geology": float(abs(d["lgbm_geology"] - vals(geo["lgbm | geology only"])).max()),
        "ridge_geology": float(abs(d["ridge_geology"] - vals(geo["ridge | geology only"])).max()),
        "ridge_gravity, holdout": float(abs(np.array(out["holdout 10-14"]["rmse"]["ridge_gravity"]) - np.array(
            [r10[str(s)]["ridge_grav_vgg"] for s in HOLDOUT_SEEDS])).max())}
    print("largest difference to the RMSE saved earlier (m):", {k: round(v, 3) for k, v in out["max_abs_diff_to_saved_m"].items()})
    (RESULTS / "review30_geology_intervals.json").write_text(json.dumps(out, indent=1))
    print("saved results/review30_geology_intervals.json")


if __name__ == "__main__":
    main()
