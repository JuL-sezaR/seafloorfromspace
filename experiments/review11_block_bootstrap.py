"""
Review 11 (post hoc). The tile bootstrap (E31, holdout) resamples 2 x 2 degree test tiles, which ignores that
neighbouring tiles are similar. Here the resampling unit is a larger block of B x B degrees (B = 2, 4, 6), so
neighbouring tiles are drawn together. Same statistic as before: pooled RMSE of model a minus model b over all
test cells of the resampled blocks, 2,000 resamples, 95% percentile interval. B = 2 reproduces the old intervals.

Development seeds 0-9 use results/main_preds.npz + results/context_vs_pointwise_preds.npz (as bootstrap_tiles.py);
holdout seeds 10-14 use results/holdout_preds.npz. No model is retrained.

    python -m experiments.review11_block_bootstrap   # -> results/review11_block_bootstrap.json
"""
import json

import numpy as np

from experiments.bootstrap_tiles import load_all
from src.evaluate import RESULTS
from src.split import HOLDOUT_SEEDS, load_labels

PAIRS = [("ridge", "linear"), ("pointwise", "ridge"), ("unet", "ridge"), ("unet", "pointwise"), ("lgbm", "ridge")]
MODELS = sorted({m for p in PAIRS for m in p})
BLOCKS = (2, 4, 6)
N_BOOT = 2000


def block_keys(flat, w, t, deg):
    r, c = np.divmod(flat, w)
    lon, lat = t.c + t.a * (c + 0.5), t.f + t.e * (r + 0.5)
    return (np.floor(lon / deg) * deg).astype(int) * 1000 + (np.floor(lat / deg) * deg).astype(int)


def table(preds, depth, w, t, deg):
    keys, sse, n = [], [], []
    for p in preds.values():
        truth = depth.ravel()[p["flat"]].astype("float64")
        k = block_keys(p["flat"], w, t, deg)
        for b in np.unique(k):
            s = k == b
            keys.append(b)
            n.append(s.sum())
            sse.append([((p[m][s].astype("float64") - truth[s]) ** 2).sum() for m in MODELS])
    keys, sse, n = np.array(keys), np.array(sse), np.array(n, dtype="float64")
    u = np.unique(keys)
    idx = np.searchsorted(u, keys)
    S, N = np.zeros((len(u), len(MODELS))), np.zeros(len(u))
    np.add.at(S, idx, sse)
    np.add.at(N, idx, n)
    return S, N


def boot(S, N):
    T = len(N)
    W = np.random.default_rng(0).multinomial(T, np.full(T, 1 / T), size=N_BOOT).astype("float64")
    rb = np.sqrt((W @ S) / (W @ N)[:, None])
    ra = np.sqrt(S.sum(0) / N.sum())
    out = {}
    for a, b in PAIRS:
        ia, ib = MODELS.index(a), MODELS.index(b)
        db = rb[:, ia] - rb[:, ib]
        lo, hi = np.percentile(db, [2.5, 97.5])
        out[f"{a} - {b}"] = {"diff": float(ra[ia] - ra[ib]), "lo": float(lo), "hi": float(hi),
                             "excludes_zero": bool(hi < 0 or lo > 0)}
    return out


def holdout_preds():
    a = np.load(RESULTS / "holdout_preds.npz")
    return {s: {"flat": a[f"s{s}_flat"], **{m: a[f"s{s}_{m}"] for m in MODELS}} for s in HOLDOUT_SEEDS}


def main():
    depth, _, t = load_labels()
    w = depth.shape[1]
    sets = {"development 0-9": load_all(), "holdout 10-14": holdout_preds()}
    out = {}
    for name, preds in sets.items():
        out[name] = {}
        for deg in BLOCKS:
            S, N = table(preds, depth, w, t, deg)
            res = boot(S, N)
            out[name][f"{deg}deg"] = {"n_blocks": int(len(N)), "pairs": res}
            print(f"{name}, {deg} deg blocks ({len(N)}):  " + ";  ".join(
                f"{k} {v['diff']:+.1f} [{v['lo']:+.1f}, {v['hi']:+.1f}]" for k, v in res.items()))
    (RESULTS / "review11_block_bootstrap.json").write_text(json.dumps(out, indent=1))
    print("saved results/review11_block_bootstrap.json")


if __name__ == "__main__":
    main()
