"""
S4. Sparse-sounding hybrid. Given a held-out tile, how many ship soundings INSIDE it does it take to correct a
gravity model? K labelled test cells are revealed per tile (pattern "scatter": random cells, an optimistic bound;
pattern "track": K consecutive cells along one east-west row), a zero-mean RBF Gaussian process is fitted to the
residuals (truth - base) at those cells, and base + GP is scored on the cells that were NOT revealed.
Bases: ridge and Baseline 1. The GP length scale and noise ratio are chosen on VALIDATION tiles (K = 100) per seed,
base and pattern. Plan: docs/experiments_s.md (committed before running).

Caveat: the revealed soundings come from test tiles. This is a different task (sparse in-tile data); it is never used
to choose or tune a model for the main comparison.

    python -m experiments.s4_sparse_soundings     # -> results/s4_sparse_soundings.json, figures/s4_sparse_soundings.png
"""
from functools import lru_cache

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from experiments.s2_label_efficiency import tile_grid
from experiments.s3_coherence import cell_km
from experiments.s_common import ALL_SEEDS, verdict
from src.dataset import load_cells
from src.evaluate import RESULTS, metrics, print_table, save_runs, summarize_runs
from src.split import ROLE_TEST, ROLE_VAL, load_labels, load_roles

KS = (0, 10, 30, 100, 300, 1000)
PATTERNS = ("scatter", "track")
BASES = ("ridge", "baseline1")
LABEL = {"ridge": "Ridge", "baseline1": "Baseline 1"}
LENGTHS_KM = (5, 10, 20, 40, 80)
NOISE_RATIOS = (0.01, 0.1, 1.0)
TUNE_K = 100
BINS_KM = (0.0, 2.0, 5.0, 10.0, 25.0, np.inf)
CHUNK = 20_000          # queries per block, bounds the cross-covariance matrix
JITTER = 1e-6           # relative; keeps the Cholesky factor defined for duplicate or near-duplicate cells
PATTERN_ID = {"scatter": 0, "track": 1}


def gp_correct(xy_km: np.ndarray, resid: np.ndarray, query_km: np.ndarray, length_km: float,
               noise_ratio: float) -> np.ndarray:
    """Posterior mean of a zero-mean RBF Gaussian process fitted to resid at xy_km, evaluated at query_km. Signal
    variance = var(resid), noise variance = noise_ratio * var(resid) (+ a small jitter). Zeros if nothing is revealed."""
    query_km = np.asarray(query_km, dtype="float64")
    out = np.zeros(len(query_km))
    if len(xy_km) == 0:
        return out
    xy_km, resid = np.asarray(xy_km, dtype="float64"), np.asarray(resid, dtype="float64")
    var = float(np.var(resid)) or 1.0
    gram = var * np.exp(-cdist(xy_km, xy_km, "sqeuclidean") / (2 * length_km ** 2))
    gram[np.diag_indices_from(gram)] += var * (noise_ratio + JITTER)
    alpha = cho_solve(cho_factor(gram, lower=True), resid)
    for i in range(0, len(query_km), CHUNK):
        cross = var * np.exp(-cdist(query_km[i:i + CHUNK], xy_km, "sqeuclidean") / (2 * length_km ** 2))
        out[i:i + CHUNK] = cross @ alpha
    return out


def reveal_scatter(n_cells: int, k: int, rng: np.random.Generator) -> np.ndarray:
    """Indices of min(k, n_cells // 2) cells drawn without replacement."""
    m = min(k, n_cells // 2)
    return rng.choice(n_cells, m, replace=False) if m > 0 else np.empty(0, dtype=int)


def reveal_track(rows: np.ndarray, cols: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """Indices of k consecutive labelled cells along one row (a random run of length >= k, otherwise the longest)."""
    if k <= 0 or len(rows) == 0:
        return np.empty(0, dtype=int)
    order = np.lexsort((cols, rows))
    r, c = rows[order], cols[order]
    breaks = np.flatnonzero((np.diff(r) != 0) | (np.diff(c) != 1)) + 1
    starts, ends = np.concatenate(([0], breaks)), np.concatenate((breaks, [len(r)]))
    lens = ends - starts
    long_enough = np.flatnonzero(lens >= k)
    if long_enough.size:
        run = int(rng.choice(long_enough))
        start, take = starts[run] + int(rng.integers(0, lens[run] - k + 1)), k
    else:
        run = int(np.argmax(lens))
        start, take = starts[run], int(lens[run])
    return order[start:start + take]


# ------------------------------------------------------------------------------------------ evaluation
@lru_cache(maxsize=1)
def _ctx():
    from src.linear_baseline import read
    depth, _, transform = load_labels()
    return {"cells": load_cells(), "depth": depth.astype("float32"), "transform": transform,
            "g_bp": read("grav_bp_480m.tif"), "tiles": tile_grid(transform, depth.shape),
            "dx": cell_km(transform, 1), "dy": cell_km(transform, 0)}


@lru_cache(maxsize=2)
def _bases_for(seed):
    import src.cnn as cnn
    from src.linear_baseline import fit_predict
    c = _ctx()
    role = load_roles(seed)
    ridge = cnn.ridge_grid(c["cells"], role[c["cells"]["row"], c["cells"]["col"]], seed, c["depth"].shape)
    base1 = fit_predict(c["depth"].astype("float64"), role, c["transform"], c["g_bp"])["sounding trend + k * g_bp"]
    return role, {"ridge": ridge, "baseline1": base1.astype("float32")}


def evaluate_seed(seed: int, ks: tuple, patterns: tuple, params: dict, bases: tuple = BASES,
                  which: str = "test") -> dict:
    """{(base, pattern, k): {"metrics", "base_metrics", "n_revealed", "by_distance"}} on the `which` ("test" or "val")
    cells of one seed. Scoring excludes the revealed cells; base_metrics scores the uncorrected base on the same cells.
    params[(base, pattern)] = (length_km, noise_ratio)."""
    c = _ctx()
    role, grids = _bases_for(seed)
    rr, cc = np.nonzero(role == (ROLE_TEST if which == "test" else ROLE_VAL))
    tile_of = c["tiles"][rr, cc]
    truth = c["depth"][rr, cc].astype("float64")
    xy = np.column_stack([cc * c["dx"], rr * c["dy"]])
    tile_idx = {t: np.flatnonzero(tile_of == t) for t in np.unique(tile_of)}
    out = {}
    for base in bases:
        pred0 = grids[base][rr, cc].astype("float64")
        resid = truth - pred0
        for pattern in patterns:
            length, noise = params.get((base, pattern), (20.0, 0.1))
            for k in ks:
                t_s, p_s, b_s, d_s, n_rev = [], [], [], [], 0
                for t, idx in tile_idx.items():
                    rng = np.random.default_rng([seed, int(t), k, PATTERN_ID[pattern]])
                    if k == 0:
                        rev = np.empty(0, dtype=int)
                    elif pattern == "scatter":
                        rev = reveal_scatter(len(idx), k, rng)
                    else:
                        rev = reveal_track(rr[idx], cc[idx], k, rng)
                    keep = np.ones(len(idx), dtype=bool)
                    keep[rev] = False
                    gi, ki = idx[rev], idx[keep]
                    p_s.append(pred0[ki] + gp_correct(xy[gi], resid[gi], xy[ki], length, noise))
                    t_s.append(truth[ki])
                    b_s.append(pred0[ki])
                    if rev.size:
                        d_s.append(cKDTree(xy[gi]).query(xy[ki])[0])
                    n_rev += rev.size
                t_s, p_s, b_s = np.concatenate(t_s), np.concatenate(p_s), np.concatenate(b_s)
                by_dist = []
                if d_s:
                    d_s = np.concatenate(d_s)
                    for lo, hi in zip(BINS_KM[:-1], BINS_KM[1:]):
                        sel = (d_s >= lo) & (d_s < hi)
                        by_dist.append([float(((p_s[sel] - t_s[sel]) ** 2).sum()), int(sel.sum())])
                out[(base, pattern, k)] = {"metrics": metrics(t_s, p_s), "base_metrics": metrics(t_s, b_s),
                                           "n_revealed": int(n_rev), "by_distance": by_dist}
    return out


def choose_params(seed: int) -> dict:
    """(length_km, noise_ratio) per (base, pattern): lowest VALIDATION RMSE at K = TUNE_K for this seed."""
    params = {}
    for base in BASES:
        for pattern in PATTERNS:
            def val_rmse(p):
                r = evaluate_seed(seed, (TUNE_K,), (pattern,), {(base, pattern): p}, (base,), which="val")
                return r[(base, pattern, TUNE_K)]["metrics"]["rmse"]
            params[(base, pattern)] = min(((L, n) for L in LENGTHS_KM for n in NOISE_RATIOS), key=val_rmse)
    return params


# ------------------------------------------------------------------------------------------ the run
def _key(base, pattern, k):
    return f"{LABEL[base]} | K=0" if k == 0 else f"{LABEL[base]} + GP | {pattern} | K={k}"


def main():
    runs, same, dist = {}, {}, {}
    chosen = {f"{LABEL[b]} | {p}": [] for b in BASES for p in PATTERNS}
    for seed in ALL_SEEDS:
        params = choose_params(seed)
        for (b, p), v in params.items():
            chosen[f"{LABEL[b]} | {p}"].append(list(v))
        res = evaluate_seed(seed, KS, PATTERNS, params)
        for (base, pattern, k), r in res.items():
            if k == 0 and pattern != PATTERNS[0]:
                continue                                  # K = 0 is the same for both patterns
            key = _key(base, pattern, k)
            runs.setdefault(key, []).append(r["metrics"])
            same.setdefault(key, []).append(r["base_metrics"]["rmse"])
            if r["by_distance"]:
                acc = dist.setdefault(key, np.zeros((len(BINS_KM) - 1, 2)))
                acc += np.array(r["by_distance"])
        if seed == 0:  # K = 0 must reproduce M's saved seed-0 numbers
            assert abs(runs["Ridge | K=0"][0]["rmse"] - 342.1) < 0.05, runs["Ridge | K=0"][0]["rmse"]
            assert abs(runs["Baseline 1 | K=0"][0]["rmse"] - 912.7) < 0.05, runs["Baseline 1 | K=0"][0]["rmse"]
        print(f"seed {seed}: ridge K=0 {runs['Ridge | K=0'][-1]['rmse']:.1f}, "
              f"ridge+GP scatter K=100 {runs['Ridge + GP | scatter | K=100'][-1]['rmse']:.1f}, "
              f"track K=100 {runs['Ridge + GP | track | K=100'][-1]['rmse']:.1f}", flush=True)

    print("\nTEST RMSE on the unrevealed cells, seeds 0-9 (mean +/- std)")
    print_table({k: summarize_runs(v) for k, v in runs.items()})
    r = {k: np.array([m["rmse"] for m in v]) for k, v in runs.items()}
    d = np.array(same["Ridge + GP | scatter | K=100"]) - r["Ridge + GP | scatter | K=100"]
    claims = {"K1 ridge + GP < ridge at K=100 scatter": {"rmse_ridge_minus_gp_same_cells": d.round(2).tolist(),
                                                         "verdict": verdict(d)}}
    print(f"K1: gain {d.mean():+.2f} m (per seed {' '.join(f'{x:+.1f}' for x in d)}), better in {(d > 0).sum()}/10 "
          f"-> {claims['K1 ridge + GP < ridge at K=100 scatter']['verdict'].upper()}")
    monotone, headline = {}, {}
    for base in BASES:
        for pattern in PATTERNS:
            means = [r[_key(base, pattern, k)].mean() for k in KS]
            monotone[f"{LABEL[base]} | {pattern}"] = {"mean_rmse_by_K": dict(zip(map(str, KS), np.round(means, 1))),
                                                       "non_increasing": bool(np.all(np.diff(means) <= 0))}
            print(f"K2 {LABEL[base]:10s} {pattern:8s}: " + " ".join(f"{m:6.0f}" for m in means)
                  + f"   non-increasing: {monotone[f'{LABEL[base]} | {pattern}']['non_increasing']}")
    target = r["Ridge | K=0"].mean()
    for pattern in PATTERNS:
        hit = next((k for k in KS[1:] if r[_key("baseline1", pattern, k)].mean() <= target), None)
        headline[pattern] = hit
        print(f"headline ({pattern}): Baseline 1 + GP reaches ridge's K=0 RMSE ({target:.0f} m) at K = "
              f"{hit if hit else 'not within 1000'}")
    save_runs("s4_sparse_soundings", runs, seeds=ALL_SEEDS, claims=claims, params_chosen=chosen,
              ridge_base_rmse_same_cells={k: v for k, v in same.items()}, monotone_k2=monotone,
              k_where_baseline1_matches_ridge_k0=headline,
              by_distance_km={"bins": [list(map(float, b)) if np.isfinite(b[1]) else [b[0], None]
                                       for b in zip(BINS_KM[:-1], BINS_KM[1:])],
                              "rmse_pooled": {k: [float(np.sqrt(s / n)) if n else None for s, n in v]
                                              for k, v in dist.items()},
                              "n_pooled": {k: [int(n) for _, n in v] for k, v in dist.items()}})
    _plot(r, RESULTS.parent / "figures" / "s4_sparse_soundings.png")


def _plot(r, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    xs = [3 if k == 0 else k for k in KS]                     # K = 0 drawn at 3 on the log axis
    for base in BASES:
        for pattern, ls in zip(PATTERNS, ("-", "--")):
            ys = [r[_key(base, pattern, k)] for k in KS]
            ax.errorbar(xs, [y.mean() for y in ys], [y.std(ddof=1) for y in ys], ls=ls, marker="o", capsize=2,
                        label=f"{LABEL[base]} + GP, {pattern}")
    ax.set_xscale("log")
    ax.set_xticks(xs, ["0"] + [str(k) for k in KS[1:]])
    ax.minorticks_off()
    ax.set_xlabel("soundings revealed per test tile (K)")
    ax.set_ylabel("test RMSE on unrevealed cells (m)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    main()
