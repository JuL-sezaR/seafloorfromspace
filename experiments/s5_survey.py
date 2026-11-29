"""
S5. Survey planning inside a held-out tile. Given a budget of ship legs, does choosing them cleverly beat choosing
them at random? Each test tile is cut into 10 km boxes; the labelled cells of one box are one "leg". One colour of a
checkerboard supplies candidate legs, the other is scored and never revealed. Ridge is corrected by S4's Gaussian
process on the residuals at the revealed legs. Strategies are greedy and use no depth from the tile.
Plan: docs/experiments_s.md (committed before running).

Caveat: the checkerboard puts a candidate next to every scored box (optimistic), ship time between legs is ignored,
and the revealed soundings come from test tiles, so nothing here chooses a model for the main comparison.

    python -m experiments.s5_survey     # needs results/s7_preds.npz; -> results/s5_survey.json, figures/s5_survey.png
"""
from functools import lru_cache

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.spatial.distance import cdist

from experiments.s2_label_efficiency import tile_grid
from experiments.s3_coherence import cell_km
from experiments.s4_sparse_soundings import JITTER, gp_correct
from experiments.s7_ensemble import load_preds
from experiments.s_common import ALL_SEEDS, load_table, verdict
from src.evaluate import RESULTS, metrics, save_runs
from src.split import ROLE_TRAIN, load_labels, load_roles

BOX = 21                      # cells per box side (about 10 km)
MIN_CAND = 100                # labelled cells a box needs to be a candidate leg
PER_LEG = 50                  # cells per revealed leg the Gaussian process is fitted on
PLAN_PER_LEG, MAX_TARGETS = 10, 2000      # planning approximation only; scoring uses every scored cell
BUDGETS = (0, 1, 2, 4, 8, 16)
PRIMARY = 4
DRAWS = 20
LENGTHS_KM = (5, 10, 20, 40, 80, 160)
NOISE_RATIOS = (0.01, 0.1, 1.0)
AOA_REF = 60_000
STRATEGIES = ("random", "spread", "disagreement", "applicability")


def split_boxes(rows: np.ndarray, cols: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
    """(candidate legs as index arrays in box order, indices of the scored cells) of one tile."""
    br, bc = rows // BOX, cols // BOX
    odd = (br + bc) % 2 == 1
    legs = []
    even = np.flatnonzero(~odd)
    if even.size:
        key = br[even].astype("int64") * 1_000_000 + bc[even]
        order = np.argsort(key, kind="stable")
        starts = np.flatnonzero(np.diff(key[order])) + 1
        legs = [even[part] for part in np.split(order, starts) if part.size >= MIN_CAND]
    return legs, np.flatnonzero(odd)


def leg_points(leg: np.ndarray, k: int = PER_LEG) -> np.ndarray:
    """At most k evenly spaced entries of leg, first and last kept."""
    if len(leg) <= k:
        return leg
    return leg[np.round(np.linspace(0, len(leg) - 1, k)).astype(int)]


def greedy_order(xy: np.ndarray, w: np.ndarray, legs: list, n: int, length_km: float,
                 noise_ratio: float) -> list[int]:
    """Up to n leg numbers. Each step takes the unused leg whose points most lower sum_i w[i] * (posterior variance at
    xy[i]) of an RBF Gaussian process with unit signal variance. legs index into xy. Depths are not an input."""
    if not legs:
        return []
    cols = np.unique(np.concatenate(legs))
    column = [np.searchsorted(cols, leg) for leg in legs]
    cov = np.exp(-cdist(xy, xy[cols], "sqeuclidean") / (2 * length_km ** 2))     # (all points, candidate points)
    target = np.flatnonzero(w > 0)
    order, unused = [], list(range(len(legs)))
    for _ in range(min(n, len(legs))):
        best = None
        for j in unused:
            block = cov[np.ix_(legs[j], column[j])] + (noise_ratio + JITTER) * np.eye(len(legs[j]))
            factor = cholesky(block, lower=True)
            half = solve_triangular(factor, cov[np.ix_(target, column[j])].T, lower=True)
            gain = float(np.dot((half ** 2).sum(axis=0), w[target]))
            if best is None or gain > best[0]:
                best = (gain, j, factor)
        _, j, factor = best
        u = solve_triangular(factor, cov[:, column[j]].T, lower=True)           # (leg points, all points)
        v = solve_triangular(factor, cov[legs[j], :], lower=True)               # (leg points, candidate points)
        cov -= u.T @ v                                                          # condition on the chosen leg
        order.append(j)
        unused.remove(j)
    return order


def _plan(tile: dict, strategy: str, n: int, length_km: float, noise_ratio: float) -> list[int]:
    """greedy_order on the thinned targets and thinned legs of one tile."""
    cells = leg_points(np.arange(len(tile["xy"])), MAX_TARGETS)
    points = [leg_points(leg, PLAN_PER_LEG) for leg in tile["legs"]]
    idx = np.concatenate([cells] + points)
    weight = np.ones(len(tile["xy"])) if strategy == "spread" else np.asarray(tile["weights"][strategy], "float64")
    w = np.concatenate([weight[cells], np.zeros(len(idx) - len(cells))])
    ends = np.cumsum([len(cells)] + [len(p) for p in points])
    legs = [np.arange(a, b) for a, b in zip(ends[:-1], ends[1:])]
    return greedy_order(tile["xy"][idx], w, legs, n, length_km, noise_ratio)


def _score(tile: dict, order, length_km: float, noise_ratio: float) -> tuple[float, int]:
    """(summed squared error on the scored cells, cells the process is fitted on) after revealing the legs in order."""
    scored = tile["scored"]
    resid = tile["truth"] - tile["base"]
    idx = np.concatenate([leg_points(tile["legs"][j]) for j in order]) if len(order) else np.empty(0, dtype=int)
    pred = tile["base"][scored] + gp_correct(tile["xy"][idx], resid[idx], tile["xy"][scored], length_km, noise_ratio)
    return float(((pred - tile["truth"][scored]) ** 2).sum()), int(idx.size)


def evaluate_tiles(tiles: list, budgets: tuple, length_km: float, noise_ratio: float, seed: int = 0,
                   strategies: tuple = STRATEGIES) -> dict:
    """{strategy: {budget: {"rmse", "revealed"}}} pooled over the scored cells of all tiles. A tile with fewer
    candidate legs than the budget reveals all it has. For "random" both values are means over DRAWS draws."""
    n = sum(len(t["scored"]) for t in tiles)
    out = {}
    for strategy in strategies:
        draws = DRAWS if strategy == "random" else 1
        sse = np.zeros((draws, len(budgets)))
        revealed = np.zeros((draws, len(budgets)))
        for tile in tiles:
            if len(tile["scored"]) == 0:
                continue
            if strategy == "random":
                orders = [np.random.default_rng([seed, int(tile["id"]), d]).permutation(len(tile["legs"]))
                          for d in range(draws)]
            else:
                orders = [_plan(tile, strategy, max(budgets), length_km, noise_ratio)]
            done = {}                                    # the same legs give the same score
            for d, order in enumerate(orders):
                for b, budget in enumerate(budgets):
                    key = tuple(int(j) for j in order[:budget])
                    if key not in done:
                        done[key] = _score(tile, key, length_km, noise_ratio)
                    sse[d, b] += done[key][0]
                    revealed[d, b] += done[key][1]
        out[strategy] = {budget: {"rmse": float(np.sqrt(sse[:, b] / n).mean()),
                                  "revealed": float(revealed[:, b].mean())} for b, budget in enumerate(budgets)}
    return out


# ------------------------------------------------------------------------------------------ data
@lru_cache(maxsize=1)
def _ctx():
    X, y, cells = load_table()
    depth, _, transform = load_labels()
    return {"X": X, "y": y, "cells": cells, "tiles": tile_grid(transform, depth.shape),
            "dx": cell_km(transform, 1), "dy": cell_km(transform, 0)}


def _applicability(seed: int, idx: np.ndarray) -> np.ndarray:
    """E40's dissimilarity index at the cells idx, reference = AOA_REF of the seed's training cells."""
    from experiments.aoa import fit_aoa
    c = _ctx()
    role = load_roles(seed)[c["cells"]["row"], c["cells"]["col"]]
    rng = np.random.default_rng(seed)
    ref = rng.choice(np.flatnonzero(role == ROLE_TRAIN), AOA_REF, replace=False)
    folds = c["tiles"][c["cells"]["row"][ref], c["cells"]["col"][ref]]
    di_of, _, _ = fit_aoa(c["X"][ref].astype("float64"), folds, rng)
    return di_of(c["X"][idx].astype("float64"))


def seed_tiles(seed: int, which: str, preds: dict) -> list:
    """The tiles of one seed's test ("te") or validation ("va") cells. preds = s7_ensemble.load_preds()[seed].
    Strategy weights are built for the test tiles only (validation tunes the process with random legs)."""
    c = _ctx()
    idx = preds[which]
    rows, cols = c["cells"]["row"][idx], c["cells"]["col"][idx]
    tile_of = c["tiles"][rows, cols]
    base = preds[f"{which}_ridge"].astype("float64")
    weights = {}
    if which == "te":
        weights = {"disagreement": np.abs(preds["te_mlp"].astype("float64") - base),
                   "applicability": _applicability(seed, idx)}
    out = []
    for t in np.unique(tile_of):
        m = np.flatnonzero(tile_of == t)
        legs, scored = split_boxes(rows[m], cols[m])
        out.append({"id": int(t), "xy": np.column_stack([cols[m] * c["dx"], rows[m] * c["dy"]]),
                    "truth": c["y"][idx[m]], "base": base[m], "legs": legs, "scored": scored,
                    "weights": {k: v[m] for k, v in weights.items()}})
    return out


# ------------------------------------------------------------------------------------------ the run
def main():
    preds = load_preds()
    runs, chosen, counts = {}, [], []
    for seed in ALL_SEEDS:
        val = seed_tiles(seed, "va", preds[seed])
        params = min(((L, r) for L in LENGTHS_KM for r in NOISE_RATIOS),
                     key=lambda p: evaluate_tiles(val, (PRIMARY,), *p, seed=seed,
                                                  strategies=("random",))["random"][PRIMARY]["rmse"])
        test = seed_tiles(seed, "te", preds[seed])
        out = evaluate_tiles(test, BUDGETS, *params, seed=seed)
        truth = np.concatenate([t["truth"][t["scored"]] for t in test])
        base = np.concatenate([t["base"][t["scored"]] for t in test])
        ridge = metrics(truth, base)["rmse"]
        for s in STRATEGIES:
            assert abs(out[s][0]["rmse"] - ridge) < 1e-6, (seed, s)
            for b in BUDGETS:
                runs.setdefault(f"{s} | {b} legs", []).append({**out[s][b], "n": int(truth.size)})
        chosen.append(list(params))
        counts.append({"tiles": len(test), "candidate_legs": [len(t["legs"]) for t in test]})
        print(f"seed {seed}: L {params[0]} km, noise {params[1]} | ridge {ridge:.1f} | at {PRIMARY} legs "
              + ", ".join(f"{s} {out[s][PRIMARY]['rmse']:.1f}" for s in STRATEGIES), flush=True)

    rmse = {s: np.array([[r["rmse"] for r in runs[f"{s} | {b} legs"]] for b in BUDGETS]) for s in STRATEGIES}
    print("\nTEST RMSE on the scored cells, mean of seeds 0-9, by legs per tile " + str(BUDGETS))
    for s in STRATEGIES:
        cells = [np.mean([r["revealed"] for r in runs[f"{s} | {b} legs"]]) for b in BUDGETS]
        print(f"  {s:14s} " + " ".join(f"{m:6.1f}" for m in rmse[s].mean(axis=1))
              + "   cells fitted " + " ".join(f"{x:6.0f}" for x in cells))
    at = BUDGETS.index(PRIMARY)
    claims = {}
    for name, a, b in (("T1 spread < random at 4 legs", "random", "spread"),
                       ("T2 disagreement < spread at 4 legs", "spread", "disagreement")):
        d = rmse[a][at] - rmse[b][at]
        claims[name] = {"gain_m": d.round(2).tolist(), "verdict": verdict(d)}
        print(f"{name}: gain {d.mean():+.2f} m (per seed {' '.join(f'{x:+.1f}' for x in d)}), better in "
              f"{(d > 0).sum()}/10 -> {claims[name]['verdict'].upper()}")
    save_runs("s5_survey", runs, seeds=ALL_SEEDS, budgets=list(BUDGETS), claims=claims, params_chosen=chosen,
              tiles=counts)
    _plot(rmse, RESULTS.parent / "figures" / "s5_survey.png")


def _plot(rmse: dict, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, grid = "#52514e", "#e6e4dd"
    style = {"random": ("#2a78d6", "o"), "spread": ("#eb6834", "s"),
             "disagreement": ("#1baf7a", "^"), "applicability": ("#eda100", "D")}
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    x = np.arange(len(BUDGETS))
    for k, (name, (colour, marker)) in enumerate(style.items()):
        v = rmse[name]
        ax.errorbar(x + (k - 1.5) * 0.07, v.mean(axis=1), v.std(axis=1, ddof=1), color=colour, marker=marker, ms=7,
                    mec="white", mew=1, lw=2, capsize=0, elinewidth=1, label=name)
    ax.set_xticks(x, [str(b) for b in BUDGETS])
    ax.set_xlabel("legs surveyed per test tile (about 10 km each)")
    ax.set_ylabel("test RMSE on scored cells (m)\nmean ± std over seeds")
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color=grid, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=ink)
    ax.legend(frameon=False, fontsize=8, title="how legs are chosen", title_fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    main()
