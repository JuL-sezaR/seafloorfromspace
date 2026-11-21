"""
E24. Nonlinear classical method (H2 in a controlled form): Baseline 1 keeps its sounding trend, but the
gravity-to-depth relation becomes a cubic spline of band-pass gravity (10 quantile knots) instead of a line.
Same trend, same gravity input, same train cells; only the shape of the relation changes.
Block split seeds 0-9. Plan: docs/report_notes.md 7.19 (committed before running).

    python -m experiments.spline_baseline     # -> results/spline_baseline.json
"""
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer

from src.evaluate import metrics, print_table, save_runs, summarize_runs
from src.linear_baseline import add_gravity, read, sounding_trend
from src.split import CONFIRM_SEEDS, ROLE_TEST, ROLE_TRAIN, SEEDS, load_labels, load_roles


def main():
    depth, _, t = load_labels()
    depth = depth.astype("float64")
    g = read("grav_bp_480m.tif")
    runs = {"Baseline 1 (linear k)": [], "Baseline 1 (spline f)": []}
    seeds = list(SEEDS) + list(CONFIRM_SEEDS)
    for seed in seeds:
        role = load_roles(seed)
        train, test = role == ROLE_TRAIN, role == ROLE_TEST
        trend = sounding_trend(depth, role, t)
        lin, _ = add_gravity(depth, role, trend, g)
        spline = make_pipeline(SplineTransformer(n_knots=10, degree=3, knots="quantile", extrapolation="linear"),
                               Ridge(alpha=1e-3))
        spline.fit(g[train].reshape(-1, 1), depth[train] - trend[train])
        spl = trend[test] + spline.predict(g[test].reshape(-1, 1))
        runs["Baseline 1 (linear k)"].append(metrics(depth[test], lin[test]))
        runs["Baseline 1 (spline f)"].append(metrics(depth[test], spl))
        print(f"seed {seed}: linear {runs['Baseline 1 (linear k)'][-1]['rmse']:.0f}, "
              f"spline {runs['Baseline 1 (spline f)'][-1]['rmse']:.0f}", flush=True)

    print("\nTEST, block split seeds 0-9")
    print_table({k: summarize_runs(v) for k, v in runs.items()})
    d = np.array([a["rmse"] - b["rmse"] for a, b in zip(runs["Baseline 1 (spline f)"], runs["Baseline 1 (linear k)"])])
    wins = int((d < 0).sum())
    v = "confirmed" if wins == 10 else ("supported" if wins >= 8 and -d.mean() > d.std(ddof=1) else "not confirmed")
    print(f"S1 spline < linear: mean {d.mean():+.1f} m (per seed {' '.join(f'{x:+.0f}' for x in d)}), "
          f"better in {wins}/10 -> {v.upper()}")
    save_runs("spline_baseline", runs, seeds=seeds, claims={"S1 spline < linear": {"diff_m": d.round(1).tolist(),
                                                                                   "verdict": v}})


if __name__ == "__main__":
    main()
