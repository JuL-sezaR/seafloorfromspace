"""
Review 16 (post hoc). How sure can we be about a gain that changes from seed to seed? For each model pair, the paired
difference in RMSE on the same split, its mean, SD and wins, and two 95% intervals of the mean: the usual t interval,
which treats the splits as independent, and the corrected one of Nadeau & Bengio (2003), whose variance factor is
1/n + n_test/n_train instead of 1/n, because the splits share most of their training cells (15% test, 70% training).
Saved per-seed results only; nothing is retrained.

    python -m experiments.review16_seed_analysis      # -> results/review16_seed_analysis.json
"""
import json

import numpy as np
from scipy import stats

from src.evaluate import RESULTS

TEST_TRAIN = 0.15 / 0.70


def load(name):
    return json.loads((RESULTS / f"{name}.json").read_text())


def rmse(runs):
    return np.array([r["rmse"] for r in runs])


def compare(a, b):
    """gain of a over b = RMSE(b) - RMSE(a), positive = a better"""
    d = b - a
    n, sd, q = d.size, d.std(ddof=1), stats.t.ppf(0.975, d.size - 1)
    out = {"gain": float(d.mean()), "sd": float(sd), "wins": int((d > 0).sum()), "n": n}
    for name, f in (("usual", 1 / n), ("corrected", 1 / n + TEST_TRAIN)):
        out[name] = [float(d.mean() - q * sd * f ** 0.5), float(d.mean() + q * sd * f ** 0.5)]
    return out


def main():
    c, w, h = load("context_vs_pointwise")["runs"], load("receptive_field")["runs"], load("holdout")["runs"]
    t = {k: np.array(v) for k, v in load("regional_trend_input")["per_seed"].items()}
    classical = rmse(load("s6_sandwell")["runs"]["global slope, band-pass (= Baseline 1)"])
    ridge, mlp, unet = (rmse(c[k]) for k in ("Ridge (all)", "Ridge + pointwise MLP (1x1)", "Ridge + residual U-Net"))
    out = {"test_over_train": TEST_TRAIN, "development 0-9": {
        "Ridge vs classical": compare(ridge, classical), "Ridge, all inputs vs gravity and T": compare(t["ridge all"], t["ridge grav + T"]),
        "Ridge vs LightGBM": compare(ridge, t["lgbm all"]), "Ridge + MLP vs ridge": compare(mlp, ridge),
        "Ridge + U-Net vs ridge": compare(unet, ridge), "Ridge + MLP vs ridge + U-Net": compare(mlp, unet),
        **{f"MLP (1x1) vs {k}": compare(mlp, rmse(w[k])) for k in ("3x3", "7x7", "15x15")}},
        "holdout 10-14": {"Ridge vs classical": compare(rmse(h["ridge"]), rmse(h["linear"])),
                          "Ridge vs LightGBM": compare(rmse(h["ridge"]), rmse(h["lgbm"])),
                          "Ridge + MLP vs ridge": compare(rmse(h["pointwise"]), rmse(h["ridge"])),
                          "Ridge + U-Net vs ridge": compare(rmse(h["unet"]), rmse(h["ridge"]))},
        "chance of a given model winning, equal models and independent seeds": {
            "10 of 10": 0.5 ** 10, "at least 8 of 10": float(1 - stats.binom.cdf(7, 10, 0.5))}}
    for part in ("development 0-9", "holdout 10-14"):
        for k, v in out[part].items():
            print(f"{part[:7]} {k:36s} {v['gain']:6.1f} +/- {v['sd']:5.1f}  {v['wins']}/{v['n']}  usual [{v['usual'][0]:.1f}, {v['usual'][1]:.1f}]"
                  f"  corrected [{v['corrected'][0]:.1f}, {v['corrected'][1]:.1f}]")
    print(out["chance of a given model winning, equal models and independent seeds"])
    (RESULTS / "review16_seed_analysis.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
