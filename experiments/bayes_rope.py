"""
E39. Bayesian comparison with a region of practical equivalence (ROPE). Plan: docs/report_notes.md 7.30,
committed before running.

For each model pair, the per-seed RMSE differences d (seeds 0-9) go into the Bayesian correlated t-test of
Corani & Benavoli: posterior of the mean difference = Student t with n - 1 degrees of freedom, location mean(d),
scale sqrt((1/n + rho/(1 - rho)) * var(d)); rho = 0.15 (the test share of the labelled cells) corrects for the
overlap between the seeds' training sets (the Nadeau-Bengio heuristic). With a ROPE of +-10 m:
    P(a better) = P(mean < -10), P(equivalent) = P(-10 <= mean <= 10), P(b better) = P(mean > 10).
Decision (Benavoli et al.): a probability > 0.95 decides; otherwise undecided. ROPE +-5 and +-20 m reported as
sensitivity. U-Net vs 1x1 is repeated on the E30 runs (5 splits x 3 training seeds), which include training
randomness.

    python -m experiments.bayes_rope     # -> results/bayes_rope.json
"""
import json

import numpy as np
from scipy import stats

from experiments.bootstrap_tiles import load_all
from src.evaluate import RESULTS
from src.split import load_labels

RHO = 0.15
ROPE = 10.0
SENS = (5.0, 20.0)
PAIRS = [("ridge", "linear"), ("spline", "linear"), ("ridge", "ridge_geology"), ("lgbm", "ridge"),
         ("pointwise", "ridge"), ("unet", "ridge"), ("unet", "pointwise")]


def corr_ttest(d, rope, rho=RHO):
    n = d.size
    scale = np.sqrt((1 / n + rho / (1 - rho)) * d.var(ddof=1))
    post = stats.t(df=n - 1, loc=d.mean(), scale=scale)
    left, inside = post.cdf(-rope), post.cdf(rope) - post.cdf(-rope)
    return float(left), float(inside), float(1 - left - inside)


def decide(p):
    names = ("a better", "equivalent", "b better")
    i = int(np.argmax(p))
    return names[i] if p[i] > 0.95 else "undecided"


def main():
    depth, _, _ = load_labels()
    preds = load_all()
    rm = {}
    for seed, p in preds.items():
        truth = depth.ravel()[p["flat"]].astype("float64")
        for m in ("linear", "spline", "ridge", "ridge_geology", "lgbm", "pointwise", "unet"):
            rm.setdefault(m, []).append(float(np.sqrt(np.mean((p[m].astype("float64") - truth) ** 2))))
    rm = {k: np.array(v) for k, v in rm.items()}
    out = {"rho": RHO, "rope": ROPE, "pairs": {}}
    print(f"Bayesian correlated t-test, seeds 0-9, rho {RHO}, ROPE +-{ROPE:.0f} m (difference = RMSE(a) - RMSE(b))")
    for a, b in PAIRS:
        d = rm[a] - rm[b]
        p = corr_ttest(d, ROPE)
        sens = {f"+-{r:.0f}": corr_ttest(d, r) for r in SENS}
        out["pairs"][f"{a} - {b}"] = {"mean": float(d.mean()), "P(a better)": p[0], "P(equivalent)": p[1],
                                      "P(b better)": p[2], "decision": decide(p), "sensitivity": sens}
        print(f"  {a:10s} - {b:13s}: mean {d.mean():+7.1f} m | P(a better) {p[0]:.3f}  P(equiv.) {p[1]:.3f}  "
              f"P(b better) {p[2]:.3f} -> {decide(p)}   [ROPE 5: {decide(sens['+-5'])}, 20: {decide(sens['+-20'])}]")
    e30 = json.load(open(RESULTS / "init_seeds.json"))
    d30 = -np.array(e30["pointwise_minus_unet"]).ravel()    # U-Net - pointwise, 15 runs
    p = corr_ttest(d30, ROPE)
    out["unet - pointwise, E30 runs"] = {"mean": float(d30.mean()), "P(a better)": p[0], "P(equivalent)": p[1],
                                         "P(b better)": p[2], "decision": decide(p), "n": int(d30.size)}
    print(f"  U-Net - 1x1 on the 15 E30 runs (incl. training randomness): mean {d30.mean():+.1f} m | "
          f"P(U-Net better) {p[0]:.3f}  P(equiv.) {p[1]:.3f}  P(1x1 better) {p[2]:.3f} -> {decide(p)}")
    rf = RESULTS / "receptive_field.json"
    if rf.exists():
        w = json.load(open(rf))["rmse_all_windows"]
        for k in ("3x3", "7x7", "15x15", "U-Net"):
            d = np.array(w[k]) - np.array(w["1x1"])
            p = corr_ttest(d, ROPE)
            out["pairs"][f"window {k} - 1x1"] = {"mean": float(d.mean()), "P(a better)": p[0], "P(equivalent)": p[1],
                                                 "P(b better)": p[2], "decision": decide(p)}
            print(f"  window {k:6s} - 1x1    : mean {d.mean():+7.1f} m | P(a better) {p[0]:.3f}  P(equiv.) {p[1]:.3f}  "
                  f"P(b better) {p[2]:.3f} -> {decide(p)}")
    (RESULTS / "bayes_rope.json").write_text(json.dumps(out, indent=1))
    print("saved results/bayes_rope.json")


if __name__ == "__main__":
    main()
