"""
E21. Geology only: if distance to coast, sediment and crustal age are known, how many metres does satellite
gravity add? (plan: docs/report_notes.md 7.19, committed before running)

Ridge and LightGBM, same protocol as src.tabular_models, block split seeds 0-9:
  geology only = dist_coast, sed, age        all = the 12 standard features (gravity + VGG + geology)
Gravity's added value per seed = RMSE(geology only) - RMSE(all); positive = gravity helps.

    python -m experiments.geology_only     # -> results/geology_only.json
"""
import numpy as np

from experiments.location_features import fit_eval
from src.dataset import FEATURES, load_cells
from src.evaluate import print_table, save_runs, summarize_runs
from src.split import CONFIRM_SEEDS, SEEDS, load_roles

GEOLOGY = ["dist_coast", "sed", "age"]


def verdict(d):  # d > 0 means "gravity helps"
    wins = int((d > 0).sum())
    if wins == d.size:
        return "confirmed"
    if wins >= d.size - (2 if d.size >= 10 else 1) and d.mean() > d.std(ddof=1):
        return "supported"
    return "not confirmed"


def main():
    cells = load_cells()
    y = cells["depth"].astype("float64")
    X = {"geology only": np.column_stack([cells[f] for f in GEOLOGY]).astype("float32"),
         "all": np.column_stack([cells[f] for f in FEATURES]).astype("float32")}
    runs = {}
    seeds = list(SEEDS) + list(CONFIRM_SEEDS)
    for seed in seeds:
        role = load_roles(seed)[cells["row"], cells["col"]]
        for name, Xs in X.items():
            for model, m in fit_eval(Xs, y, role, seed).items():
                runs.setdefault(f"{model} | {name}", []).append(m)
        print(f"seed {seed}: " + ", ".join(f"{k} {v[-1]['rmse']:.0f}" for k, v in runs.items()), flush=True)

    print("\nTEST, block split seeds 0-9")
    print_table({k: summarize_runs(v) for k, v in runs.items()})
    claims = {}
    for model in ("ridge", "lgbm"):
        d = np.array([a["rmse"] - b["rmse"] for a, b in zip(runs[f"{model} | geology only"], runs[f"{model} | all"])])
        claims[f"G {model}: adding gravity+VGG to geology lowers RMSE"] = {"gain_m": d.round(1).tolist(),
                                                                          "verdict": verdict(d)}
        print(f"  {model}: gravity adds {d.mean():+.1f} m (per seed {' '.join(f'{v:+.0f}' for v in d)}), "
              f"helps in {(d > 0).sum()}/10 -> {verdict(d).upper()}")
    save_runs("geology_only", runs, seeds=seeds, claims=claims)


if __name__ == "__main__":
    main()
