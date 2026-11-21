"""
E22. Buffer sensitivity: 16 km vs 32 km buffer with the SAME test tiles and test cells (the buffer only removes
train cells). Ridge and LightGBM (all features), block split seeds 0-9. Descriptive check, expectation in
docs/report_notes.md 7.19 (committed before running).

    python -m experiments.buffer_sensitivity     # -> results/buffer_sensitivity.json
"""
import numpy as np

from src.dataset import FEATURES, load_cells
from src.evaluate import print_table, save_runs, summarize_runs
from src.split import CONFIRM_SEEDS, ROLE_TEST, SEEDS, load_roles
from experiments.location_features import fit_eval


def main():
    cells = load_cells()
    y = cells["depth"].astype("float64")
    X = np.column_stack([cells[f] for f in FEATURES]).astype("float32")
    runs = {}
    seeds = list(SEEDS) + list(CONFIRM_SEEDS)
    for seed in seeds:
        roles = {km: load_roles(seed, buffer_km=km)[cells["row"], cells["col"]] for km in (16.0, 32.0)}
        assert np.array_equal(roles[16.0] == ROLE_TEST, roles[32.0] == ROLE_TEST)  # identical test cells
        for km, role in roles.items():
            for model, m in fit_eval(X, y, role, seed).items():
                runs.setdefault(f"{model} | {km:.0f} km", []).append(m)
        print(f"seed {seed}: " + ", ".join(f"{k} {v[-1]['rmse']:.0f}" for k, v in runs.items()), flush=True)

    print("\nTEST, block split seeds 0-9 (same test cells)")
    print_table({k: summarize_runs(v) for k, v in runs.items()})
    for model in ("ridge", "lgbm"):
        d = np.array([a["rmse"] - b["rmse"] for a, b in zip(runs[f"{model} | 32 km"], runs[f"{model} | 16 km"])])
        print(f"  {model}: RMSE(32 km) - RMSE(16 km) = {d.mean():+.1f} m "
              f"(per seed {' '.join(f'{v:+.0f}' for v in d)}), relative {d.mean() / np.mean([r['rmse'] for r in runs[f'{model} | 16 km']]):+.1%}")
    m16 = {m: np.mean([r["rmse"] for r in runs[f"{m} | 16 km"]]) for m in ("ridge", "lgbm")}
    m32 = {m: np.mean([r["rmse"] for r in runs[f"{m} | 32 km"]]) for m in ("ridge", "lgbm")}
    print(f"  ranking 16 km: {'ridge < lgbm' if m16['ridge'] < m16['lgbm'] else 'lgbm < ridge'};  "
          f"32 km: {'ridge < lgbm' if m32['ridge'] < m32['lgbm'] else 'lgbm < ridge'}")
    save_runs("buffer_sensitivity", runs, seeds=seeds)


if __name__ == "__main__":
    main()
