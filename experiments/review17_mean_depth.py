"""Review 17 (post hoc, 22 Dec 2026). Row "Mean training depth" of the input table, held-out tiles.

Every test cell gets the mean depth of the training cells of its seed. No model is trained. Seeds 0-9.
The same row on the latitude bands is in experiments/review18_bands_inputs.py.

    python -m experiments.review17_mean_depth     # -> results/review17_mean_depth.json
"""
import json

import numpy as np

from src.dataset import load_cells
from src.evaluate import RESULTS
from src.split import CONFIRM_SEEDS, ROLE_TEST, ROLE_TRAIN, SEEDS, load_roles


def main():
    c = load_cells()
    y, row, col = c["depth"].astype("float64"), c["row"], c["col"]
    rmse = []
    for s in list(SEEDS) + list(CONFIRM_SEEDS):
        role = load_roles(s)[row, col]
        rmse.append(float(np.sqrt(np.mean((y[role == ROLE_TEST] - y[role == ROLE_TRAIN].mean()) ** 2))))
    print(f"mean {np.mean(rmse):.1f} m, SD {np.std(rmse, ddof=1):.1f} m")
    (RESULTS / "review17_mean_depth.json").write_text(json.dumps(
        {"note": "RMSE of predicting the mean training depth, seeds 0-9", "rmse": rmse}, indent=1))


if __name__ == "__main__":
    main()
