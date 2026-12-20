"""
E67. How far real gaps are from the multibeam data (third external review, 19 Dec 2026).

For every unlabelled ocean cell of the study area (not land, no multibeam label), the distance to the nearest
labelled cell. For comparison, the distance from each test cell to the nearest training cell on held-out tiles,
pooled over seeds 0-9. Distances use a Euclidean distance transform on the 480 m grid with the east-west cell
size at the mean latitude of the area (21.5 N; the error is below 10% between 9 and 34 N).

    python -m experiments.review3_gap_distance      # -> results/review3_gap_distance.json
"""
import json

import numpy as np
import rasterio
from scipy.ndimage import distance_transform_edt

from src.evaluate import RESULTS
from src.split import CONFIRM_SEEDS, ROLE_TEST, ROLE_TRAIN, SEEDS, load_labels, load_roles

MEAN_LAT = 21.5
THRESH_KM = (16, 32, 64, 100, 200)
QUANT = (0.1, 0.25, 0.5, 0.75, 0.9)


def summary(d):
    d = d[np.isfinite(d)]
    return {"n": int(d.size), "quantiles_km": {str(q): float(np.quantile(d, q)) for q in QUANT},
            "share_beyond_km": {str(t): float(np.mean(d > t)) for t in THRESH_KM}}


def main():
    depth, labelled, t = load_labels()
    with rasterio.open("data/land_mask_480m.tif") as src:
        land = src.read(1) > 0.5
    sampling = (abs(t.e) * 110.57, abs(t.a) * 111.32 * np.cos(np.radians(MEAN_LAT)))
    gaps = ~land & ~labelled
    d_gap = distance_transform_edt(~labelled, sampling=sampling)[gaps]
    out = {"cell_km": sampling, "gaps": summary(d_gap)}
    pooled = []
    for seed in list(SEEDS) + list(CONFIRM_SEEDS):
        role = load_roles(seed)
        pooled.append(distance_transform_edt(role != ROLE_TRAIN, sampling=sampling)[role == ROLE_TEST])
    out["test_cells_to_training"] = summary(np.concatenate(pooled))
    for k in ("gaps", "test_cells_to_training"):
        s = out[k]
        print(f"{k}: n {s['n']:,}; quantiles (km) " + ", ".join(f"{q}: {v:.0f}" for q, v in s["quantiles_km"].items())
              + "; share beyond " + ", ".join(f"{a} km {b:.0%}" for a, b in s["share_beyond_km"].items()))
    (RESULTS / "review3_gap_distance.json").write_text(json.dumps(out, indent=1))
    print("saved results/review3_gap_distance.json")


if __name__ == "__main__":
    main()
