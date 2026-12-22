"""
E69. How far the test cells of the held-out latitude bands are from the training data (fifth external review).

For each of the three latitude bands of experiments/leave_region_out.py, the distance from every band test cell
to the nearest training cell (after the 16 km buffer), with the same distance transform as E67
(experiments/review3_gap_distance.py). Compare with 30% of unsurveyed cells and 2% of tile test cells beyond 200 km.

    python -m experiments.review5_band_distance     # -> results/review5_band_distance.json
"""
import json

import numpy as np
from scipy.ndimage import distance_transform_edt

from experiments.leave_region_out import FOLDS, band_roles
from src.evaluate import RESULTS
from src.split import ROLE_TEST, ROLE_TRAIN, load_labels

MEAN_LAT = 21.5


def summary(d):
    return {"n": int(d.size), "median_km": float(np.median(d)),
            "share_beyond_100km": float(np.mean(d > 100)), "share_beyond_200km": float(np.mean(d > 200))}


def main():
    depth, labelled, t = load_labels()
    sampling = (abs(t.e) * 110.57, abs(t.a) * 111.32 * np.cos(np.radians(MEAN_LAT)))
    out, pooled = {}, []
    for k, (fold, band) in enumerate(FOLDS.items()):
        role = band_roles(depth, labelled, t, band, seed=k)
        d = distance_transform_edt(role != ROLE_TRAIN, sampling=sampling)[role == ROLE_TEST]
        pooled.append(d)
        out[fold] = summary(d)
    out["pooled"] = summary(np.concatenate(pooled))
    for k, s in out.items():
        print(f"{k}: n {s['n']:,}, median {s['median_km']:.0f} km, beyond 200 km {s['share_beyond_200km']:.0%}")
    (RESULTS / "review5_band_distance.json").write_text(json.dumps(out, indent=1))
    print("saved results/review5_band_distance.json")


if __name__ == "__main__":
    main()
