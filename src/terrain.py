"""
Terrain classes for hypothesis 3, computed from the TRUE multibeam depth (analysis only, never a model input).

Per labelled cell (480 m grid, gaps between ship tracks are NaN):
    slope_deg   steepest slope from central differences (needs the 4 neighbours labelled)
    rough_m     standard deviation of depth in a 5x5-cell window (~2.4 km), >= 13 labelled cells
    tpi_m       topographic position: depth minus the mean depth in a 21x21-cell window (~10 km),
                >= 100 labelled cells. Positive = the cell stands higher than its surroundings.

Classes (thresholds in CLASS_RULES, fixed from the feature distributions before any model error by class was
looked at - see docs/report_notes.md section 7.11):
    1 seamount/ridge   stands out above its surroundings
    2 slope/canyon     steep, not a local high
    3 abyssal plain    flat and smooth
    0 other            in between, or not enough labelled neighbours to classify

    python -m src.terrain          # prints the feature distributions and class sizes, writes data/terrain_480m.npz
"""
import numpy as np
from scipy.ndimage import uniform_filter

from src.split import DATA, load_labels

TERRAIN = DATA / "terrain_480m.npz"
CLASS_NAMES = {0: "other", 1: "seamount/ridge", 2: "slope/canyon", 3: "abyssal plain"}
CLASS_RULES = {
    "seamount_tpi_m": 100.0,   # >= 100 m above the ~10 km neighbourhood mean
    "slope_min_deg": 2.0,      # slope/canyon: >= 2 degrees and not a seamount/ridge
    "plain_max_deg": 0.5,      # plain: < 0.5 degrees ...
    "plain_max_rough_m": 15.0,  # ... and roughness < 15 m ...
    "plain_max_abs_tpi_m": 30.0,  # ... and within 30 m of the neighbourhood mean
}


def _nan_window_stats(a, size, min_count):
    valid = np.isfinite(a).astype("float64")
    a0 = np.where(np.isfinite(a), a, 0.0)
    n = uniform_filter(valid, size, mode="constant") * size * size
    s = uniform_filter(a0, size, mode="constant") * size * size
    s2 = uniform_filter(a0 * a0, size, mode="constant") * size * size
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = s / n
        std = np.sqrt(np.maximum(s2 / n - mean ** 2, 0.0))
    bad = n < min_count
    mean[bad] = np.nan
    std[bad] = np.nan
    return mean, std


def features(depth, labelled, transform):
    d = np.where(labelled, depth, np.nan).astype("float64")
    h, w = d.shape
    lat = transform.f + transform.e * (np.arange(h) + 0.5)
    dy = abs(transform.e) * 110570.0                                  # m per row
    dx = transform.a * 111320.0 * np.cos(np.radians(lat))[:, None]   # m per column
    gy = (np.roll(d, -1, 0) - np.roll(d, 1, 0)) / (2 * dy)
    gx = (np.roll(d, -1, 1) - np.roll(d, 1, 1)) / (2 * dx)
    gy[[0, -1], :] = np.nan
    gx[:, [0, -1]] = np.nan
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    _, rough = _nan_window_stats(d, 5, 13)
    mean21, _ = _nan_window_stats(d, 21, 100)
    tpi = d - mean21
    return slope, rough, tpi


def classify(slope, rough, tpi, labelled):
    r = CLASS_RULES
    cls = np.zeros(slope.shape, dtype="int8")
    ok = labelled & np.isfinite(slope) & np.isfinite(rough) & np.isfinite(tpi)
    seamount = ok & (tpi >= r["seamount_tpi_m"])
    steep = ok & ~seamount & (slope >= r["slope_min_deg"])
    plain = ok & (slope < r["plain_max_deg"]) & (rough < r["plain_max_rough_m"]) & \
        (np.abs(tpi) < r["plain_max_abs_tpi_m"])
    cls[seamount] = 1
    cls[steep] = 2
    cls[plain] = 3
    cls[~labelled] = -1
    return cls


def build():
    depth, labelled, t = load_labels()
    slope, rough, tpi = features(depth, labelled, t)
    cls = classify(slope, rough, tpi, labelled)
    np.savez_compressed(TERRAIN, cls=cls, slope=slope.astype("float32"), rough=rough.astype("float32"),
                        tpi=tpi.astype("float32"))
    print("wrote", TERRAIN)
    return depth, labelled, slope, rough, tpi, cls


def load_classes():
    with np.load(TERRAIN) as z:
        return z["cls"]


if __name__ == "__main__":
    depth, labelled, slope, rough, tpi, cls = build()
    q = [5, 25, 50, 75, 95, 99]
    for name, a in [("slope_deg", slope), ("rough_m", rough), ("tpi_m", tpi)]:
        v = a[labelled & np.isfinite(a)]
        print(f"{name:9s} n={v.size:,} ({v.size / labelled.sum():.0%} of labelled)  percentiles {q}: "
              + " ".join(f"{p:.1f}" for p in np.percentile(v, q)))
    n = labelled.sum()
    for k, name in CLASS_NAMES.items():
        print(f"class {k} {name:15s} {(cls == k).sum():>9,} cells ({(cls == k).sum() / n:.1%})")
