"""
Geographic train / validation / test split on 2x2 degree tiles.

Golden rule: once splits/tiles.csv is committed, nobody changes it after seeing model results.

How the split is built (python -m src.split, run once, then commit splits/tiles.csv):
  * Labelled cell = validfrac >= 0.5 and finite depth (~2.98 M cells).
  * The study area is cut into 2x2 degree tiles aligned to even degrees; 70 of them contain labels.
  * For each seed, tiles are shuffled and test / val are filled until each holds 15% (+-1%) of the
    LABELLED CELLS (not of the tiles). A draw is kept only if validation and test resemble train in
    depth: mean depth within 150 m, and share of cells shallower than 1000 m within 2 points.
  * Seed 0 is the main split. Seeds 1-4 are only for mean +- std over repeated splits.

How it is used (in code):
    from src.split import load_roles
    role = load_roles(seed=0)   # (rows, cols) int8 grid, see ROLE_* below

  * Buffer: train cells closer than BUFFER_KM to a validation or test tile become ROLE_BUFFER and are
    not used for training. The buffer is applied when loading, from the tile table, so it is the same
    for everyone.
  * random_roles(seed) gives the random cell-level split (same 70/15/15, no buffer) for hypothesis 4.
"""
import csv
from pathlib import Path

import numpy as np
import rasterio

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TILES_CSV = ROOT / "splits" / "tiles.csv"
# Confirmation seeds: same rules, built later in a SEPARATE file so the frozen seeds 0-4 never change.
TILES_CONFIRM_CSV = ROOT / "splits" / "tiles_confirm.csv"
CONFIRM_SEEDS = range(5, 10)
# Final holdout seeds: reserved 21 Nov 2026 without looking at any result on them. Use them only ONCE, for the
# final number of a model that was changed after seeds 0-9 were seen.
TILES_HOLDOUT_CSV = ROOT / "splits" / "tiles_holdout.csv"
HOLDOUT_SEEDS = range(10, 15)

TILE_DEG = 2
BUFFER_KM = 16.0
TARGET = {"train": 0.70, "val": 0.15, "test": 0.15}
FRAC_TOL = 0.01
DEPTH_TOL_M = 150.0
SHALLOW_M = -1000.0
SHALLOW_TOL = 0.02
SEEDS = range(5)
MIN_VALIDFRAC = 0.5

ROLE_UNLABELLED, ROLE_TRAIN, ROLE_VAL, ROLE_TEST, ROLE_BUFFER = -1, 0, 1, 2, 3
ROLE_OF = {"train": ROLE_TRAIN, "val": ROLE_VAL, "test": ROLE_TEST}


# ------------------------------------------------------------------ cell grid
def load_labels():
    """depth grid, labelled-cell mask and the grid transform."""
    with rasterio.open(DATA / "depth_480m.tif") as src:
        depth, transform = src.read(1), src.transform
    with rasterio.open(DATA / "validfrac_480m.tif") as src:
        frac = src.read(1)
    return depth, (frac >= MIN_VALIDFRAC) & np.isfinite(depth), transform


def cell_lonlat(transform, shape):
    rows, cols = np.indices(shape)
    return transform.c + transform.a * (cols + 0.5), transform.f + transform.e * (rows + 0.5)


def tile_id(lon_min, lat_min):
    """e.g. lon_min=-22, lat_min=16 -> 'W22N16' (south-west corner of the tile)."""
    ew = "W" if lon_min < 0 else "E"
    ns = "S" if lat_min < 0 else "N"
    return f"{ew}{abs(int(lon_min)):02d}{ns}{abs(int(lat_min)):02d}"


def tile_corner(lon, lat):
    return (np.floor(lon / TILE_DEG) * TILE_DEG).astype(int), (np.floor(lat / TILE_DEG) * TILE_DEG).astype(int)


# ------------------------------------------------------------- building tiles
def _draw(rng, counts, depth_sum, shallow_n, n_total):
    """One random assignment; returns the split array or None if it fails a check."""
    split = np.full(len(counts), "train", dtype=object)
    perm = rng.permutation(len(counts))
    k = 0
    for name in ("test", "val"):
        got = 0.0
        while got < TARGET[name] - FRAC_TOL and k < len(perm):
            split[perm[k]] = name
            got += counts[perm[k]] / n_total
            k += 1

    stats = {}
    for name in TARGET:
        sel = split == name
        n = counts[sel].sum()
        if abs(n / n_total - TARGET[name]) > FRAC_TOL:
            return None
        stats[name] = (depth_sum[sel].sum() / n, shallow_n[sel].sum() / n)
    for name in ("val", "test"):
        if abs(stats[name][0] - stats["train"][0]) > DEPTH_TOL_M:
            return None
        if abs(stats[name][1] - stats["train"][1]) > SHALLOW_TOL:
            return None
    return split


def build_tiles(seeds=SEEDS, path=TILES_CSV, max_tries=200_000):
    """Assign tiles for the given seeds and write them to `path`. Refuses to overwrite an existing file:
    the split is frozen."""
    if path.exists():
        raise FileExistsError(f"{path} exists; the split is frozen. Delete it by hand only if you really mean to.")
    depth, labelled, transform = load_labels()
    lon, lat = cell_lonlat(transform, depth.shape)
    lo0, la0 = tile_corner(lon[labelled], lat[labelled])
    d = depth[labelled].astype("float64")

    keys, inv, counts = np.unique(np.stack([lo0, la0], 1), axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    depth_sum = np.bincount(inv, d, len(keys))
    shallow_n = np.bincount(inv, (d > SHALLOW_M).astype(float), len(keys))
    n_total = counts.sum()

    splits = {}
    for seed in seeds:
        rng = np.random.default_rng(seed)
        for _ in range(max_tries):
            split = _draw(rng, counts, depth_sum, shallow_n, n_total)
            if split is not None:
                splits[seed] = split
                break
        else:
            raise RuntimeError(f"seed {seed}: no valid assignment in {max_tries} tries")

    path.parent.mkdir(exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["tile_id", "lon_min", "lat_min", "n_labelled", "mean_depth_m"] + [f"seed{s}" for s in seeds])
        for i, (lo, la) in enumerate(keys):
            w.writerow([tile_id(lo, la), lo, la, counts[i], round(depth_sum[i] / counts[i], 1)]
                       + [splits[s][i] for s in seeds])
    print(f"wrote {path} ({len(keys)} tiles, {n_total:,} labelled cells)")


# ---------------------------------------------------------------- using tiles
def read_tiles():
    """Tile table; confirmation (5-9) and holdout (10-14) seeds are merged in by tile_id when their files exist."""
    with open(TILES_CSV, newline="") as fh:
        tiles = list(csv.DictReader(fh))
    for path in (TILES_CONFIRM_CSV, TILES_HOLDOUT_CSV):
        if path.exists():
            with open(path, newline="") as fh:
                extra = {r["tile_id"]: r for r in csv.DictReader(fh)}
            for t in tiles:
                t.update({k: v for k, v in extra[t["tile_id"]].items() if k.startswith("seed")})
    return tiles


def _km_to_tile(lon, lat, lon_min, lat_min):
    """Distance (km) from points to a tile rectangle; local flat-earth approximation (fine at 16 km)."""
    dx = np.maximum(np.maximum(lon_min - lon, lon - (lon_min + TILE_DEG)), 0) * 111.32 * np.cos(np.radians(lat))
    dy = np.maximum(np.maximum(lat_min - lat, lat - (lat_min + TILE_DEG)), 0) * 110.57
    return np.hypot(dx, dy)


def load_roles(seed=0, buffer_km=BUFFER_KM):
    """int8 grid: -1 unlabelled, 0 train, 1 val, 2 test, 3 train cell dropped by the buffer."""
    depth, labelled, transform = load_labels()
    lon, lat = cell_lonlat(transform, depth.shape)
    lo0, la0 = tile_corner(lon, lat)

    role = np.full(depth.shape, ROLE_UNLABELLED, dtype="int8")
    held_out = []
    for t in read_tiles():
        r = ROLE_OF[t[f"seed{seed}"]]
        tlo, tla = int(t["lon_min"]), int(t["lat_min"])
        role[labelled & (lo0 == tlo) & (la0 == tla)] = r
        if r != ROLE_TRAIN:
            held_out.append((tlo, tla))

    tr = role == ROLE_TRAIN
    lo, la = lon[tr], lat[tr]
    near = np.zeros(lo.size, bool)
    for tlo, tla in held_out:
        near |= _km_to_tile(lo, la, tlo, tla) < buffer_km
    idx = np.flatnonzero(tr)[near]
    role.flat[idx] = ROLE_BUFFER
    return role


def random_roles(seed=0):
    """Random cell-level 70/15/15 split of the labelled cells, no buffer (hypothesis 4 only)."""
    depth, labelled, _ = load_labels()
    role = np.full(depth.shape, ROLE_UNLABELLED, dtype="int8")
    idx = np.flatnonzero(labelled)
    u = np.random.default_rng(seed).random(idx.size)
    role.flat[idx] = np.where(u < TARGET["train"], ROLE_TRAIN,
                              np.where(u < TARGET["train"] + TARGET["val"], ROLE_VAL, ROLE_TEST))
    return role


def summary(seed=0):
    depth, labelled, _ = load_labels()
    role = load_roles(seed)
    n = labelled.sum()
    parts = []
    for name, r in [("train", ROLE_TRAIN), ("val", ROLE_VAL), ("test", ROLE_TEST), ("buffer", ROLE_BUFFER)]:
        sel = role == r
        parts.append(f"{name} {sel.sum():,} ({sel.sum() / n:.1%}, mean depth {depth[sel].mean():.0f} m)")
    print(f"seed {seed}: " + " | ".join(parts))


if __name__ == "__main__":
    import sys

    if "--confirm" in sys.argv:  # python -m src.split --confirm   -> splits/tiles_confirm.csv (seeds 5-9)
        build_tiles(CONFIRM_SEEDS, TILES_CONFIRM_CSV)
        seeds = CONFIRM_SEEDS
    elif "--holdout" in sys.argv:  # python -m src.split --holdout -> splits/tiles_holdout.csv (seeds 10-14)
        build_tiles(HOLDOUT_SEEDS, TILES_HOLDOUT_CSV)
        seeds = []  # do not even print summaries of the holdout seeds
    else:
        build_tiles()
        seeds = SEEDS
    for s in seeds:
        summary(s)
