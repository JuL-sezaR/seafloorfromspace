"""Local experiment (report notes 6.4): how does tile size change the classical linear baseline's test error?

The frozen split (splits/tiles.csv, 2 degree tiles) is NOT touched; tiles here are built in memory with
the same rules (70/15/15 of labelled cells +-1%, depth-balanced val/test, 16 km buffer, seeds 0-4).
Buffer uses a Euclidean distance transform at the mid latitude (approximate, fine for a comparison).

Run: python -m experiments.tile_size   (~15 min; results are in docs/report_notes.md 6.4)
"""
import numpy as np
import rasterio
from scipy.ndimage import distance_transform_edt

from src.evaluate import metrics, print_table, summarize_runs
from src.linear_baseline import fit_predict
from src.split import (DATA, DEPTH_TOL_M, FRAC_TOL, ROLE_BUFFER, ROLE_TEST, ROLE_TRAIN, ROLE_VAL,
                       SEEDS, SHALLOW_M, SHALLOW_TOL, TARGET, cell_lonlat, load_labels)

BUFFER_KM = 16.0
SIZES = (2.0, 1.0, 0.5)
KM_X = 0.4787 * np.cos(np.radians(21.5))
KM_Y = 0.4787

depth, labelled, t = load_labels()
depth = depth.astype("float64")
lon, lat = cell_lonlat(t, depth.shape)
with rasterio.open(DATA / "grav_bp_480m.tif") as s:
    g = s.read(1).astype("float64")


def assign(size, seed, max_tries=200_000):
    tx = np.floor(lon / size).astype(int)
    ty = np.floor(lat / size).astype(int)
    key = (tx - tx.min()) * 10_000 + (ty - ty.min())
    keys, inv, counts = np.unique(key[labelled], return_inverse=True, return_counts=True)
    d = depth[labelled]
    dsum = np.bincount(inv, d)
    shal = np.bincount(inv, (d > SHALLOW_M).astype(float))
    N = counts.sum()
    rng = np.random.default_rng(seed)
    for _ in range(max_tries):
        perm = rng.permutation(len(keys))
        split = np.zeros(len(keys), int)
        k = 0
        for which, name in ((ROLE_TEST, "test"), (ROLE_VAL, "val")):
            got = 0.0
            # small tiles: fill up to the target itself, otherwise train ends just above 71%
            stop = TARGET[name] - FRAC_TOL if size >= 1 else TARGET[name]
            while got < stop and k < len(perm):
                split[perm[k]] = which
                got += counts[perm[k]] / N
                k += 1
        ok = True
        st = {}
        for r, name in ((ROLE_TRAIN, "train"), (ROLE_VAL, "val"), (ROLE_TEST, "test")):
            n = counts[split == r].sum()
            if abs(n / N - TARGET[name]) > FRAC_TOL:
                ok = False
                break
            st[r] = (dsum[split == r].sum() / n, shal[split == r].sum() / n)
        if ok and all(abs(st[r][0] - st[ROLE_TRAIN][0]) <= DEPTH_TOL_M and
                      abs(st[r][1] - st[ROLE_TRAIN][1]) <= SHALLOW_TOL for r in (ROLE_VAL, ROLE_TEST)):
            break
    else:
        raise RuntimeError(f"size {size} seed {seed}: no valid assignment")

    # role per cell; held-out AREA = whole val/test tiles (labelled or not)
    tile_role = dict(zip(keys, split))
    role = np.full(depth.shape, -1, dtype="int8")
    role[labelled] = split[inv]
    held_keys = keys[split != ROLE_TRAIN]
    held_area = np.isin(key, held_keys)
    dist = distance_transform_edt(~held_area, sampling=(KM_Y, KM_X))
    role[(role == ROLE_TRAIN) & (dist < BUFFER_KM)] = ROLE_BUFFER
    return role


rows = {}
per_seed, far_share = {}, {}
for size in SIZES:
    runs = {"trend only": [], "trend + k * g_bp": []}
    far = []
    for seed in SEEDS:
        role = assign(size, seed)
        test = role == ROLE_TEST
        p = fit_predict(depth, role, t, g)
        runs["trend only"].append(metrics(depth[test], p["sounding trend only"][test]))
        runs["trend + k * g_bp"].append(metrics(depth[test], p["sounding trend + k * g_bp"][test]))
        dist_train = distance_transform_edt(role != ROLE_TRAIN, sampling=(KM_Y, KM_X))
        far.append(np.mean(dist_train[test] > 60))
        dropped = (role == ROLE_BUFFER).sum() / ((role == ROLE_BUFFER) | (role == ROLE_TRAIN)).sum()
        print(f"size {size} deg seed {seed}: test RMSE {runs['trend + k * g_bp'][-1]['rmse']:.0f} m, "
              f"buffer drops {dropped:.0%} of train, test cells >60 km from train {far[-1]:.0%}", flush=True)
    for name, r in runs.items():
        rows[f"{size:g} deg tiles, {name}"] = summarize_runs(r)
        per_seed[f"{size:g} deg tiles, {name}"] = r
    far_share[f"{size:g} deg"] = [float(x) for x in far]
    print(f"  mean share of test cells >60 km from any train cell: {np.mean(far):.0%}\n", flush=True)

print("\nTEST cells, seeds 0-4 (mean +/- std)")
print_table(rows)

from src.evaluate import save_runs
save_runs("tile_size", per_seed, seeds=list(SEEDS), share_test_cells_beyond_60km=far_share)
