"""
Review 19 (post hoc, 22 Dec 2026). Networks that predict depth directly from all 12 inputs.

Reviewers noted that the networks of the report only correct the error of ridge regression and do not see the maps of
the surroundings, so "the choice of model matters less than geology" was not tested for a network on equal terms.
Here the same two networks (src.cnn: 1x1 MLP and U-Net) predict depth itself from the 12 inputs of ridge regression and
LightGBM plus two masks for missing sediment and age. Patches, loss, optimiser, schedule and early stopping are those
of src.cnn.train_one. Nothing is tuned.

Splits: tile seeds 0-9, holdout seeds 10-14 (post hoc, after the holdout run) and the three latitude bands of
experiments/leave_region_out.py (MLP: mean of three training seeds, U-Net: one run, as for the correction networks).

Reading fixed before running (rules of the report): "better" than ridge = lower RMSE in every seed; "supported" = at
least 8 of 10 seeds and mean gain > SD of the gain. If a direct network is better than or supported against ridge, the
statement "no model is better than ridge regression" is changed. If not, the statement also covers direct networks.

train() below repeats src.cnn.train_one with the inputs kept on the GPU one channel at a time, because the 14 full
grids do not fit into the memory of our machine several times over. "check" reruns the ridge + MLP correction of seed 4
with it and must give the saved 251.4 m.

    python -m experiments.review19_direct_networks grids   # writes the input grids to the folder $GRIDS
    python -m experiments.review19_direct_networks check
    python -m experiments.review19_direct_networks mlp     # -> results/review19_direct_mlp.json
    python -m experiments.review19_direct_networks unet    # -> results/review19_direct_unet.json
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import rasterio
import torch

import src.cnn as cnn
from experiments.leave_region_out import FOLDS, band_roles
from src.dataset import FEATURES, SMOOTH_KM, _gradients, _load_crop, _smooth, load_cells
from src.evaluate import RESULTS, metrics
from src.features import bandpass
from src.split import (CONFIRM_SEEDS, DATA, HOLDOUT_SEEDS, ROLE_TEST, ROLE_TRAIN, ROLE_VAL, SEEDS, TILE_DEG,
                       load_labels, load_roles, read_tiles)

ARCH = {"mlp": "pointwise", "unet": "unet"}
BAND_OFFSETS = {"mlp": (0, 100, 200), "unet": (0,)}
GRIDS = Path(os.environ.get("GRIDS", "."))
PAD = 40                       # 32 cells of context plus up to 7 cells to reach a multiple of 8
HALF = cnn.HALF


def tif(name):
    with rasterio.open(DATA / name) as src:
        return src.read(1).astype("float32")


def write_grids():
    """The 12 inputs on every cell of the grid, compared with the saved cells, then the masks of missing values."""
    depth, _, t = load_labels()
    shape = depth.shape
    del depth
    lat = t.f + t.e * (np.arange(shape[0]) + 0.5)
    lon = t.c + t.a * (np.arange(shape[1]) + 0.5)
    at = lambda da: da.interp(lat=lat, lon=lon, method="linear").values.astype("float32")
    with np.load(DATA / "cells_480m.npz") as z:
        row, col = z["row"], z["col"]
        ref = {f: z[f] for f in FEATURES}
    grav, vgg = _load_crop("grav"), _load_crop("vgg")
    make = {"grav": lambda: at(grav), "grav_bp": lambda: at(bandpass(grav)), "grav_dx": lambda: at(_gradients(grav)[0]),
            "grav_dy": lambda: at(_gradients(grav)[1]), "vgg": lambda: at(vgg), "vgg_s20": lambda: at(_smooth(vgg, 20)),
            "sed": lambda: tif("sed_480m.tif"), "age": lambda: tif("age_480m.tif"),
            "dist_coast": lambda: tif("dist_coast_km_480m.tif")}
    for k in SMOOTH_KM:
        make[f"grav_s{k}"] = lambda k=k: at(_smooth(grav, k))
    for i, f in enumerate(FEATURES):
        g = make[f]()
        a, b = g[row, col], ref[f]
        assert g.shape == shape and np.array_equal(np.isnan(a), np.isnan(b))
        print(f"{f:10s} largest difference to the saved cells {np.nanmax(np.abs(a - b)):.5f} "
              f"(SD of the input {np.nanstd(b):.3f})", flush=True)
        np.save(GRIDS / f"in_{i:02d}.npy", g)
        if f in ("sed", "age"):
            np.save(GRIDS / f"in_{len(FEATURES) + (f == 'age'):02d}.npy", np.isnan(g).astype("float32"))
        del g


def train(paths, target, role, seed, tiles, transform, device, arch, train_seed=None):
    """src.cnn.train_one (default settings) with the normalised inputs held on the GPU. Returns the prediction grid."""
    ts = seed if train_seed is None else train_seed
    torch.manual_seed(ts)
    rng = np.random.default_rng(ts)
    tr_mask = role == ROLE_TRAIN
    h, w = role.shape
    x = torch.empty((len(paths), h + 2 * PAD, w + 2 * PAD), device=device)
    for i, p in enumerate(paths):
        c = np.load(p) if isinstance(p, (str, Path)) else p.copy()
        mu, sd = np.float32(np.nanmean(c[tr_mask])), np.float32(np.nanstd(c[tr_mask]))
        c -= mu
        c /= sd if sd != 0 else np.float32(1)
        x[i] = torch.from_numpy(np.pad(np.nan_to_num(c, copy=False), PAD, mode="reflect")).to(device)
        del c
    t_mu, t_sd = float(np.nanmean(target[tr_mask])), float(np.nanstd(target[tr_mask]))
    tg = torch.from_numpy(np.pad(np.nan_to_num(((target - t_mu) / t_sd).astype("float32")), PAD)).to(device)
    rl = torch.from_numpy(np.pad(role, PAD, constant_values=-1).astype("int8")).to(device)
    off = torch.arange(-HALF, HALF, device=device)
    dr, dc = torch.meshgrid(off, off, indexing="ij")

    def batch(rows, cols, which, augment=False):
        r = torch.as_tensor(rows, device=device)[:, None, None] + PAD + dr
        c = torch.as_tensor(cols, device=device)[:, None, None] + PAD + dc
        xb, t, m = x[:, r, c].permute(1, 0, 2, 3), tg[r, c], (rl[r, c] == which).float()
        if augment:
            k = int(torch.randint(0, 4, (1,)))
            xb, t, m = (torch.rot90(a, k, dims=(-2, -1)) for a in (xb, t, m))
            if torch.rand(1) < 0.5:
                xb, t, m = (torch.flip(a, dims=(-1,)) for a in (xb, t, m))
        return xb, t, m

    tr_r, tr_c = np.nonzero(tr_mask)
    va_r, va_c = np.nonzero(role == ROLE_VAL)
    vi = rng.choice(va_r.size, min(cnn.N_VAL_PATCHES, va_r.size), replace=False)
    model = cnn.ARCHS[arch](cin=len(paths)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cnn.LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    amp = lambda: torch.autocast(device_type=device.type, enabled=device.type == "cuda")
    best, best_state, bad = np.inf, None, 0
    for epoch in range(cnn.MAX_EPOCHS):
        model.train()
        for _ in range(cnn.STEPS_PER_EPOCH):
            i = rng.integers(0, tr_r.size, cnn.BATCH)
            xb, t, m = batch(tr_r[i], tr_c[i], ROLE_TRAIN, augment=True)
            with amp():
                loss = cnn.masked_mse(model(xb).float(), t, m)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        model.eval()
        se, n = 0.0, 0.0
        with torch.no_grad():
            for k in range(0, vi.size, 256):
                xb, t, m = batch(va_r[vi[k:k + 256]], va_c[vi[k:k + 256]], ROLE_VAL)
                with amp():
                    p = model(xb).float()
                se += float((((p - t) * t_sd) ** 2 * m).sum())
                n += float(m.sum())
        val = np.sqrt(se / n)
        sched.step(val)
        if val < best - 0.5:
            best, bad = val, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if bad >= cnn.PATIENCE:
            break
    model.load_state_dict(best_state)
    model.eval()
    out = np.full((h, w), np.nan, dtype="float32")
    with torch.no_grad():
        for r0, r1, c0, c1 in cnn.tile_windows(transform, (h, w), tiles):
            R0, R1, C0, C1 = r0 - HALF, r1 + HALF, c0 - HALF, c1 + HALF
            R1 += (-(R1 - R0)) % 8
            C1 += (-(C1 - C0)) % 8
            with amp():
                p = model(x[:, R0 + PAD:R1 + PAD, C0 + PAD:C1 + PAD][None]).float()[0].cpu().numpy()
            out[r0:r1, c0:c1] = p[HALF:HALF + r1 - r0, HALF:HALF + c1 - c0]
    del x, tg, rl
    torch.cuda.empty_cache()
    return out * t_sd + t_mu, float(best), epoch + 1, cnn.n_params(model)


def test_tiles(seed):
    return [(int(q["lon_min"]), int(q["lat_min"])) for q in read_tiles() if q[f"seed{seed}"] == "test"]


def score(depth, pred, role):
    test = role == ROLE_TEST
    return metrics(depth[test].astype("float64"), pred[test].astype("float64"))


def check(device):
    depth, _, t = load_labels()
    d32 = depth.astype("float32")
    cells = load_cells()
    role = load_roles(4)
    ridge = cnn.ridge_grid(cells, role[cells["row"], cells["col"]], 4, depth.shape)
    del cells
    chans = [tif(n) for n in cnn.INPUTS + cnn.GEOLOGY]
    chans += [np.isnan(c).astype("float32") for c in chans if np.isnan(c).any()]
    pred, best, epochs, _ = train(chans, d32 - ridge, role, 4, test_tiles(4), t, device, "pointwise")
    print(f"check, ridge + MLP seed 4: {score(d32, pred + ridge, role)['rmse']:.1f} m in {epochs} epochs "
          "(saved: 251.4 m in 7 epochs)")


def main():
    mode = sys.argv[1]
    if mode == "grids":
        return write_grids()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if mode == "check":
        return check(device)
    out_file = RESULTS / f"review19_direct_{mode}.json"
    depth, labelled, t = load_labels()
    d32 = depth.astype("float32")
    paths = [GRIDS / f"in_{i:02d}.npy" for i in range(len(FEATURES) + 2)]
    out = {"tiles": {}, "bands": {}}
    for seed in list(SEEDS) + list(CONFIRM_SEEDS) + list(HOLDOUT_SEEDS):
        t0 = time.time()
        role = load_roles(seed)
        pred, best, epochs, out["n_params"] = train(paths, d32, role, seed, test_tiles(seed), t, device, ARCH[mode])
        out["tiles"][seed] = {**score(d32, pred, role), "val_rmse": best, "epochs": epochs}
        print(f"{mode} seed {seed}: test {out['tiles'][seed]['rmse']:.1f} m, val {best:.0f} m, {epochs} epochs, "
              f"{time.time() - t0:.0f} s", flush=True)
        out_file.write_text(json.dumps(out, indent=1))
    for k, (fold, band) in enumerate(FOLDS.items()):
        role = band_roles(depth, labelled, t, band, seed=k)
        tiles = [(lo, la) for lo in range(-30, -8, TILE_DEG) for la in range(band[0], band[1], TILE_DEG)]
        out["bands"][fold] = []
        for offset in BAND_OFFSETS[mode]:
            t0 = time.time()
            pred, best, epochs, _ = train(paths, d32, role, k, tiles, t, device, ARCH[mode], train_seed=k + offset)
            out["bands"][fold].append({**score(d32, pred, role), "val_rmse": best, "epochs": epochs,
                                       "train_seed": k + offset})
            print(f"{mode} {fold} (training seed {k + offset}): {out['bands'][fold][-1]['rmse']:.1f} m, {epochs} "
                  f"epochs, {time.time() - t0:.0f} s", flush=True)
            out_file.write_text(json.dumps(out, indent=1))
    print("saved", out_file)


if __name__ == "__main__":
    main()
