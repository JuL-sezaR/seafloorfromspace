"""
CNN: a small U-Net on 64x64-cell (~31 km) patches of gravity anomaly + vertical gravity gradient.

Two variants, same network and protocol:
  direct    predicts depth itself (the proposal's design)
  residual  predicts the error of the ridge model (src.tabular_models), so
            final depth = ridge prediction + U-Net correction. Ridge carries the long wavelengths a
            31 km patch cannot see; the U-Net only has to learn the local, gravity-shaped part.

Protocol (per seed of the frozen split):
  * Inputs are normalised with mean/std over TRAIN cells. Inputs are used everywhere (they are
    satellite data); labels only from train cells.
  * Training patches are centred on random train cells; the loss is masked to train cells inside
    the patch, so validation/test/buffer labels never enter the loss.
  * Random flips and 90-degree rotations (both inputs are rotation-invariant scalar fields).
  * Early stopping on validation RMSE (fixed set of validation patches, masked to validation cells).
  * Test: the network is fully convolutional and runs on each whole test tile plus a 32-cell margin
    of inputs; every test cell is scored with src.evaluate.

    python -m src.cnn                 # both variants, seeds 0-4 (GPU recommended)
    python -m src.cnn --quick         # seed 0 only, few epochs (smoke test)
    python -m src.cnn --geology       # residual U-Net + distance to coast, sediment, age channels
                                      # (+ 0/1 'missing' channels for sediment and age)
    python -m src.cnn --geology --no-sediment   # same, but GlobSed removed from ridge AND channels
"""
import argparse
import time

import numpy as np
import rasterio
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.dataset import FEATURES, load_cells
from src.evaluate import metrics, print_table, save_runs, summarize_runs
from src.split import (CONFIRM_SEEDS, DATA, ROLE_TEST, ROLE_TRAIN, ROLE_VAL, SEEDS, TILE_DEG, load_labels, load_roles,
                       read_tiles)
from src.tabular_models import TRAIN_SAMPLE, VAL_SAMPLE, make_ridge, sample

PATCH = 64
HALF = PATCH // 2
INPUTS = ("grav_480m.tif", "vgg_480m.tif")
GEOLOGY = ("dist_coast_km_480m.tif", "sed_480m.tif", "age_480m.tif")
RIDGE_ALPHA = 0.01
BATCH = 64
STEPS_PER_EPOCH = 150
MAX_EPOCHS = 40
PATIENCE = 6
N_VAL_PATCHES = 1500
LR = 1e-3


# ------------------------------------------------------------------ network
class Block(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class UNet(nn.Module):
    """3 down-sampling levels: input size must be a multiple of 8."""

    def __init__(self, cin=2, base=32):
        super().__init__()
        ch = [base, base * 2, base * 4, base * 8]
        self.down = nn.ModuleList([Block(cin, ch[0]), Block(ch[0], ch[1]), Block(ch[1], ch[2])])
        self.mid = Block(ch[2], ch[3])
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[i + 1], ch[i], 2, stride=2) for i in (2, 1, 0)])
        self.dec = nn.ModuleList([Block(ch[i] * 2, ch[i]) for i in (2, 1, 0)])
        self.out = nn.Conv2d(ch[0], 1, 1)

    def forward(self, x):
        skips = []
        for blk in self.down:
            x = blk(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)
        x = self.mid(x)
        for up, dec, skip in zip(self.up, self.dec, reversed(skips)):
            x = dec(torch.cat([up(x), skip], dim=1))
        return self.out(x)[:, 0]


class PointwiseMLP(nn.Module):
    """Same inputs and output as the U-Net, but every layer is a 1x1 convolution: the prediction for a cell
    depends only on the input channels at that cell (no spatial context). Used for E25."""

    def __init__(self, cin=2, width=128, layers=3):
        super().__init__()
        mods, c = [], cin
        for _ in range(layers):
            mods += [nn.Conv2d(c, width, 1), nn.BatchNorm2d(width), nn.ReLU(inplace=True)]
            c = width
        self.body = nn.Sequential(*mods)
        self.out = nn.Conv2d(c, 1, 1)

    def forward(self, x):
        return self.out(self.body(x))[:, 0]


class ConvStack(nn.Module):
    """n3 layers of 3x3 convolutions (width channels) followed by 1x1 layers: a cell's output depends on the
    inputs within (2 * n3 + 1) x (2 * n3 + 1) cells around it. Used for E37 (receptive-field sweep)."""

    def __init__(self, cin=2, width=128, n3=1, n1=2):
        super().__init__()
        mods, c = [], cin
        for _ in range(n3):
            mods += [nn.Conv2d(c, width, 3, padding=1), nn.BatchNorm2d(width), nn.ReLU(inplace=True)]
            c = width
        for _ in range(n1):
            mods += [nn.Conv2d(c, width, 1), nn.BatchNorm2d(width), nn.ReLU(inplace=True)]
            c = width
        self.body = nn.Sequential(*mods)
        self.out = nn.Conv2d(c, 1, 1)

    def forward(self, x):
        return self.out(self.body(x))[:, 0]


ARCHS = {"unet": UNet, "pointwise": PointwiseMLP, "conv": ConvStack}


def n_params(model):
    return sum(p.numel() for p in model.parameters())


# ------------------------------------------------------------------ data
def load_inputs(names=INPUTS):
    """Input channels; for every channel with gaps (age on the margin and land, some sediment) a 0/1
    'missing' channel is appended. Gaps stay NaN here and become 0 after normalisation in train_one."""
    arrs, masks = [], []
    for name in names:
        with rasterio.open(DATA / name) as src:
            a = src.read(1).astype("float32")
        arrs.append(a)
        if np.isnan(a).any():
            masks.append(np.isnan(a).astype("float32"))
    return np.stack(arrs + masks)


def ridge_grid(cells, role_cells, seed, shape, features=FEATURES):
    """Ridge trained exactly as in src.tabular_models; predictions on all labelled cells, NaN elsewhere."""
    X = np.column_stack([cells[f] for f in features]).astype("float32")
    y = cells["depth"].astype("float64")
    rng = np.random.default_rng(seed)
    tr = sample(np.flatnonzero(role_cells == ROLE_TRAIN), TRAIN_SAMPLE, rng)
    sample(np.flatnonzero(role_cells == ROLE_VAL), VAL_SAMPLE, rng)  # keep the RNG stream identical
    model = make_ridge(RIDGE_ALPHA).fit(X[tr], y[tr])
    g = np.full(shape, np.nan, dtype="float32")
    g[cells["row"], cells["col"]] = model.predict(X)
    return g


class PatchSampler:
    """Holds padded grids on the GPU and cuts batches of patches around given centre cells."""

    def __init__(self, x, target, role, device, half=HALF):
        pad = ((half, half), (half, half))
        self.x = torch.from_numpy(np.stack([np.pad(c, pad, mode="reflect") for c in x])).to(device)
        self.t = torch.from_numpy(np.pad(np.nan_to_num(target), pad)).to(device)
        self.role = torch.from_numpy(np.pad(role, pad, constant_values=-1).astype("int8")).to(device)
        off = torch.arange(-half, half, device=device)
        self.dr, self.dc = torch.meshgrid(off, off, indexing="ij")
        self.device = device
        self.half = half

    def batch(self, rows, cols, which, augment=False):
        r = torch.as_tensor(rows, device=self.device)[:, None, None] + self.half + self.dr
        c = torch.as_tensor(cols, device=self.device)[:, None, None] + self.half + self.dc
        x = self.x[:, r, c].permute(1, 0, 2, 3)          # (B, C, P, P)
        t = self.t[r, c]
        m = (self.role[r, c] == which).float()
        if augment:
            k = int(torch.randint(0, 4, (1,)))
            x, t, m = (torch.rot90(a, k, dims=(-2, -1)) for a in (x, t, m))
            if torch.rand(1) < 0.5:
                x, t, m = (torch.flip(a, dims=(-1,)) for a in (x, t, m))
        return x, t, m


def masked_mse(pred, t, m):
    return ((pred - t) ** 2 * m).sum() / m.sum().clamp(min=1)


# ------------------------------------------------------------------ training
def predict_tiles(model, x_norm, tiles_rc, device, margin=HALF):
    """Run the network on whole tiles (+ margin of input context); returns a full grid of normalised predictions."""
    h, w = x_norm.shape[1:]
    out = np.full((h, w), np.nan, dtype="float32")
    model.eval()
    with torch.no_grad():
        for r0, r1, c0, c1 in tiles_rc:
            R0, R1, C0, C1 = r0 - margin, r1 + margin, c0 - margin, c1 + margin
            R1 += (-(R1 - R0)) % 8
            C1 += (-(C1 - C0)) % 8
            pad = ((max(0, -R0), max(0, R1 - h)), (max(0, -C0), max(0, C1 - w)))
            win = x_norm[:, max(R0, 0):min(R1, h), max(C0, 0):min(C1, w)]
            win = np.stack([np.pad(c, pad, mode="reflect") for c in win])
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                p = model(torch.from_numpy(win)[None].to(device)).float()[0].cpu().numpy()
            out[r0:r1, c0:c1] = p[r0 - R0:r1 - R0, c0 - C0:c1 - C0]
    return out


def tile_windows(transform, shape, which_tiles):
    h, w = shape
    rc = []
    for lo, la in which_tiles:
        c0 = int(round((lo - transform.c) / transform.a))
        c1 = int(round((lo + TILE_DEG - transform.c) / transform.a))
        r0 = int(round((la + TILE_DEG - transform.f) / transform.e))
        r1 = int(round((la - transform.f) / transform.e))
        rc.append((max(r0, 0), min(r1, h), max(c0, 0), min(c1, w)))
    return rc


def train_one(variant, seed, x_raw, depth, role, ridge, transform, device, max_epochs, patch=PATCH, batch=BATCH,
              return_model=False, arch="unet", train_seed=None, arch_kwargs=None, lr=LR):
    """patch: patch size in cells (multiple of 8); batch: patches per step (scale it so batch * patch^2 stays
    comparable when the patch size changes). return_model=True also returns a dict with the trained network and
    the train-tile normalisation, so the model can be applied to another region (apply_model).
    arch: "unet" (default) or "pointwise" (1x1 MLP, same patches, loss, schedule and early stopping).
    train_seed: seed of weight initialisation, patch sampling and augmentation (default: the split seed, as in
    every run before E30). arch_kwargs / lr: architecture and learning-rate settings (defaults as before)."""
    half = patch // 2
    ts = seed if train_seed is None else train_seed
    torch.manual_seed(ts)
    rng = np.random.default_rng(ts)
    train = role == ROLE_TRAIN

    mu = np.array([np.nanmean(c[train]) for c in x_raw], dtype="float32")[:, None, None]
    sd = np.array([np.nanstd(c[train]) for c in x_raw], dtype="float32")[:, None, None]
    sd[sd == 0] = 1.0
    x_norm = np.nan_to_num((x_raw - mu) / sd).astype("float32")  # gaps -> train mean

    target = depth - ridge if variant == "residual" else depth
    t_mu, t_sd = float(np.nanmean(target[train])), float(np.nanstd(target[train]))
    target_n = ((target - t_mu) / t_sd).astype("float32")

    sampler = PatchSampler(x_norm, target_n, role, device, half)
    vchunk = max(16, int(256 * (PATCH / patch) ** 2))  # validation patches per forward pass
    tr_r, tr_c = np.nonzero(train)
    va_r, va_c = np.nonzero(role == ROLE_VAL)
    vi = rng.choice(va_r.size, min(N_VAL_PATCHES, va_r.size), replace=False)

    model = ARCHS[arch](cin=x_raw.shape[0], **(arch_kwargs or {})).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    # reference on the same validation patches: a network that predicts nothing new
    # (direct: the train mean depth; residual: zero correction = ridge alone)
    se0, n0 = 0.0, 0.0
    for k in range(0, vi.size, vchunk):
        j = vi[k:k + vchunk]
        _, t, m = sampler.batch(va_r[j], va_c[j], ROLE_VAL)
        zero = -t_mu / t_sd if variant == "residual" else 0.0
        se0 += float((((zero - t) * t_sd) ** 2 * m).sum())
        n0 += float(m.sum())
    history = {"train_rmse": [], "val_rmse": [], "lr": [], "reference_val_rmse": float(np.sqrt(se0 / n0))}

    best, best_state, bad, best_epoch = np.inf, None, 0, 0
    for epoch in range(max_epochs):
        model.train()
        tr_se = torch.zeros((), device=device)
        for _ in range(STEPS_PER_EPOCH):
            i = rng.integers(0, tr_r.size, batch)
            x, t, m = sampler.batch(tr_r[i], tr_c[i], ROLE_TRAIN, augment=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                loss = masked_mse(model(x).float(), t, m)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tr_se += loss.detach()

        model.eval()
        se, n = 0.0, 0.0
        with torch.no_grad():
            for k in range(0, vi.size, vchunk):
                j = vi[k:k + vchunk]
                x, t, m = sampler.batch(va_r[j], va_c[j], ROLE_VAL)
                with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                    p = model(x).float()
                se += float((((p - t) * t_sd) ** 2 * m).sum())
                n += float(m.sum())
        val_rmse = np.sqrt(se / n)
        history["train_rmse"].append(float(np.sqrt(float(tr_se) / STEPS_PER_EPOCH)) * t_sd)
        history["val_rmse"].append(float(val_rmse))
        history["lr"].append(opt.param_groups[0]["lr"])
        sched.step(val_rmse)
        if val_rmse < best - 0.5:
            best, bad, best_epoch = val_rmse, 0, epoch + 1
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if bad >= PATIENCE:
            break
    model.load_state_dict(best_state)
    history["best_epoch"] = best_epoch

    test_tiles = [(int(t_["lon_min"]), int(t_["lat_min"])) for t_ in read_tiles() if t_[f"seed{seed}"] == "test"]
    p_n = predict_tiles(model, x_norm, tile_windows(transform, depth.shape, test_tiles), device, margin=half)
    pred = p_n * t_sd + t_mu
    if variant == "residual":
        pred = pred + ridge
    if return_model:
        extra = dict(model=model, mu=mu, sd=sd, t_mu=t_mu, t_sd=t_sd, variant=variant, half=half,
                     n_params=n_params(model))
        return pred, best, epoch + 1, history, extra
    return pred, best, epoch + 1, history


def apply_model(extra, x_raw, ridge, device):
    """Apply a trained U-Net (from train_one(..., return_model=True)) to the whole grid of another region,
    using the normalisation of the region it was trained on."""
    x_norm = np.nan_to_num((x_raw - extra["mu"]) / extra["sd"]).astype("float32")
    h, w = x_norm.shape[1:]
    p_n = predict_tiles(extra["model"], x_norm, [(0, h, 0, w)], device, margin=extra["half"])
    pred = p_n * extra["t_sd"] + extra["t_mu"]
    return pred + ridge if extra["variant"] == "residual" else pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="seed 0, 3 epochs")
    ap.add_argument("--geology", action="store_true",
                    help="residual U-Net with distance to coast, sediment and age as extra channels "
                         "(results/cnn_geology.json)")
    ap.add_argument("--no-sediment", action="store_true",
                    help="with --geology: drop GlobSed sediment from BOTH the ridge base and the U-Net "
                         "channels (results/cnn_geology_nosed.json)")
    ap.add_argument("--patch", type=int, default=PATCH,
                    help="patch size in cells (multiple of 8). With a non-default size the run uses seeds 0-9 and "
                         "a batch of 64*(64/patch)^2 patches, and writes results/cnn_geology_patch<N>.json")
    args = ap.parse_args()
    if args.no_sediment and not args.geology:
        ap.error("--no-sediment is only used together with --geology")
    if args.patch != PATCH and not args.geology:
        ap.error("--patch is only used together with --geology")
    if args.patch % 8:
        ap.error("--patch must be a multiple of 8")
    batch = max(4, int(round(BATCH * (PATCH / args.patch) ** 2)))
    ridge_features = [f for f in FEATURES if not (args.no_sediment and f == "sed")]
    geology = tuple(g for g in GEOLOGY if not (args.no_sediment and g.startswith("sed")))
    print("ridge features:", ridge_features)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, torch.cuda.get_device_name(0) if device.type == "cuda" else "")

    seeds = [0] if args.quick else list(SEEDS)
    if args.patch != PATCH and not args.quick:
        seeds = list(SEEDS) + list(CONFIRM_SEEDS)
    max_epochs = 3 if args.quick else MAX_EPOCHS
    depth, _, transform = load_labels()
    depth = depth.astype("float32")
    x_raw = load_inputs(INPUTS + geology if args.geology else INPUTS)
    print("input channels:", x_raw.shape[0], INPUTS + geology if args.geology else INPUTS)
    cells = load_cells()

    if args.no_sediment:
        variants = [("residual", "U-Net residual + geology, no sediment")]
        out_name, ridge_name = "cnn_geology_nosed", "Ridge (no sediment)"
    elif args.geology:
        variants = [("residual", "U-Net residual + geology channels")]
        out_name, ridge_name = "cnn_geology", "Ridge (all)"
        if args.patch != PATCH:
            variants = [("residual", f"U-Net residual + geology, patch {args.patch}")]
            out_name = f"cnn_geology_patch{args.patch}"
    else:
        variants = [("direct", "U-Net direct (grav+VGG)"), ("residual", "U-Net residual on ridge")]
        out_name, ridge_name = "cnn", "Ridge (all)"
    runs = {ridge_name: [], **{name: [] for _, name in variants}}
    histories = {v: {} for v, _ in variants}
    for seed in seeds:
        role = load_roles(seed)
        role_cells = role[cells["row"], cells["col"]]
        ridge = ridge_grid(cells, role_cells, seed, depth.shape, ridge_features)
        test = role == ROLE_TEST
        runs[ridge_name].append(metrics(depth[test], ridge[test]))
        for variant, name in variants:
            t0 = time.time()
            pred, val_rmse, epochs, hist = train_one(variant, seed, x_raw, depth, role, ridge, transform, device,
                                                     max_epochs, patch=args.patch, batch=batch)
            histories[variant][str(seed)] = hist
            runs[name].append(metrics(depth[test], pred[test]))
            print(f"seed {seed} {variant:8s}: val RMSE {val_rmse:.0f} m, test RMSE {runs[name][-1]['rmse']:.0f} m "
                  f"({epochs} epochs, {time.time() - t0:.0f} s)", flush=True)
        print(f"seed {seed} {ridge_name} test RMSE {runs[ridge_name][-1]['rmse']:.0f} m", flush=True)

    print(f"\nTEST cells, seeds {seeds[0]}-{seeds[-1]}")
    print_table({k: summarize_runs(v) for k, v in runs.items()})
    if not args.quick:
        save_runs(out_name, runs, seeds=seeds, history=histories)
        for name in list(runs)[1:]:
            d = np.array([x["rmse"] - z["rmse"] for x, z in zip(runs[name], runs[ridge_name])])
            print(f"paired {name} - {ridge_name}: {d.mean():+.1f} m (per seed {' '.join(f'{v:+.0f}' for v in d)})")


if __name__ == "__main__":
    main()
