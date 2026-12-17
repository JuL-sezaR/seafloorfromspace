"""
E47. Which inputs does the per-cell correction (ridge + 1x1 MLP) use? (plan in docs/report_notes.md 7.38, written
before running; descriptive).

Per block-split seed 0-9: ridge + 1x1 MLP retrained with the E25 settings (training seed = split seed). Grouped
permutation importance on 200,000 sampled validation cells: one MLP input channel (with its missing-value mask)
is shuffled across the sampled cells, the ridge prediction is kept, and the increase in RMSE of ridge + MLP is
recorded. Groups: gravity, VGG, distance to coast, sediment, age. Compared with E35 (results/importance.json).

    python -m experiments.correction_importance     # -> results/correction_importance.json
"""
import json
import time

import numpy as np
import torch

import src.cnn as cnn
from src.dataset import load_cells
from src.evaluate import RESULTS, metrics
from src.split import CONFIRM_SEEDS, ROLE_TEST, ROLE_VAL, SEEDS, load_labels, load_roles

N_VAL = 200_000
GROUP_OF_CHANNEL = ["gravity", "VGG", "distance to coast", "sediment", "age"]  # cnn.INPUTS + cnn.GEOLOGY order
GROUPS = ["gravity", "VGG", "distance to coast", "sediment", "age"]


def channel_groups(x_raw):
    """Group name of every channel, masks included (load_inputs appends a mask for each channel with gaps)."""
    base = len(GROUP_OF_CHANNEL)
    with_gaps = [i for i in range(base) if np.isnan(x_raw[i]).any()]
    assert x_raw.shape[0] == base + len(with_gaps)
    return GROUP_OF_CHANNEL + [GROUP_OF_CHANNEL[i] for i in with_gaps]


@torch.no_grad()
def mlp_predict(extra, x_cells, ridge_cells, device):
    """Ridge + MLP correction for cells given as (N, C) raw inputs (the 1x1 network needs no neighbours)."""
    model = extra["model"].eval()
    xn = np.nan_to_num((x_cells - extra["mu"][:, 0, 0]) / extra["sd"][:, 0, 0]).astype("float32")
    out = []
    for k in range(0, xn.shape[0], 50_000):
        xb = torch.from_numpy(xn[k:k + 50_000, :, None, None]).to(device)
        out.append(model(xb).float().cpu().numpy()[:, 0, 0])
    return np.concatenate(out) * extra["t_sd"] + extra["t_mu"] + ridge_cells


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    depth, _, t = load_labels()
    d32 = depth.astype("float32")
    cells = load_cells()
    x_raw = cnn.load_inputs(cnn.INPUTS + cnn.GEOLOGY)
    groups = channel_groups(x_raw)
    print("channels:", groups)
    saved = [r["rmse"] for r in json.load(open(RESULTS / "context_vs_pointwise.json"))["runs"]
             ["Ridge + pointwise MLP (1x1)"]]
    seeds = list(SEEDS) + list(CONFIRM_SEEDS)
    perm = {g: [] for g in GROUPS}
    test_rmse, base_val, direct_check = [], [], []
    for i, seed in enumerate(seeds):
        t0 = time.time()
        role = load_roles(seed)
        ridge = cnn.ridge_grid(cells, role[cells["row"], cells["col"]], seed, depth.shape)
        pred, best, ep, _, extra = cnn.train_one("residual", seed, x_raw, d32, role, ridge, t, device,
                                                 cnn.MAX_EPOCHS, return_model=True, arch="pointwise")
        test = role == ROLE_TEST
        test_rmse.append(metrics(depth[test].astype("float64"), pred[test].astype("float64"))["rmse"])

        rng = np.random.default_rng(1000 + seed)
        vr, vc = np.nonzero(role == ROLE_VAL)
        j = rng.choice(vr.size, min(N_VAL, vr.size), replace=False)
        vr, vc = vr[j], vc[j]
        xv = x_raw[:, vr, vc].T.copy()
        yv = depth[vr, vc].astype("float64")
        rv = ridge[vr, vc].astype("float64")
        base = rmse(mlp_predict(extra, xv, rv, device), yv)
        base_val.append(base)

        # the direct per-cell prediction must agree with the tiled prediction of train_one on test cells
        tr_, tc_ = np.nonzero(test)
        k = rng.choice(tr_.size, min(20_000, tr_.size), replace=False)
        direct = mlp_predict(extra, x_raw[:, tr_[k], tc_[k]].T.copy(), ridge[tr_[k], tc_[k]].astype("float64"), device)
        direct_check.append(float(np.max(np.abs(direct - pred[tr_[k], tc_[k]]))))

        for g in GROUPS:
            ch = [c for c, name in enumerate(groups) if name == g]
            xp = xv.copy()
            order = rng.permutation(xv.shape[0])
            xp[:, ch] = xp[order][:, ch]
            perm[g].append(rmse(mlp_predict(extra, xp, rv, device), yv) - base)
        print(f"seed {seed}: test {test_rmse[-1]:.1f} (saved {saved[i]:.1f}), val {base:.1f}, "
              + ", ".join(f"{g} {perm[g][-1]:+.0f}" for g in GROUPS)
              + f", direct check {direct_check[-1]:.2f} m ({ep} epochs, {time.time() - t0:.0f} s)", flush=True)

    e35 = json.load(open(RESULTS / "importance.json"))["permutation"]
    print("\npermutation importance (RMSE increase on validation cells, m), mean ± std over seeds 0-9")
    print(f"  {'group':18s} {'ridge + MLP':>14s} {'ridge (E35)':>14s} {'LightGBM (E35)':>15s}")
    for g in GROUPS:
        print(f"  {g:18s} {np.mean(perm[g]):+8.1f} ± {np.std(perm[g], ddof=1):4.1f} "
              f"{e35['ridge'][g][0]:+10.0f} {e35['lgbm'][g][0]:+13.0f}")
    diffs = np.array(test_rmse) - np.array(saved)
    print(f"\nreproduction: test RMSE minus saved E25, per seed: {' '.join(f'{x:+.1f}' for x in diffs)}")
    out = {"seeds": seeds, "channels": groups, "permutation": {g: perm[g] for g in GROUPS},
           "summary": {g: [float(np.mean(perm[g])), float(np.std(perm[g], ddof=1))] for g in GROUPS},
           "val_rmse": base_val, "test_rmse": test_rmse, "test_minus_saved_e25": diffs.round(2).tolist(),
           "direct_vs_tiled_max_abs_m": direct_check}
    (RESULTS / "correction_importance.json").write_text(json.dumps(out, indent=1))
    print("saved results/correction_importance.json")


if __name__ == "__main__":
    main()
