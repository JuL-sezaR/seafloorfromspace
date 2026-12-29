"""
Material for the live demo and the slides (22 December). Nothing here is a new result: every number comes from a model
or an experiment that already exists in the repo, re-drawn for people to look at.

    map     whole-area layers for the map viewer: ridge prediction, GEBCO, area of applicability, interval width
    tiles   seed-0 test tiles: classical method, ridge + 1x1 MLP (retrained, S7 settings) and the ship soundings
    reveal  frames and numbers for the S4 animation (a tile's error as soundings are revealed)
    html    demo/index.html from the files above and demo/viewer.html
    gif     figures/s4_reveal.gif

    uv run python demo_build.py map tiles reveal html gif

Intermediate arrays go to results/demo_*.npz (git-ignored). Seeds 10-14 (the holdout) are never loaded: tile roles come from splits/tiles.csv, and splits/tiles_holdout.csv is not opened.
"""
import base64
import json
import sys
import zlib
from pathlib import Path

import numpy as np

from src.evaluate import RESULTS

NODATA = -32768
OUT = Path("demo")


def to_i16(a, scale=1.0):
    """float array -> int16 with NODATA for NaN (values are clipped to the int16 range)."""
    a = np.asarray(a, dtype="float64") * scale
    out = np.full(a.shape, NODATA, dtype="int16")
    ok = np.isfinite(a)
    out[ok] = np.clip(np.rint(a[ok]), -32767, 32767).astype("int16")
    return out


def pack(arrays: dict) -> str:
    """{name: array} -> one base64 string of zlib-compressed little-endian bytes, plus the layout to read it back."""
    blobs, layout, pos = [], [], 0
    for name, a in arrays.items():
        a = np.ascontiguousarray(a)
        b = a.astype(a.dtype.newbyteorder("<")).tobytes()
        layout.append({"name": name, "dtype": a.dtype.name, "shape": list(a.shape), "offset": pos, "bytes": len(b)})
        blobs.append(b)
        pos += len(b)
    raw = zlib.compress(b"".join(blobs), 9)
    return json.dumps({"layout": layout, "data": base64.b64encode(raw).decode("ascii")})


# ------------------------------------------------------------------------------------------ map
STEP = 4                   # same grid as experiments.prediction_map (every 4th cell, ~1.9 km)
FLAG_LAND, FLAG_SHIPS, FLAG_OUTSIDE = 1, 2, 4


def build_map():
    from scipy.ndimage import distance_transform_edt

    from experiments import aoa
    from experiments.bootstrap_tiles import tiles_of
    from experiments.conformal import BINS, SAMPLING, band_of
    from src.dataset import FEATURES, load_cells
    from src.linear_baseline import read
    from src.split import CONFIRM_SEEDS, ROLE_TEST, ROLE_TRAIN, SEEDS, load_labels, load_roles

    z = np.load(RESULTS / "prediction_map_grid.npz")          # written by experiments.prediction_map
    pred, ext = z["pred"], z["extent"]
    depth, labelled, t = load_labels()
    land = (read("land_mask_480m.tif") > 0.5)[::STEP, ::STEP]
    gebco = read("gebco_480m.tif")[::STEP, ::STEP]
    lab = labelled[::STEP, ::STEP]

    # area of applicability on this grid: the E40 rule, one reference draw of 60,000 labelled cells
    cells = load_cells()
    X = np.column_stack([cells[f] for f in FEATURES]).astype("float64")
    w = depth.shape[1]
    ctile = tiles_of(cells["row"].astype("int64") * w + cells["col"], w, t)
    # experiments.aoa draws its map reference after the seed 0-9 checks have used the same generator; replay those
    # draws (they depend only on array sizes) so this is the very reference behind the published E40 map
    rng = np.random.default_rng(0)
    for seed in (*SEEDS, *CONFIRM_SEEDS):
        role = load_roles(seed)[cells["row"], cells["col"]]
        n_test = int((role == ROLE_TEST).sum())        # = the seed's prediction file size (checked against gebco_reference.json)
        rng.choice(int((role == ROLE_TRAIN).sum()), aoa.N_REF, replace=False)
        rng.choice(aoa.N_REF, 3000, replace=False)
        rng.choice(n_test, min(aoa.N_TEST, n_test), replace=False)
    ref = rng.choice(len(X), aoa.N_REF, replace=False)
    di_of, thr, _ = aoa.fit_aoa(X[ref], ctile[ref], rng)
    aoa.STEP = STEP
    R, C, ocean, Xm, ok = aoa.map_features(t, depth.shape)
    assert R.shape == pred.shape, (R.shape, pred.shape)
    dim = np.full(len(Xm), np.nan)
    dim[ok] = di_of(Xm[ok])
    di = np.full(R.shape, np.nan)
    di[ocean] = dim
    published = json.loads((RESULTS / "aoa.json").read_text())["map"]
    assert abs(thr - published["threshold"]) < 1e-3, f"AOA threshold {thr} differs from the published {published['threshold']}"
    print(f"AOA threshold {thr:.3f}, outside {(dim[ok] > thr).mean():.1%} "
          f"(E40 map: {published['threshold']:.3f}, {published['share_outside']:.1%})")

    # 90% interval half-width: distance to the nearest labelled cell -> band -> mean half-width over seeds 0-9
    conf = json.loads((RESULTS / "conformal.json").read_text())["mean_half_width_by_band"]
    half_by_band = np.array([conf[k] for k in ("16-30", "30-50", "50-100", ">=100")])
    dist = distance_transform_edt(~labelled, sampling=SAMPLING)[::STEP, ::STEP]
    half = half_by_band[band_of(np.maximum(dist, BINS[0][0]))]

    sea = np.isfinite(pred)
    flags = (land * FLAG_LAND + lab * FLAG_SHIPS + (di > thr) * FLAG_OUTSIDE).astype("uint8")
    arrays = {"pred": to_i16(np.minimum(pred, 0)), "gebco": to_i16(np.where(sea, np.minimum(gebco, 0), np.nan)),
              "di": to_i16(di, 1000), "half": to_i16(np.where(sea, half, np.nan)),
              "dist": to_i16(np.where(sea, dist, np.nan), 10), "flags": flags}
    meta = {"extent": [float(v) for v in ext], "shape": list(pred.shape), "aoa_threshold": float(thr),
            "share_outside": float((dim[ok] > thr).mean()), "half_by_band_m": half_by_band.tolist(),
            "positive_share": float((pred[sea] > 0).mean())}
    np.savez_compressed(RESULTS / "demo_map.npz", meta=np.array(json.dumps(meta)), **arrays)
    print({k: v.nbytes // 1024 for k, v in arrays.items()}, "KiB raw", meta)


# ------------------------------------------------------------------------------------------ tiles
MIN_LABELLED = 10_000      # tiles with fewer ship cells are left out: there is too little to compare


def build_tiles():
    import torch

    import src.cnn as cnn
    from experiments.independent_soundings import features_at
    from experiments.s4_sparse_soundings import _bases_for
    from experiments.s7_ensemble import _ctx
    from experiments.s_common import draw_samples, fit_ridge
    from src.linear_baseline import read
    import csv

    from src.split import ROLE_TEST, TILES_CSV, load_roles

    c = _ctx()
    cells, depth, t = c["cells"], c["depth"], c["transform"]
    role_grid = load_roles(0)
    role = role_grid[cells["row"], cells["col"]]
    tr, _, te = draw_samples(role, 0)
    ridge = fit_ridge(c["X"], c["y"], tr)
    ridge_g = cnn.ridge_grid(cells, role, 0, depth.shape)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("training the 1x1 MLP on seed 0 (S7 settings) on", device, flush=True)
    _, _, epochs, _, net = cnn.train_one("residual", 0, c["x_raw"], depth, role_grid, ridge_g, t, device,
                                         cnn.MAX_EPOCHS, return_model=True, arch="pointwise", train_seed=0)
    print("epochs:", epochs, flush=True)

    with open(TILES_CSV, newline="") as fh:        # development seeds only; the holdout file is never opened
        tiles = [(int(x["lon_min"]), int(x["lat_min"])) for x in csv.DictReader(fh) if x["seed0"] == "test"]
    wins = cnn.tile_windows(t, depth.shape, tiles)
    keep = [(tl, w) for tl, w in zip(tiles, wins)
            if int((role_grid[w[0]:w[1], w[2]:w[3]] == ROLE_TEST).sum()) >= MIN_LABELLED]
    tiles, wins = [k[0] for k in keep], [k[1] for k in keep]
    x_norm = np.nan_to_num((c["x_raw"] - net["mu"]) / net["sd"]).astype("float32")
    corr = cnn.predict_tiles(net["model"], x_norm, wins, device, margin=net["half"]) * net["t_sd"] + net["t_mu"]

    rr = np.concatenate([np.repeat(np.arange(w[0], w[1]), w[3] - w[2]) for w in wins])
    cc = np.concatenate([np.tile(np.arange(w[2], w[3]), w[1] - w[0]) for w in wins])
    X = features_at(rr, cc, t)
    ok = np.isfinite(X[:, :9]).all(1) & np.isfinite(X[:, 11])
    ridge_all = np.full(rr.size, np.nan)
    ridge_all[ok] = ridge.predict(X[ok].astype("float32"))
    base1 = _bases_for(0)[1]["baseline1"]
    land = read("land_mask_480m.tif") > 0.5

    arrays, meta, pos = {}, [], 0
    for k, ((lo, la), (r0, r1, c0, c1)) in enumerate(zip(tiles, wins)):
        n = (r1 - r0) * (c1 - c0)
        rid = ridge_all[pos:pos + n].reshape(r1 - r0, c1 - c0)
        pos += n
        sea = ~land[r0:r1, c0:c1]
        truth = np.where(role_grid[r0:r1, c0:c1] == ROLE_TEST, depth[r0:r1, c0:c1], np.nan)
        classical = np.where(sea, base1[r0:r1, c0:c1], np.nan)
        mlp = np.where(sea, rid + corr[r0:r1, c0:c1], np.nan)
        m = np.isfinite(truth) & np.isfinite(mlp) & np.isfinite(classical)
        def rm(p):
            return float(np.sqrt(np.mean((p[m] - truth[m]) ** 2)))
        meta.append({"lon": lo, "lat": la, "n": int(m.sum()), "rmse_classical": rm(classical), "rmse_mlp": rm(mlp),
                     "rmse_ridge": rm(rid), "rows": r1 - r0, "cols": c1 - c0})
        for name, a in (("truth", truth), ("classical", classical), ("mlp", mlp)):
            arrays[f"t{k}_{name}"] = to_i16(a)
        print(f"tile ({lo},{la}): {m.sum():,} ship cells; classical {meta[-1]['rmse_classical']:.0f}, ridge "
              f"{meta[-1]['rmse_ridge']:.0f}, ridge + MLP {meta[-1]['rmse_mlp']:.0f} m", flush=True)

    # does the retrained network agree with the S7 run it stands in for?
    saved = np.load(RESULTS / "s7_preds.npz")
    ref_idx = np.asarray(saved["s0_te"])
    ref = saved["s0_te_mlp"].astype("float64")
    y = cells["depth"][ref_idx].astype("float64")
    mine = np.full(ref_idx.size, np.nan)
    for tl, (r0, r1, c0, c1) in enumerate(wins):
        sel = (cells["row"][ref_idx] >= r0) & (cells["row"][ref_idx] < r1) & (cells["col"][ref_idx] >= c0) & \
              (cells["col"][ref_idx] < c1)
        rows, cols = cells["row"][ref_idx][sel] - r0, cells["col"][ref_idx][sel] - c0
        mine[sel] = arrays[f"t{tl}_mlp"][rows, cols].astype("float64")
    g = np.isfinite(mine) & (mine != NODATA)
    saved_rmse, mine_rmse = (float(np.sqrt(np.mean((v[g] - y[g]) ** 2))) for v in (ref, mine))
    print(f"check on {g.sum():,} test cells in the kept tiles: S7 saved MLP RMSE {saved_rmse:.1f} m, "
          f"retrained here {mine_rmse:.1f} m")
    assert abs(saved_rmse - mine_rmse) < 2.0, "retrained MLP no longer matches the saved S7 run; the page text says it does"
    np.savez_compressed(RESULTS / "demo_tiles.npz", meta=np.array(json.dumps(meta)), **arrays)
    (RESULTS / "demo_tiles_check.json").write_text(json.dumps({"mlp_rmse_retrained_m": mine_rmse, "mlp_rmse_saved_s7_m": saved_rmse}))


# ------------------------------------------------------------------------------------------ S4 animation
GIF_TILE = (-16, 26)        # seed-0 test tile with a full-width ship line and the largest ridge error
REVEAL_KS = (0, 1, 2, 3, 5, 7, 10, 15, 20, 30, 40, 50, 70, 100, 150, 200, 300, 400, 600, 1000)
C_SCATTER, C_TRACK, C_BASE = "#00897b", "#7a3e9d", "#6b7280"    # validated with the dataviz script
ERR_LIM = 600.0


def _track_order(rr, cc):
    """Indices of the longest run of consecutive cells along one row, ordered from its middle outwards."""
    o = np.lexsort((cc, rr))
    r, c = rr[o], cc[o]
    br = np.flatnonzero((np.diff(r) != 0) | (np.diff(c) != 1)) + 1
    st, en = np.concatenate(([0], br)), np.concatenate((br, [len(r)]))
    k = int(np.argmax(en - st))
    run = o[st[k]:en[k]]
    return run[np.argsort(np.abs(np.arange(run.size) - run.size // 2), kind="stable")]


def reveal_states():
    """The S4 tile: cells, reveal orders and state(pattern, k) -> (error map values, revealed indices, rmse). Seed 0."""
    import src.cnn as cnn
    from experiments.s4_sparse_soundings import _bases_for, _ctx, gp_correct
    from src.split import ROLE_TEST

    c = _ctx()
    role, grids = _bases_for(0)
    r0, r1, c0, c1 = cnn.tile_windows(c["transform"], c["depth"].shape, [GIF_TILE])[0]
    rr, cc = np.nonzero(role[r0:r1, c0:c1] == ROLE_TEST)
    rr, cc = rr + r0, cc + c0
    truth = c["depth"][rr, cc].astype("float64")
    base = grids["ridge"][rr, cc].astype("float64")
    resid = truth - base
    xy = np.column_stack([cc * c["dx"], rr * c["dy"]])
    s4 = json.loads((RESULTS / "s4_sparse_soundings.json").read_text())
    params = {"scatter": s4["params_chosen"]["Ridge | scatter"][0], "track": s4["params_chosen"]["Ridge | track"][0]}
    order = {"scatter": np.random.default_rng(7).permutation(rr.size), "track": _track_order(rr, cc)}
    print("track run length:", order["track"].size, "cells;", "GP (length km, noise):", params)

    def state(pattern, k):
        rev = order[pattern][:min(k, order[pattern].size)]
        keep = np.ones(rr.size, bool)
        keep[rev] = False
        corr = np.zeros(rr.size)
        if rev.size:
            corr[keep] = gp_correct(xy[rev], resid[rev], xy[keep], *params[pattern])
        err = np.where(keep, base + corr - truth, np.nan)
        return err, rev, float(np.sqrt(np.nanmean(err ** 2)))

    return state, order, rr, cc, (r0, r1, c0, c1), params, s4


def build_gif():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from PIL import Image

    state, order, rr, cc, (r0, r1, c0, c1), params, s4 = reveal_states()
    cache = {(p, k): state(p, k) for p in order for k in REVEAL_KS}
    curve = {p: [cache[(p, k)][2] for k in REVEAL_KS] for p in order}
    mean_ref = {p: [s4["monotone_k2"][f"Ridge | {p}"]["mean_rmse_by_K"][str(k)] for k in (0, 10, 30, 100, 300, 1000)]
                for p in order}
    print("tile RMSE at K=0 / 100 / 1000:", {p: [round(curve[p][REVEAL_KS.index(k)]) for k in (0, 100, 1000)] for p in order})

    cmap = LinearSegmentedColormap.from_list("err", ["#1f5fa8", "#cfd4da", "#d9731a"])
    cmap.set_bad("#f1f3f5")
    shape = (r1 - r0, c1 - c0)
    xpos = lambda k: max(k, 0.6)
    frames, durations = [], []
    for fi, k in enumerate(REVEAL_KS):
        fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
        fig.text(0.035, 0.945, "Soundings inside a test tile correct the gravity model", fontsize=21,
                 fontweight="bold", va="center")
        fig.text(0.035, 0.895, "One held-out tile (seed 0, 16°W 26°N). Ridge prediction plus a Gaussian-process "
                 "correction fitted to the revealed soundings.", fontsize=12.5, color="0.35", va="center")
        for j, (pattern, title, colour) in enumerate((("scatter", "Scattered soundings", C_SCATTER),
                                                       ("track", "One ship line", C_TRACK))):
            err, rev, rm = cache[(pattern, k)]
            ax = fig.add_axes([0.035 + 0.29 * j, 0.31, 0.27, 0.48])
            img = np.full(shape, np.nan)
            img[rr - r0, cc - c0] = err
            ax.imshow(img, cmap=cmap, vmin=-ERR_LIM, vmax=ERR_LIM, interpolation="nearest")
            ax.scatter(cc[rev] - c0, rr[rev] - r0, s=9 if pattern == "scatter" else 4, c="#111827",
                       edgecolors="white", linewidths=0.4 if pattern == "scatter" else 0, zorder=3)
            ax.set_xticks([]), ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.plot([0, 1], [1.018, 1.018], transform=ax.transAxes, color=colour, lw=5, solid_capstyle="butt",
                    clip_on=False)
            ax.text(0, 1.045, title, transform=ax.transAxes, fontsize=14, fontweight="bold", va="bottom")
            ax.text(0.5, -0.07, f"{rm:.0f} m", transform=ax.transAxes, fontsize=30, fontweight="bold",
                    ha="center", va="top")
            ax.text(0.5, -0.20, "RMSE on the unrevealed soundings", transform=ax.transAxes, fontsize=11,
                    color="0.4", ha="center", va="top")
        cax = fig.add_axes([0.035, 0.085, 0.56, 0.018])
        grad = np.linspace(-1, 1, 256)[None]
        cax.imshow(grad, aspect="auto", cmap=cmap, extent=(-ERR_LIM, ERR_LIM, 0, 1))
        cax.set_yticks([])
        cax.set_xticks([-ERR_LIM, 0, ERR_LIM], ["600 m too deep", "0", "600 m too shallow"], fontsize=10.5)
        cax.get_xticklabels()[0].set_ha("left")
        cax.get_xticklabels()[-1].set_ha("right")
        for sp in cax.spines.values():
            sp.set_visible(False)
        cax.tick_params(length=0)

        ch = fig.add_axes([0.70, 0.31, 0.27, 0.48])
        for pattern, colour in (("scatter", C_SCATTER), ("track", C_TRACK)):
            ch.plot([xpos(v) for v in (0, 10, 30, 100, 300, 1000)], mean_ref[pattern], color=colour, lw=1.2,
                    ls=":", alpha=0.8)
            n = fi + 1
            size = order[pattern].size                      # a ship line cannot reveal more cells than it has
            ch.plot([xpos(min(v, size)) for v in REVEAL_KS[:n]], curve[pattern][:n], color=colour, lw=2.6)
            ch.scatter([xpos(min(k, size))], [curve[pattern][fi]], s=60, color=colour, zorder=4, edgecolors="white")
        ch.axhline(curve["scatter"][0], color=C_BASE, lw=1.2, ls="--")
        ch.text(3000, curve["scatter"][0] + 12, "ridge alone", fontsize=10.5, color=C_BASE, va="bottom", ha="right")
        ch.set_xscale("log")
        ch.set_xlim(0.5, 3500)
        ch.set_ylim(0, 100 * np.ceil(max(max(v) for v in curve.values()) / 100 + 0.2))
        ch.set_xticks([0.6, 1, 10, 100, 1000], ["0", "1", "10", "100", "1000"])
        ch.minorticks_off()
        ch.set_xlabel("soundings revealed (K)")
        ch.set_ylabel("RMSE (m)")
        ch.yaxis.grid(True, color="0.92")
        ch.set_axisbelow(True)
        ch.spines[["top", "right"]].set_visible(False)
        ch.text(0.0, 1.02, "Solid: this tile\nDotted: mean of all tiles and seeds (S4)", transform=ch.transAxes,
                fontsize=10.5, color="0.35", va="bottom", linespacing=1.4)
        ys = {p: curve[p][fi] for p in order}
        gap = 70                                            # data units; keeps the two end labels apart
        hi = max(ys, key=ys.get)
        for pattern in order:
            if fi == 0:
                continue                                    # both curves start on the same point: no labels yet
            y = ys[pattern]
            if abs(ys["scatter"] - ys["track"]) < gap:
                y += gap / 2 if pattern == hi else -gap / 2
            ch.text(xpos(min(REVEAL_KS[fi], order[pattern].size)) * 1.18, y, pattern, fontsize=11, va="center",
                    color="0.15")
        fig.text(0.835, 0.185, f"K = {k}", fontsize=34, fontweight="bold", ha="center", va="center")
        capped = k > order["track"].size
        fig.text(0.835, 0.115, "soundings revealed in this tile" if not capped else
                 f"scattered: K soundings. Ship line: all {order['track'].size} of its cells", fontsize=11,
                 color="0.4", ha="center", va="center")
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB"))
        durations.append(1500 if fi == 0 else 4000 if fi == len(REVEAL_KS) - 1 else 450)
        plt.close(fig)
    pal = [f.quantize(colors=192, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f in frames]
    path = Path("figures") / "s4_reveal.gif"
    pal[0].save(path, save_all=True, append_images=pal[1:], duration=durations, loop=0, optimize=True)
    print(f"saved {path} ({path.stat().st_size / 1e6:.1f} MB, {len(frames)} frames)")


# ------------------------------------------------------------------------------------------ page
def quant(a, step=10):
    """int16 depth-like array -> the same array in `step` units (NODATA kept); the page multiplies back."""
    return np.where(a == NODATA, NODATA, np.rint(a / step)).astype("int16")


def build_html():
    m, t = np.load(RESULTS / "demo_map.npz"), np.load(RESULTS / "demo_tiles.npz")
    map_arrays = {"pred": quant(m["pred"]), "gebco": quant(m["gebco"]), "dist": quant(m["dist"]),
                  "half": m["half"], "flags": m["flags"]}              # int16 first, the uint8 last (alignment)
    tile_arrays = {k: quant(t[k]) for k in t.files if k != "meta"}
    data = (f"const DATA = {{map: {pack(map_arrays)}, map_meta: {m['meta']}, tiles: {pack(tile_arrays)}, "
            f"tiles_meta: {t['meta']}}};")
    template = (OUT / "viewer.html").read_text(encoding="utf-8")
    assert "/*__DATA__*/" in template, "demo/viewer.html has lost its /*__DATA__*/ placeholder"
    check = json.loads((RESULTS / "demo_tiles_check.json").read_text())
    data += f"\nconst CHECK = {json.dumps(check)};"
    page = template.replace("/*__DATA__*/", data)
    (OUT / "index.html").write_text(page, encoding="utf-8")
    print(f"saved {OUT / 'index.html'} ({len(page) / 1e6:.1f} MB)")


if __name__ == "__main__":
    steps = sys.argv[1:]
    if "map" in steps:
        build_map()
    if "tiles" in steps:
        build_tiles()
    if "gif" in steps:
        build_gif()
    if "html" in steps:
        build_html()
