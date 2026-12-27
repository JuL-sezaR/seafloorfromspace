"""
Figures 1-4 and 6-8 of the report, drawn at their printed size. As report_figures_v14.py, with larger text (8.2-9 pt), kriging in
figure 2 (results/review27_kriging_near.json) and a new layout of figure 4 (maps in one row, the profile over the full width below).
(Figure 5: aegean_figure_v17.py.)

    python -m experiments.report_figures_v17 <1|2|3|4|6|7|8> out.png
Figure 4 needs GRIDS=<folder written by review19_direct_networks grids>; the map is cached there.
"""
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
                     "mathtext.fontset": "stix", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 8.8,
                     "xtick.labelsize": 8.3, "ytick.labelsize": 8.3, "legend.fontsize": 8.4, "axes.linewidth": 0.7,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6})
W = 5.5
GREY, BLUE, RED, GREEN, ORANGE, PURPLE = "#6e6e6e", "#2f6fd0", "#d62828", "#2a9d8f", "#e9a23b", "#7b3fa0"


def canvas(height):
    fig = plt.figure(figsize=(W, height))
    return fig, lambda x, y, w, h: fig.add_axes([x / W, y / height, w / W, h / height])


def despine(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def colorbar(fig, im, cax, label, ticks):
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=ticks)
    cb.set_label(label, labelpad=0.5, fontsize=8.5)
    cb.ax.tick_params(labelsize=8.2, length=1.8, pad=1)
    cb.ax.set_xticklabels([f"{v:g}".replace("-", "−") for v in ticks])
    return cb


def overview_data(step=4, seed=0):
    """Rasters of figure 1 on every 4th cell, read one at a time; thin tracks are kept by pooling, as in teaser_figure.py."""
    import rasterio
    from src.split import ROLE_OF, load_roles, read_tiles

    def read(name):
        with rasterio.open("data/" + name) as src:
            return src.read(1).astype("float32"), src.bounds

    def pooled(grid):
        h, w = grid.shape[0] // step * step, grid.shape[1] // step * step
        blk = grid[:h, :w].reshape(h // step, step, w // step, step)
        out = np.max(np.where(np.isnan(blk), -np.inf, blk), axis=(1, 3))
        return np.where(np.isinf(out), np.nan, out)

    depth, b = read("depth_480m.tif")
    shape = depth.shape
    depth[~(np.nan_to_num(read("validfrac_480m.tif")[0]) >= 0.5)] = np.nan
    n_lab = np.isfinite(depth).sum()
    depth_s = -pooled(-depth)                       # keep the deepest value so tracks stay visible
    del depth
    roles = load_roles(seed).astype("float32")
    share = [float((roles == k).sum() / n_lab) for k in range(4)]
    roles[roles < 0] = np.nan
    roles_s = pooled(roles)
    del roles
    nr, nc = depth_s.shape
    small = {k: read(f)[0][::step, ::step][:nr, :nc] for k, f in (("land", "land_mask_480m.tif"), ("grav", "grav_480m.tif"), ("sed", "sed_480m.tif"))}
    ext = [b.left, b.left + nc * step * (b.right - b.left) / shape[1], b.top - nr * step * (b.top - b.bottom) / shape[0], b.top]
    tiles = [(int(t["lon_min"]), int(t["lat_min"]), int(ROLE_OF[t[f"seed{seed}"]])) for t in read_tiles()]
    return {"depth": depth_s, "grav": small["grav"], "sed": small["sed"], "land": small["land"] > 0.5, "roles": roles_s, "ext": ext,
            "share": share, "tiles": tiles}


def fig1(out):
    d = overview_data()
    left, right, bot, top, gap = 0.40, 0.04, 0.52, 0.17, 0.09
    pw = (W - left - right - 3 * gap) / 4
    mh = pw * 25 / 21
    H = bot + mh + top
    fig, ax_in = canvas(H)
    axes = [ax_in(left + i * (pw + gap), bot, pw, mh) for i in range(4)]
    ocean = ~d["land"]
    panels = [("(a) Measured depth", d["depth"] / 1000, "Blues_r", *np.nanpercentile(d["depth"] / 1000, [1, 99]), "Depth (km)", [-4, -3, -2, -1]),
              ("(b) Gravity", d["grav"], "RdBu_r", -75, 75, "Gravity (mGal)", [-50, 0, 50]),
              ("(c) Sediment", d["sed"] / 1000, "YlOrBr", 0, np.nanpercentile(d["sed"][ocean] / 1000, 99), "Thickness (km)", [0, 3, 6, 9])]
    for ax, (title, a, cmap, lo, hi, unit, ticks) in zip(axes, panels):
        ax.set_facecolor("#e3e3e3" if title.startswith("(a)") else "white")
        ax.imshow(np.where(d["land"], 1.0, np.nan), extent=d["ext"], cmap="Greys", vmin=0, vmax=3, interpolation="nearest", aspect="auto")
        im = ax.imshow(np.where(d["land"], np.nan, a), extent=d["ext"], cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest", aspect="auto")
        ax.set_title(title, loc="left", pad=2.5)
        p = ax.get_position()
        colorbar(fig, im, fig.add_axes([p.x0 + 0.06 * p.width, 0.285 / H, 0.88 * p.width, 0.06 / H]), unit, ticks)
    ax = axes[3]
    colors = [BLUE, "#f0a202", RED, "#111111"]
    for x0, y0, r in d["tiles"]:
        ax.add_patch(Rectangle((x0, y0), 2, 2, facecolor=("#4c9be8", "#f2b134", "#e4572e")[r], alpha=0.18, edgecolor="none", zorder=0.2))
    ax.imshow(np.where(d["land"], 1.0, np.nan), extent=d["ext"], cmap="Greys", vmin=0, vmax=3, interpolation="nearest", aspect="auto", zorder=0.4)
    ax.imshow(d["roles"], extent=d["ext"], cmap=ListedColormap(colors), vmin=-0.5, vmax=3.5, interpolation="nearest", aspect="auto", zorder=0.6)
    for x in np.arange(-30, -8, 2):
        ax.axvline(x, color="0.6", lw=0.3, zorder=0.5)
    for y in np.arange(8, 36, 2):
        ax.axhline(y, color="0.6", lw=0.3, zorder=0.5)
    ax.set_title("(d) Tile split (seed 0)", loc="left", pad=2.5)
    p = ax.get_position()
    handles = [Patch(color=colors[i], label=f"{n} {d['share'][i]:.0%}") for i, n in enumerate(("Train", "Valid.", "Test", "Buffer"))]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(p.x0 + p.width / 2 - 0.002, 0.355 / H), ncol=2, frameon=False,
               fontsize=8.2, handlelength=0.8, handleheight=0.7, handletextpad=0.3, labelspacing=0.2, columnspacing=0.5, borderaxespad=0)
    for i, ax in enumerate(axes):
        ax.set_xlim(d["ext"][0], d["ext"][1])
        ax.set_ylim(d["ext"][2], d["ext"][3])
        ax.set_xticks([-25, -15], ["25°W", "15°W"])
        ax.set_yticks([10, 15, 20, 25, 30], ["10°N", "15°N", "20°N", "25°N", "30°N"] if i == 0 else [])
        ax.tick_params(length=2, pad=1.2)
    fig.savefig(out, dpi=600, facecolor="white")


def fig2(out):
    H = 1.82
    fig, ax_in = canvas(H)
    bot, top = 0.36, 0.18
    h = H - bot - top
    ax = ax_in(0.47, bot, 2.12, h)
    runs = json.load(open("results/split_comparison.json"))["runs"]
    kr = json.load(open("results/review27_kriging_near.json"))
    val = lambda key, kind: np.array([kr[{"block": "tiles", "random": "random"}[kind]][str(s)]["kriging"] for s in range(5)] if key == "Kriging"
                                     else [r["rmse"] for r in runs[f"{key} | {kind}"]])
    for i, (key, col) in enumerate((("Baseline 1", GREY), ("Kriging", PURPLE), ("Ridge (all)", BLUE), ("LightGBM (all)", RED))):
        blk, rnd = val(key, "block"), val(key, "random")
        for b, r in zip(blk, rnd):
            ax.plot([i - 0.17, i + 0.17], [b, r], color=col, lw=0.6, alpha=0.45, zorder=1)
        ax.scatter(np.full(blk.size, i - 0.17), blk, marker="s", s=14, color=col, zorder=2)
        ax.scatter(np.full(rnd.size, i + 0.17), rnd, marker="o", s=16, facecolor="white", edgecolor=col, lw=1, zorder=3)
        ratio = np.mean(blk / rnd)
        ax.text(i, max(blk.max(), rnd.max()) + 40, f"{ratio:.1f}×" if ratio < 10 else f"{ratio:.0f}×", ha="center", va="bottom", color=col, fontsize=9, fontweight="bold")
        print(key, "random", rnd.mean().round(1), "tiles", blk.mean().round(1), "ratio", ratio.round(2))
    ax.set_xticks(range(4), ["S&S*", "Kriging", "Ridge", "LightGBM"])
    ax.set_xlim(-0.55, 3.6)
    ax.set_ylim(0, 1120)
    ax.set_yticks([0, 250, 500, 750, 1000])
    ax.set_ylabel("Test RMSE (m)", labelpad=2)
    ax.set_title("(a) Random versus held-out", loc="left", pad=3)
    ax.legend(handles=[Line2D([], [], marker="s", ls="", color="0.3", ms=4, label="held-out tiles"),
                       Line2D([], [], marker="o", ls="", mfc="white", mec="0.3", ms=4.4, label="random split")],
              loc="upper right", frameon=False, handletextpad=0.2, borderaxespad=0, labelspacing=0.3, bbox_to_anchor=(1.0, 1.02))
    bx = ax_in(3.10, bot, 2.36, h)
    res = json.load(open("results/controlled_leakage.json"))
    cla = json.load(open("results/controlled_leakage_classical.json"))
    d = res["d_km"]
    kri = {str(k): [kr["remove"][str(n)][{0: "0", 0.5: "0.5"}.get(k, f"{k:g}")]["kriging"] for n in range(8)] for k in d}
    x = np.arange(len(d))
    for j, (key, label, col, mk) in enumerate((("classical", "S&S*", GREY, "o"), ("kriging", "Kriging", PURPLE, "D"), ("ridge", "Ridge", BLUE, "s"), ("lgbm", "LightGBM", RED, "^"))):
        dd = [k for k in d if key != "classical" or k <= 32]
        src = {"classical": cla["rmse"], "kriging": kri}.get(key) or res["rmse"][key]
        v = np.array([src[str(k)] for k in dd])
        xx = x[:len(dd)] + (j - 1.5) * 0.08
        bx.errorbar(xx, v.mean(1), yerr=v.std(1, ddof=1), color=col, lw=0, elinewidth=0.7, capsize=1.4, capthick=0.7)
        bx.plot(xx, v.mean(1), color=col, marker=mk, ms=3.6, lw=1.2, label=label)
        print(label, dict(zip(dd, v.mean(1).round(0))))
    bx.set_xticks(x, [f"{k:g}" for k in d])
    bx.set_xlim(-0.35, len(d) - 0.65)
    bx.set_ylim(0, 1000)
    bx.set_yticks([0, 200, 400, 600, 800])
    bx.set_xlabel("Training cells removed within (km)", labelpad=1.5)
    bx.set_ylabel("Test RMSE (m)", labelpad=2)
    bx.set_title("(b) Removing nearby data", loc="left", pad=3)
    bx.legend(loc="upper left", frameon=False, ncol=2, bbox_to_anchor=(0.0, 1.03), handletextpad=0.4, columnspacing=1.2, handlelength=1.6, borderaxespad=0, labelspacing=0.3)
    for a in (ax, bx):
        a.grid(axis="y", color="0.88", lw=0.5)
        a.set_axisbelow(True)
        a.tick_params(length=2, pad=1.5)
        despine(a)
    fig.savefig(out, dpi=600, facecolor="white")


def fig3(out):
    """The classical method is drawn only in (a): its errors are so large that the other models would lie on top of
    each other. (c)-(f) therefore use a linear axis."""
    dt = json.load(open("results/depth_terrain_breakdown.json"))["groups"]
    ex = json.load(open("results/error_breakdown_extended.json"))
    de = json.load(open("results/distance_error.json"))
    models = [("Classical", "linear", "S&S*", GREY, "o"), ("Ridge", "ridge", "Ridge", BLUE, "s"),
              ("LightGBM", "lgbm", "LightGBM", RED, "^"), ("Ridge + MLP", "pointwise", "Ridge + MLP", GREEN, "D"),
              ("Ridge + U-Net", "unet", "Ridge + U-Net", ORANGE, "v")]
    dep = ["<1 km", "1-2 km", "2-3 km", "3-4 km", "4-5 km", ">5 km"]
    dep_t = ["<1", "1–2", "2–3", "3–4", "4–5", ">5"]
    panels = [("(a) Water depth (km)", dep_t, True, lambda m, k: [dt["depth"][b]["models"][m]["mean"] for b in dep]),
              ("(b) Bias by depth (km)", dep_t, False, lambda m, k: [ex["bias_by_depth"][m][b] for b in dep]),
              ("(c) Terrain class", ["Seamount", "Slope", "Flat", "Other"], True,
               lambda m, k: [dt["terrain"][b]["models"][m]["mean"] for b in ("seamount/ridge", "slope/canyon", "abyssal plain", "other")]),
              ("(d) Sediment (km)", ["<0.5", "0.5–1", "1–2", "2–4", ">4"], True, lambda m, k: list(ex["rmse_by"]["sediment"][m].values())),
              ("(e) Gravity error (mGal)", ["<1", "1–2", "2–4", ">4"], True, lambda m, k: list(ex["rmse_by"]["grav_error"][m].values())),
              ("(f) Distance (km)", ["16–30", "30–50", "50–100", "≥100"], True, lambda m, k: de["rmse"][k])]
    H = 2.50
    fig, ax_in = canvas(H)
    left, gap, legend, title, tick = 0.47, 0.45, 0.215, 0.20, 0.20
    pw = (W - left - 0.03 - 2 * gap) / 3
    ph = (H - legend - 2 * (title + tick)) / 2
    for i, (name, ticks, logy, get) in enumerate(panels):
        row, col = divmod(i, 3)
        ax = ax_in(left + col * (pw + gap), H - legend - title - ph - row * (ph + title + tick), pw, ph)
        x = np.array([0, 1.4, 2.4, 3.4]) if i == 2 else np.arange(len(ticks))
        for m, key, label, color, mk in models:
            if i == 0 or m != "Classical":
                ax.plot(x, get(m, key), color=color, marker=mk, ms=3.8, lw=1.2, label=label)
        ax.set_xticks(x, ticks)
        ax.set_xlim(-0.4, x[-1] + 0.4)
        ax.set_title(name, loc="left", pad=2.5)
        if i == 0:
            ax.set_yscale("log")
            ax.set_yticks([200, 500, 1000, 2000], ["200", "500", "1000", "2000"])
            ax.minorticks_off()
            ax.set_ylim(150, 2300)
        elif logy:
            ax.set_ylim(*((200, 430) if i == 5 else (100, 590)))
            ax.set_yticks([200, 300, 400] if i == 5 else [200, 400])
        else:
            ax.axhline(0, color="0.4", lw=0.6)
            ax.set_ylim(-620, 400)
            ax.set_yticks([-500, -250, 0, 250])
        ax.grid(axis="y", color="0.88", lw=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(length=2, pad=1.2)
        despine(ax)
        if col == 0:
            ax.set_ylabel("Test RMSE (m)", labelpad=2)
            ax.yaxis.set_label_coords(-0.232, 0.5)
        elif not logy:
            ax.set_ylabel("Mean error (m)", labelpad=1)
        if i == 0:
            handles = ax.get_legend_handles_labels()
    fig.legend(*handles, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.006), handlelength=1.5,
               columnspacing=1.0, handletextpad=0.35, fontsize=8.6, borderaxespad=0.1)
    fig.savefig(out, dpi=600, facecolor="white")


def ridge_map():
    """Ridge regression over the whole area (every 4th cell) and GEBCO, as in prediction_map_figure.py; cached."""
    folder = Path(os.environ["GRIDS"])
    if not (folder / "ridge_map.npz").exists():
        from src.dataset import FEATURES, load_cells
        from src.linear_baseline import read
        from src.split import load_labels
        from src.tabular_models import TRAIN_SAMPLE, make_ridge, sample
        step = 4
        cells = load_cells()
        y = cells["depth"].astype("float64")
        tr = sample(np.arange(y.size), TRAIN_SAMPLE, np.random.default_rng(0))
        model = make_ridge(0.01).fit(np.column_stack([cells[f][tr] for f in FEATURES]).astype("float32"), y[tr])
        del cells
        _, labelled, t = load_labels()
        lab = labelled[::step, ::step].copy()
        shape = labelled.shape
        land = read("land_mask_480m.tif")[::step, ::step] > 0.5
        gebco = read("gebco_480m.tif")[::step, ::step].astype("float32")
        X = np.column_stack([np.load(folder / f"in_{i:02d}.npy", mmap_mode="r")[::step, ::step][~land] for i in range(len(FEATURES))])
        ok = np.isfinite(X[:, [i for i, f in enumerate(FEATURES) if f not in ("sed", "age")]]).all(1)
        v = np.full(ok.size, np.nan)
        v[ok] = model.predict(X[ok].astype("float32"))
        pred = np.full(land.shape, np.nan, "float32")
        pred[~land] = v
        ext = [t.c, t.c + t.a * shape[1], t.f + t.e * shape[0], t.f]
        np.savez(folder / "ridge_map.npz", pred=pred, gebco=np.where(land, np.nan, gebco), land=land, lab=lab, ext=ext)
    return dict(np.load(folder / "ridge_map.npz"))


def fig4(out):
    from src.split import load_labels
    depth, _, t = load_labels()
    a = np.load("results/main_preds.npz")
    b = np.load("results/context_vs_pointwise_preds.npz")
    flat = a["s0_flat"]
    assert np.array_equal(flat, b["s0_flat"])
    R, C = np.divmod(flat, depth.shape[1])
    lon, lat = t.c + t.a * (C + 0.5), t.f + t.e * (R + 0.5)
    pred = {"S&S*": a["s0_linear"], "Ridge": a["s0_ridge"], "LightGBM": a["s0_lgbm"], "Ridge + MLP": b["s0_pointwise"]}
    left, mw, gap, top = 0.40, 0.85, 0.07, 0.18
    m = ridge_map()
    pw = 0.90
    ph = pw * 25 / 21
    px_h, H = 0.62, top + ph + 0.52 + 0.27 + 0.62 + 0.20
    fig, ax_in = canvas(H)
    # (a)-(c): one test tile
    lon0, lat0 = -20, 14
    s = (lon >= lon0) & (lon < lon0 + 2) & (lat >= lat0) & (lat < lat0 + 2)
    r, c = R[s], C[s]
    truth, mlp = depth[r, c].astype("float64"), pred["Ridge + MLP"][s]
    n = int(round(2 / t.a))
    r0, c0 = int(round((t.f - (lat0 + 2)) / -t.e)), int(round((lon0 - t.c) / t.a))

    def grid(v):
        g = np.full((n, n), np.nan)
        g[r - r0, c - c0] = v / 1000
        return g

    my = H - top - mw
    lo, hi = np.floor(truth.min() / 250) * 0.25, np.ceil(truth.max() / 250) * 0.25
    ims = []
    for i, (title, g, cmap, v0, v1) in enumerate((("(a) Measured", grid(truth), "viridis", lo, hi), ("(b) Predicted", grid(mlp), "viridis", lo, hi),
                                                  ("(c) Error", grid(mlp - truth), "RdBu_r", -0.6, 0.6))):
        ax = ax_in(left + i * (mw + gap), my, mw, mw)
        ax.set_facecolor("0.93")
        ims.append(ax.imshow(g, extent=[lon0, lon0 + 2, lat0, lat0 + 2], cmap=cmap, vmin=v0, vmax=v1, interpolation="nearest", aspect="auto"))
        ax.set_title(title, loc="left", pad=2)
        ax.set_xticks([lon0 + 1], ["19°W"])
        ax.set_yticks([14, 15, 16], ["14°N", "15°N", "16°N"] if i == 0 else ["", "", ""])
        ax.tick_params(length=2, pad=1)
    cy = my - 0.25
    colorbar(fig, ims[0], ax_in(left + 0.04, cy, 2 * mw + gap - 0.08, 0.06), "Depth (km)", [v for v in np.arange(-6, 0, 0.5) if lo < v < hi])
    colorbar(fig, ims[2], ax_in(left + 2 * (mw + gap) + 0.04, cy, mw - 0.08, 0.06), "Error (km)", [-0.5, 0, 0.5])
    # (d), (e): the whole area; the two maps share the latitude labels on the right
    x1 = W - 0.37 - pw
    x0 = x1 - 0.07 - pw
    for x, g, title, cmap, v0, v1, unit, ticks in ((x0, m["pred"], "(d) Full map", "Blues_r", -6, 0, "Depth (km)", [-6, -4, -2, 0]),
                                                   (x1, m["pred"] - m["gebco"], "(e) Map − GEBCO", "RdBu_r", -1, 1, "Difference (km)", [-1, 0, 1])):
        ax = ax_in(x, H - top - ph, pw, ph)
        ax.imshow(np.where(m["land"], 1.0, np.nan), extent=m["ext"], cmap="Greys", vmin=0, vmax=4.5, interpolation="nearest", aspect="auto")
        im = ax.imshow(g / 1000, extent=m["ext"], cmap=cmap, vmin=v0, vmax=v1, interpolation="nearest", aspect="auto")
        if x == x0:
            ax.contour(np.flipud(m["lab"].astype(float)), levels=[0.5], colors="#d0d0d0", linewidths=0.12, alpha=0.6, extent=m["ext"], origin="lower")
        else:
            ax.yaxis.tick_right()
        ax.set_title(title, loc="left", pad=2)
        ax.set_xticks([-25, -15], ["25°W", "15°W"])
        ax.set_yticks([10, 20, 30], ["", "", ""] if x == x0 else ["10°N", "20°N", "30°N"])
        ax.tick_params(length=2, pad=1.2)
        colorbar(fig, im, ax_in(x + 0.06 * pw, H - top - ph - 0.25, 0.88 * pw, 0.06), unit, ticks)
    # (f): the longest run of test cells without a gap in one row of another test tile
    sp = np.flatnonzero((lon >= -28) & (lon < -26) & (lat >= 14) & (lat < 16) & (R == 4298))
    sp = sp[np.argsort(C[sp])]
    run = max(np.split(sp, np.flatnonzero(np.diff(C[sp]) > 1) + 1), key=len)
    px = ax_in(left, 0.20, W - left - 0.05, px_h)
    px.plot(lon[run], depth[R[run], C[run]] / 1000, color="k", lw=1.4, label="Measured")
    for name, col, ls in (("S&S*", "0.55", (0, (1.5, 1))), ("Ridge", BLUE, "-"), ("LightGBM", RED, "-"), ("Ridge + MLP", "#1a9e77", "-")):
        px.plot(lon[run], pred[name][run] / 1000, color=col, lw=1.1, ls=ls, label=name)
    px.set_xlim(lon[run].min(), lon[run].max())
    px.set_xticks([-27.5, -27.0, -26.5], ["27.5°W", "27.0°W", "26.5°W"])
    px.set_yticks([-5, -4], ["−5", "−4"])
    px.set_ylabel("Depth (km)", labelpad=2)
    px.set_title("(f) Profile", loc="left", pad=3)
    px.tick_params(length=2, pad=1)
    px.grid(color="0.9", lw=0.4)
    despine(px)
    fig.legend(*px.get_legend_handles_labels(), ncol=5, frameon=False, loc="center", bbox_to_anchor=(0.58, (0.20 + px_h + 0.10) / H),
               handlelength=1.3, columnspacing=1.2, handletextpad=0.35, fontsize=8.4, borderaxespad=0)
    fig.savefig(out, dpi=600, facecolor="white")
    print("profile along", round(float(lat[run[0]]), 2), "N, height", round(H, 2), "in")
    d = (m["pred"] - m["gebco"])
    lab = m["lab"] & np.isfinite(d)
    print(f"tile RMSE {np.sqrt(np.mean((mlp - truth) ** 2)):.0f} m; difference to GEBCO: labelled {np.sqrt(np.mean(d[lab] ** 2)):.1f} m, "
          f"unlabelled {np.sqrt(np.nanmean(d[~m['lab']] ** 2)):.1f} m")


def fig6(out):
    g = json.load(open("results/review9_gap_size.json"))
    d = g["d_km"]
    r, l = (np.array([g["rmse"][m][str(k)] for k in d]) for m in ("ridge", "lgbm"))
    w, h = 2.55, 1.75
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0.46 / w, 0.35 / h, (w - 0.49) / w, (h - 0.35 - 0.32) / h])
    for v, c, m, lab, o in ((r, BLUE, "s", "Ridge", -2.5), (l, RED, "^", "LightGBM", 2.5)):
        ax.errorbar(np.array(d) + o, v.mean(1), v.std(1, ddof=1), color=c, marker=m, ms=3.2, lw=1, elinewidth=0.7, capsize=1.6, label=lab)
    for k, a, b in zip(d, r, l):
        ax.text(k, 700, f"{int((b < a).sum())}/12", ha="center", va="bottom", fontsize=8.2, color=RED)
    ax.text(-22, 815, "Draws won by LightGBM:", fontsize=8.4, color=RED, va="bottom")
    ax.set_xlim(-22, 240)
    ax.set_ylim(0, 690)
    ax.set_xticks(d)
    ax.set_yticks([0, 200, 400, 600])
    ax.set_xlabel("Training cells removed within (km)", labelpad=1.5, fontsize=8.6)
    ax.set_ylabel("Test RMSE (m)", labelpad=2, fontsize=8.6)
    ax.grid(axis="y", color="0.9", lw=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(length=2, pad=1.5, labelsize=8.2)
    despine(ax)
    ax.legend(frameon=False, fontsize=8.4, loc="lower right", handlelength=1.6, labelspacing=0.4, borderaxespad=0.1)
    fig.savefig(out, dpi=600, facecolor="white")


def fig7(out):
    from scipy.spatial import cKDTree
    from experiments.aegean_fewshot_tracks import track_sample
    from experiments.aegean_prepare import AEG
    from experiments.aegean_transfer import aegean_roles
    from experiments.aegean_transfer import read as aread
    from src.split import ROLE_TEST, ROLE_TRAIN
    ae = dict(np.load(AEG / "cells.npz"))
    depth, land = aread(AEG, "depth_480m.tif"), aread(AEG, "land_mask_480m.tif") > 0.5
    labelled = (aread(AEG, "validfrac_480m.tif") >= 0.5) & np.isfinite(depth)
    row, col, lon, lat = ae["row"], ae["col"], ae["lon"], ae["lat"]
    rc = aegean_roles(depth, labelled, 0)[row, col]
    pool, te = np.flatnonzero(rc == ROLE_TRAIN), np.flatnonzero(rc == ROLE_TEST)
    n = 1000
    rnd = np.random.default_rng(n).choice(pool, n, replace=False)
    xy = np.column_stack([row[pool], col[pool]]).astype("float64")
    clu = track_sample(pool, cKDTree(xy), xy, n, np.random.default_rng(n))
    w, h = 2.55, 1.66
    ph = h - 0.18 - 0.17
    pw = ph * 5.75 * np.cos(np.radians(37.5)) / 7
    left = 0.38 + (w - 0.38 - 0.03 - 2 * pw - 0.09) / 2
    fig = plt.figure(figsize=(w, h))
    for i, (idx, title, ms) in enumerate(((rnd, "(a) Random", 1.0), (clu, "(b) Clustered", 2.0))):
        ax = fig.add_axes([(left + i * (pw + 0.09)) / w, 0.17 / h, pw / w, ph / h])
        ax.imshow(np.where(land, 1.0, np.nan), extent=[23.25, 29, 34, 41], cmap="Greys", vmin=0, vmax=3, aspect="auto")
        ax.plot(lon[pool][::3], lat[pool][::3], ",", color="#a9c4e6", rasterized=True)
        ax.plot(lon[te][::3], lat[te][::3], ",", color="#f2b8b0", rasterized=True)
        ax.plot(lon[idx], lat[idx], "o", ms=ms, mew=0, color="#0b3a75")
        ax.set_title(title, loc="left", pad=2.5, fontsize=8.8)
        ax.set_xlim(23.25, 29)
        ax.set_ylim(34, 41)
        ax.set_xticks([25, 28], ["25°E", "28°E"])
        ax.set_yticks([35, 37, 39, 41], ["35°N", "37°N", "39°N", "41°N"] if i == 0 else ["", "", "", ""])
        ax.tick_params(length=2, pad=1.2, labelsize=8.2)
    fig.savefig(out, dpi=600, facecolor="white")


def fig8(out):
    """Appendix D: S2 (share of the training tiles) and S4 (depths revealed inside the test tiles), mean and SD of seeds 0-9."""
    H = 1.95
    fig, ax_in = canvas(H)
    bot, top = 0.36, 0.18
    rmse = lambda runs, key: np.array([r["rmse"] for r in runs[key]])
    ax, bx = ax_in(0.47, bot, 2.22, H - bot - top), ax_in(3.16, bot, 2.30, H - bot - top)

    def line(a, x, v, col, mk, ls="-", mfc=None, label=None):
        a.errorbar(x, v.mean(1), yerr=v.std(1, ddof=1), color=col, lw=0, elinewidth=0.7, capsize=1.4, capthick=0.7)
        a.plot(x, v.mean(1), color=col, marker=mk, ms=3.6, lw=1.2, ls=ls, mfc=mfc or col, label=label)
        print(label, v.mean(1).round(0), v.std(1, ddof=1).round(0))

    s2 = json.load(open("results/s2_label_efficiency.json"))["runs"]
    shares = ("0.1", "0.25", "0.5", "1")
    x = np.arange(len(shares))
    for j, (key, label, col, mk) in enumerate((("Baseline 1", "S&S*", GREY, "o"), ("Ridge", "Ridge", BLUE, "s"),
                                               ("LightGBM", "LightGBM", RED, "^"), ("Ridge + 1x1 MLP", "Ridge + MLP", GREEN, "D"))):
        line(ax, x + (j - 1.5) * 0.08, np.array([rmse(s2, f"{key} @ {f}") for f in shares]), col, mk, label=label)
    ax.set_xticks(x, ["10", "25", "50", "100"])
    ax.set_xlim(-0.35, 3.35)
    ax.set_ylim(0, 1900)
    ax.set_yticks([0, 400, 800, 1200, 1600])
    ax.set_xlabel("Training tiles kept (%)", labelpad=1.5)
    ax.set_title("(a) Fewer training tiles", loc="left", pad=3)
    ax.legend(loc="upper right", frameon=False, ncol=2, bbox_to_anchor=(1.0, 1.03), handletextpad=0.4, columnspacing=1.2, handlelength=1.6,
              borderaxespad=0, labelspacing=0.3)

    s4 = json.load(open("results/s4_sparse_soundings.json"))["runs"]
    ks = (0, 10, 30, 100, 300, 1000)
    x = np.arange(len(ks))
    for j, (base, label, col, mk) in enumerate((("Baseline 1", "S&S*", GREY, "o"), ("Ridge", "Ridge", BLUE, "s"))):
        for i, (pattern, name, ls) in enumerate((("scatter", "random", "-"), ("track", "one line", "--"))):
            v = np.array([rmse(s4, f"{base} | K=0" if k == 0 else f"{base} + GP | {pattern} | K={k}") for k in ks])
            line(bx, x + (2 * i + j - 1.5) * 0.06, v, col, mk, ls, "white" if i else None, f"{label}, {name}")
    bx.set_xticks(x, ["0", "10", "30", "100", "300", "1,000"])
    bx.set_xlim(-0.35, len(ks) - 0.6)
    bx.set_ylim(0, 1080)
    bx.set_yticks([0, 200, 400, 600, 800])
    bx.set_xlabel("Depths revealed per test tile (at most)", labelpad=1.5)
    bx.set_title("(b) Depths inside the test tiles", loc="left", pad=3)
    bx.legend(loc="upper right", frameon=False, ncol=2, bbox_to_anchor=(1.0, 1.03), handletextpad=0.4, columnspacing=1.2, handlelength=1.9,
              borderaxespad=0, labelspacing=0.3, fontsize=8.2)
    for a in (ax, bx):
        a.set_ylabel("Test RMSE (m)", labelpad=2)
        a.grid(axis="y", color="0.88", lw=0.5)
        a.set_axisbelow(True)
        a.tick_params(length=2, pad=1.5)
        despine(a)
    fig.savefig(out, dpi=600, facecolor="white")


if __name__ == "__main__":
    {"1": fig1, "2": fig2, "3": fig3, "4": fig4, "6": fig6, "7": fig7, "8": fig8}[sys.argv[1]](sys.argv[2])
    print("saved", sys.argv[2])
