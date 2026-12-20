"""
Slide figures for the 22 December presentation (16:9, large type, no sentences from the report):

    figures/slide_random_vs_tiles.png    the same models tested two ways: random cells vs whole tiles (seeds 0-4)
    figures/slide_holdout_stages.png     development, confirmation and holdout seeds, classical / ridge / LightGBM
    figures/slide_cross_sections.png     two measured seafloor lines against three predictions (seed 0 test cells)
    figures/slide_margin_3d.png          ridge prediction of the whole margin as a shaded 3D surface
    figures/slide_inputs.png             ridge error by input group and with one geological input removed
    figures/slide_aegean.png             transfer to the Aegean, without and with local soundings

Everything is drawn from saved results; nothing is retrained and the holdout split file is never opened.
The 3D figure needs results/prediction_map_grid.npz (written by experiments.prediction_map, not committed).

    uv run python plot_slides.py            # all
    uv run python plot_slides.py margin     # one of: random holdout sections margin inputs aegean
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LightSource, LinearSegmentedColormap, ListedColormap, Normalize
from matplotlib.patches import Patch

from src.dataset import load_cells
from src.evaluate import RESULTS
from src.linear_baseline import read
from src.split import ROLE_BUFFER, ROLE_TEST, ROLE_TRAIN, ROLE_VAL, load_labels, load_roles, random_roles

FIGS = Path("figures")
SIZE, DPI = (13.333, 7.5), 144  # 1920 x 1080
GRAY, BLUE, RED = "#7f7f7f", "#2f6fd0", "#d62828"  # classical, ridge, LightGBM (same as plot_results.py)
INK = "#1d2b36"
plt.rcParams.update({"font.size": 14, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "0.35", "axes.titleweight": "bold"})


def load(name):
    return json.loads((RESULTS / f"{name}.json").read_text())


def rmse(runs):
    return np.array([r["rmse"] for r in runs])


# ------------------------------------------------------------------ 1. random vs tiles
def random_vs_tiles():
    x0, x1, y0, y1 = -27, -21, 14, 18  # a train tile, a test tile and the 16 km buffer between them
    _, _, t = load_labels()
    c0, c1 = int((x0 - t.c) / t.a), int((x1 - t.c) / t.a)
    r0, r1 = int((y1 - t.f) / t.e), int((y0 - t.f) / t.e)
    colours = ["#9db4c8", "#f28e2b", "#1b1b1b"]  # fitting data, test, removed (not the model colours)

    def classes(roles):
        r = roles[r0:r1, c0:c1]
        out = np.full(r.shape, np.nan)
        out[(r == ROLE_TRAIN) | (r == ROLE_VAL)] = 0
        out[r == ROLE_TEST] = 1
        out[r == ROLE_BUFFER] = 2
        return out

    runs = load("split_comparison")["runs"]
    models = [("Classical", "Baseline 1", GRAY), ("Ridge", "Ridge (all)", BLUE), ("LightGBM", "LightGBM (all)", RED)]
    cols = [("random", random_roles(0), "Random split", "test cells scatter among training cells"),
            ("block", load_roles(0), "Held-out tiles", "whole tiles held out, 16 km buffer")]
    fig = plt.figure(figsize=SIZE)
    gs = fig.add_gridspec(2, 2, height_ratios=[2.5, 1], left=0.045, right=0.965, top=0.80, bottom=0.07,
                          hspace=0.26, wspace=0.07)
    fig.text(0.045, 0.94, "Same data, same models: the way we test flips the winner", fontsize=20,
             fontweight="bold", ha="left", va="center")
    names = ["training / validation", "test", "removed by 16 km buffer"]
    fig.legend(handles=[Patch(color=c, label=n) for c, n in zip(colours, names)], loc="center left",
               bbox_to_anchor=(0.037, 0.875), ncol=3, fontsize=12, frameon=False, handlelength=1.2,
               columnspacing=1.6)
    for j, (key, roles, title, sub) in enumerate(cols):
        ax = fig.add_subplot(gs[0, j])
        ax.set_anchor("NW")
        ax.set_facecolor("#f1f3f5")
        ax.imshow(classes(roles), extent=(x0, x1, y0, y1), cmap=ListedColormap(colours), vmin=-0.5, vmax=2.5,
                  interpolation="nearest")
        ax.set_xticks([]), ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.text(0, 1.035, title, transform=ax.transAxes, fontsize=16, fontweight="bold", color=INK, va="bottom")
        ax.text(1, 1.04, sub, transform=ax.transAxes, fontsize=12, color="0.4", ha="right", va="bottom")

        bx = fig.add_subplot(gs[1, j].subgridspec(1, 2, width_ratios=[0.17, 0.83], wspace=0)[1])
        vals = np.array([rmse(runs[f"{k} | {key}"]).mean() for _, k, _ in models])
        best = vals.argmin()
        bars = bx.barh(range(3), vals, color=[m[2] for m in models], height=0.68)
        bars[best].set_edgecolor("black"), bars[best].set_linewidth(2.5)
        for i, v in enumerate(vals):
            bx.text(v + 12, i, f"{v:.0f} m" + ("  ★" if i == best else ""), va="center", fontsize=14,
                    fontweight="bold")
        bx.set_yticks(range(3), [m[0] for m in models], fontsize=14)
        bx.invert_yaxis()
        bx.set_xlim(0, 850)
        bx.set_xticks([])
        for side in ("bottom", "top"):
            bx.spines[side].set_visible(False)
        bx.tick_params(axis="y", length=0)
        bx.text(-0.205, 1.14, "Test error (RMSE), mean of seeds 0–4", transform=bx.transAxes, fontsize=12,
                color="0.4", va="bottom")
    fig.text(0.045, 0.02, "Validation cells are drawn as training cells.", fontsize=10.5, color="0.5")
    save(fig, "slide_random_vs_tiles")


# ------------------------------------------------------------------ 2. holdout stages
def holdout_stages():
    tab, conf, hold = load("tabular_models")["runs"], load("confirm")["runs"], load("holdout")["runs"]
    stages = [("Development", "seeds 0–4", [tab["Baseline 1: classical linear"], tab["Ridge (all features)"],
                                           tab["LightGBM (all features)"]]),
              ("Confirmation", "seeds 5–9", [conf["Baseline 1"], conf["Ridge (all)"], conf["LightGBM (all)"]]),
              ("Holdout", "seeds 10–14, run once", [hold["linear"], hold["ridge"], hold["lgbm"]])]
    models = [("Classical", GRAY), ("Ridge", BLUE), ("LightGBM", RED)]
    fig, ax = plt.subplots(figsize=SIZE)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.80, bottom=0.14)
    fig.suptitle("Ridge beats the classical method at every stage, also on the holdout", fontsize=22,
                 fontweight="bold", y=0.95)
    rng = np.random.default_rng(1)
    for i, (name, seeds, runs) in enumerate(stages):
        v = [rmse(r) for r in runs]
        centre = i * 4.4
        if name == "Holdout":
            ax.axvspan(centre - 2.0, centre + 2.0, color="#fff4d6", zorder=0)
        for k, ((label, colour), vals) in enumerate(zip(models, v)):
            x = centre + (k - 1) * 1.15
            ax.bar(x, vals.mean(), width=1.0, color=colour, alpha=0.9, zorder=2)
            ax.scatter(x + rng.uniform(-0.28, 0.28, vals.size), vals, s=34, color="white", edgecolor=INK, lw=1,
                       zorder=3)
            ax.text(x, max(vals.max(), vals.mean()) + 22, f"{vals.mean():.0f}", ha="center", fontsize=16,
                    fontweight="bold", zorder=4)
        n_c, n_l = int((v[1] < v[0]).sum()), int((v[1] < v[2]).sum())
        ax.text(centre, 1035, f"ridge < classical: {n_c}/5 seeds\nridge < LightGBM: {n_l}/5 seeds", ha="center",
                va="bottom", fontsize=13, color="0.25", linespacing=1.5)
        ax.text(centre, -35, name, ha="center", va="top", fontsize=17, fontweight="bold", color=INK)
        ax.text(centre, -100, seeds, ha="center", va="top", fontsize=13, color="0.35")
    ax.set_xticks([])
    ax.set_xlim(-2.2, 8.8 + 2.2)
    ax.set_ylim(0, 1000)
    ax.set_ylabel("Test error (RMSE, m), dots = single seeds")
    ax.yaxis.grid(True, color="0.9"), ax.set_axisbelow(True)
    ax.legend(handles=[Patch(color=c, label=n) for n, c in models], loc="upper right", fontsize=14,
              bbox_to_anchor=(1.0, 1.0), ncol=3, frameon=False)
    save(fig, "slide_holdout_stages")


# ------------------------------------------------------------------ 3. cross sections
def _segment(row, col, kind, const, start):
    a, b = (row, col) if kind == "row" else (col, row)
    m = np.flatnonzero(a == const)
    m = m[np.argsort(b[m])]
    for seg in np.split(m, np.flatnonzero(np.diff(b[m]) != 1) + 1):
        if b[seg[0]] == start:
            return seg
    raise ValueError("transect not found")


def _m(v):
    return f"{v:,.0f} m".replace("-", "−")


def cross_sections():
    cells, z = load_cells(), np.load(RESULTS / "predictions_seed0_test.npz")
    idx = z["idx"]
    row, col, y, lon, lat = (cells[k][idx] for k in ("row", "col", "depth", "lon", "lat"))
    y = y.astype(float)
    models = [("Classical", z["baseline1"], GRAY, "--"), ("Ridge", z["ridge"], BLUE, "-"),
              ("LightGBM", z["lgbm"], RED, "-")]
    lines = [("A", "Seamount crossing", "col", 1847, 3696, "north → south"),
             ("B", "Continental slope", "row", 4043, 1322, "west → east")]
    depth, _, t = load_labels()
    x0, x1, y0, y1 = -25.5, -21.5, 14.5, 19
    c0, c1 = int((x0 - t.c) / t.a), int((x1 - t.c) / t.a)
    r0, r1 = int((y1 - t.f) / t.e), int((y0 - t.f) / t.e)

    fig = plt.figure(figsize=SIZE)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 2.4], left=0.045, right=0.97, top=0.865, bottom=0.095,
                          hspace=0.42, wspace=0.27)
    fig.text(0.045, 0.94, "Two real ship lines: ridge follows the seafloor, the classical model drifts",
             fontsize=20, fontweight="bold", ha="left", va="center")
    left = gs[:, 0].subgridspec(2, 1, height_ratios=[3.4, 1.1], hspace=0.08)
    mx = fig.add_subplot(left[0])
    mx.set_facecolor("#f1f3f5")
    crop = depth[r0:r1, c0:c1]
    mx.imshow(np.where(np.isfinite(crop) & (crop < 0), crop, np.nan), extent=(x0, x1, y0, y1), cmap="Blues_r",
              vmin=-5500, vmax=-500, interpolation="nearest")
    mx.set_xticks([-25, -24, -23, -22]), mx.set_yticks([15, 16, 17, 18, 19])
    mx.tick_params(labelsize=11, length=3)
    for sp in mx.spines.values():
        sp.set_visible(False)
    mx.set_title("Ship soundings", loc="left", fontsize=13, color="0.35")
    notes = fig.add_subplot(left[1])
    notes.axis("off")

    for n, (tag, title, kind, const, start, way) in enumerate(lines):
        seg = _segment(row, col, kind, const, start)
        d = np.arange(seg.size) * 0.48
        ax = fig.add_subplot(gs[n, 1])
        every = [y[seg]] + [m[1][seg] for m in models]
        floor, top = min(v.min() for v in every) - 250, min(max(v.max() for v in every) + 200, 0)
        ax.fill_between(d, y[seg], floor, color="#cdd8e0", zorder=1)
        ax.plot(d, y[seg], color=INK, lw=3, label="Ship measurement", zorder=2)
        for label, p, colour, ls in models:
            err = np.sqrt(np.mean((p[seg] - y[seg]) ** 2))
            ax.plot(d, p[seg], color=colour, lw=2.4, ls=ls, label=f"{label}  ({err:.0f} m off)", zorder=3)
        ax.set_ylim(floor, top)
        ax.set_xlim(0, d[-1])
        ax.set_ylabel("Depth (m)")
        ax.set_xlabel(f"Distance along the line (km), {way}")
        ax.set_title(f"{tag}   {title}, {d[-1]:.0f} km", loc="left", fontsize=15, color=INK, fontweight="bold")
        ax.legend(loc="center left" if n == 0 else "upper right", fontsize=12, frameon=False)
        mx.plot(lon[seg], lat[seg], color="#e8590c", lw=4, solid_capstyle="butt")
        vert = kind == "col"
        mx.text(lon[seg].mean() + (0.12 if vert else 0), lat[seg].mean() + (0 if vert else 0.12), tag,
                color="#e8590c", fontsize=20, fontweight="bold", ha="left" if vert else "center",
                va="center" if vert else "bottom")
        if n == 0:
            i = y[seg].argmax()
            note = (f"A  Every model rounds off the seamount top. Measured {_m(y[seg][i])}, ridge "
                    f"{_m(models[1][1][seg][i])}, classical {_m(models[0][1][seg][i])}.")
        else:
            err = models[0][1][seg] - y[seg]
            note = (f"B  The classical method misses the regional depth: up to {_m(abs(err).max())} "
                    f"{'too deep' if err[abs(err).argmax()] < 0 else 'too shallow'}.")
        notes.text(0.0, 0.98 - 0.56 * n, "\n".join(_wrap(note, 40)), transform=notes.transAxes, va="top",
                   fontsize=12, color="0.2", linespacing=1.35)
    fig.align_ylabels()
    save(fig, "slide_cross_sections")


def _wrap(text, width):
    import textwrap
    return textwrap.wrap(text, width)


# ------------------------------------------------------------------ 4. 3D margin
K = 4          # block-average factor on top of the 4-cell grid of the saved prediction
EXAG = 40      # vertical exaggeration
VIEW = {"elev": 28, "azim": 225, "zoom": 1.85}
BASE = -13000  # bottom of the block, m
BG = "#050a18"
OCEAN = LinearSegmentedColormap.from_list("ocean", ["#050d26", "#0a2f6b", "#1c6aa8", "#4fa6c9", "#bfe6ea"])
LAND = LinearSegmentedColormap.from_list("land", ["#7c8a55", "#b7a56f", "#d9c9a3", "#f4efe4"])


def _blocks(a, k, fn=np.mean):
    h, w = (a.shape[0] // k) * k, (a.shape[1] // k) * k
    return fn(a[:h, :w].reshape(h // k, k, w // k, k), axis=(1, 3))


def _wall(ax, xs, ys, top, colours):
    """Vertical curtain from one edge of the surface down to BASE, fading to black (block-diagram side)."""
    t = np.linspace(0, 1, 9)[:, None]
    z = (top[None] + (BASE - top[None]) * t) / 1000
    shade = colours[None] * (1 - 0.85 * t)[..., None]
    ax.plot_surface(np.tile(xs, (9, 1)), np.tile(ys, (9, 1)), z, facecolors=shade, rstride=1, cstride=1,
                    linewidth=0, antialiased=False, shade=False).set_clip_on(False)


def margin_3d():
    z = np.load(RESULTS / "prediction_map_grid.npz")
    pred, ext = z["pred"], z["extent"]
    land = read("land_mask_480m.tif")[::4, ::4] > 0.5
    gebco = read("gebco_480m.tif")[::4, ::4]
    elev = _blocks(np.where(land, np.maximum(gebco, 0), np.minimum(pred, 0)), K)
    is_land = _blocks(land.astype(float), K) > 0.5
    n_r, n_c = elev.shape
    step = (ext[1] - ext[0]) / pred.shape[1] * 4 * K  # degrees per block
    lon = ext[0] + (np.arange(n_c) + 0.5) * step
    lat = ext[3] - (np.arange(n_r) + 0.5) * step
    X, Y = np.meshgrid((lon - ext[0]) * 111.32 * np.cos(np.radians(21.5)), (lat - lat.min()) * 111.32)

    rgb = np.where(is_land[..., None], LAND(Normalize(0, 2500)(elev))[..., :3],
                   OCEAN(Normalize(-6500, 0)(elev))[..., :3])
    dx = step * 111.32e3 * np.cos(np.radians(21.5))
    shaded = LightSource(azdeg=300, altdeg=32).shade_rgb(rgb, elev, vert_exag=6, dx=dx, dy=step * 111.32e3,
                                                         fraction=1.0)
    fig = plt.figure(figsize=SIZE, facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1], projection="3d", facecolor=BG)
    ax.plot_surface(X, Y, elev / 1000, facecolors=shaded, rstride=1, cstride=1, linewidth=0, antialiased=False,
                    shade=False).set_clip_on(False)
    _wall(ax, X[-1], Y[-1], elev[-1], shaded[-1])      # south edge
    _wall(ax, X[:, 0], Y[:, 0], elev[:, 0], shaded[:, 0])  # west edge
    ax.set_axis_off()
    ax.set_box_aspect((X.max(), Y.max(), EXAG * (elev.max() - BASE) / 1000), zoom=VIEW["zoom"])
    ax.view_init(elev=VIEW["elev"], azim=VIEW["azim"])
    fig.text(0.02, 0.025, "Ocean: ridge-regression prediction, this study · Land: GEBCO_2026 · "
             f"vertical exaggeration ×{EXAG}", color="#8fa0b8", fontsize=11)
    save(fig, "slide_margin_3d", facecolor=BG)


# ------------------------------------------------------------------ 5. where the gain comes from
def _bars(ax, names, vals, colours, fmt="{:.0f} m"):
    """Horizontal bars, one value label each, no x axis."""
    ax.barh(range(len(vals)), vals, color=colours, height=0.62)
    for i, v in enumerate(vals):
        ax.text(v + max(vals) * 0.015, i, fmt.format(v), va="center", fontsize=17, fontweight="bold")
    ax.set_yticks(range(len(vals)), names, fontsize=16)
    ax.invert_yaxis()
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="y", length=0)


def inputs():
    abl, geo, loo = load("ablation")["runs"], load("geology_only")["runs"], load("geology_loo")["rmse"]["ridge"]
    base = rmse(load("tabular_models")["runs"]["Baseline 1: classical linear"]).mean()
    groups = [rmse(abl["A gravity | ridge"]).mean(), rmse(geo["ridge | geology only"][:5]).mean(),
              rmse(abl["E + age (all) | ridge"]).mean()]
    cost = [np.mean(loo[f"without {k}"]) - np.mean(loo["all"]) for k in ("sediment", "age", "distance to coast")]
    fig = plt.figure(figsize=SIZE)
    fig.text(0.04, 0.93, "The gain comes from combining gravity with geology", fontsize=24, fontweight="bold")
    a = fig.add_axes([0.14, 0.16, 0.35, 0.56])
    _bars(a, ["Gravity only", "Geology only", "Both"], groups, ["#b8c2cc", "#b8c2cc", BLUE])
    a.axvline(base, color=GRAY, ls="--", lw=2)
    a.text(base, -0.62, f"classical {base:.0f} m", color="0.35", fontsize=13, ha="center")
    a.set_xlim(0, max(groups) * 1.2)
    fig.text(0.04, 0.81, "Ridge error by input group", fontsize=18, fontweight="bold", color=INK)
    fig.text(0.04, 0.07, "RMSE on held-out tiles, seeds 0–4. Lower is better.", fontsize=12, color="0.45")
    b = fig.add_axes([0.71, 0.16, 0.22, 0.56])
    _bars(b, ["Sediment\nthickness", "Crustal age", "Distance\nto coast"], cost, [BLUE, "#7fa6e0", "#b8c2cc"],
          "+{:.0f} m")
    b.set_xlim(0, max(cost) * 1.25)
    fig.text(0.60, 0.81, "Extra error when one is removed", fontsize=18, fontweight="bold", color=INK)
    fig.text(0.60, 0.07, "Ridge with all 12 inputs, seeds 0–9.", fontsize=12, color="0.45")
    save(fig, "slide_inputs")


# ------------------------------------------------------------------ 6. transfer to the Aegean
def aegean():
    far = load("far_region_mlp")["aegean"]
    constant = np.mean([r["rmse"] for r in load("aegean_transfer")["runs"]["T constant (NW Africa mean)"]])

    def mean(x):  # mean of every "rmse" below this node
        found = []

        def walk(v):
            if isinstance(v, dict):
                found.append(v["rmse"]) if "rmse" in v else [walk(c) for c in v.values()]
            elif isinstance(v, list):
                [walk(c) for c in v]
            else:
                found.append(v)

        walk(x)
        return float(np.mean(found))

    local = mean(far["region"]["R ridge (all)"])
    names = ["Guess the NW Africa\nmean depth", "Ridge + MLP", "Ridge", "LightGBM", "Ridge trained\nin the Aegean"]
    vals = [constant, mean(far["transfer"]["T ridge + MLP"]), mean(far["transfer"]["T ridge (all)"]),
            mean(far["transfer"]["T LightGBM (all)"]), local]
    fig = plt.figure(figsize=SIZE)
    fig.text(0.04, 0.93, "A new sea needs local soundings", fontsize=24, fontweight="bold")
    a = fig.add_axes([0.20, 0.16, 0.27, 0.56])
    _bars(a, names, vals, ["#b8c2cc", "#1b3f7a", BLUE, RED, "#007d6e"])
    a.set_xlim(0, max(vals) * 1.25)
    fig.text(0.04, 0.81, "Trained on NW Africa, no Aegean data", fontsize=18, fontweight="bold", color=INK)
    fig.text(0.04, 0.07, "RMSE on Aegean test cells. Lower is better.", fontsize=12, color="0.45")

    n = [100, 1000, 10000]
    b = fig.add_axes([0.60, 0.16, 0.36, 0.56])
    x = np.arange(len(n))
    for off, file, label, colour in ((-0.2, "aegean_fewshot", "scattered soundings", BLUE),
                                     (0.2, "aegean_fewshot_tracks", "a few short surveys", "#f28e2b")):
        v = [np.mean(list(load(file)["rmse"]["transfer ridge + affine"][str(k)].values())
                     if isinstance(load(file)["rmse"]["transfer ridge + affine"][str(k)], dict)
                     else load(file)["rmse"]["transfer ridge + affine"][str(k)]) for k in n]
        b.bar(x + off, v, width=0.38, color=colour, label=label)
        for i, val in enumerate(v):
            b.text(x[i] + off, val + 20, f"{val:.0f}", ha="center", fontsize=15, fontweight="bold")
    b.axhline(local, color="#007d6e", ls="--", lw=2)
    b.set_xticks(x, [f"{k:,}" for k in n], fontsize=15)
    b.set_xlabel("local soundings used to rescale the transferred ridge", fontsize=13)
    b.set_ylim(0, 1900)
    b.set_yticks([])
    b.spines["left"].set_visible(False)
    b.legend(loc="upper right", frameon=False, fontsize=14, title=f"dashed line: {local:.0f} m, ridge trained there")
    fig.text(0.54, 0.81, "With a few local soundings", fontsize=18, fontweight="bold", color=INK)
    save(fig, "slide_aegean")


def save(fig, name, **kw):
    path = FIGS / f"{name}.png"
    fig.savefig(path, dpi=DPI, **kw)
    plt.close(fig)
    print("saved", path)


STEPS = {"random": random_vs_tiles, "holdout": holdout_stages, "sections": cross_sections, "margin": margin_3d,
         "inputs": inputs, "aegean": aegean}

if __name__ == "__main__":
    for name in sys.argv[1:] or STEPS:
        STEPS[name]()
