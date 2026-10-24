"""
Slide-ready quicklook of the three aligned 480 m grids from prepare_grids.py:
  depth_480m.tif (multibeam label), grav_480m.tif (gravity anomaly), vgg_480m.tif (vertical gravity gradient)

Run in the same folder as the .tif files:
    pip install rasterio numpy matplotlib
    python quicklook_inputs.py

Produces:
    quicklook_panels.png   3 maps side by side (label | gravity | VGG), with the 2x2 degree split tiles drawn
    quicklook_gravity.png  gravity anomaly alone
    quicklook_vgg.png      vertical gravity gradient alone
"""
import matplotlib.pyplot as plt
import numpy as np
import rasterio

from pathlib import Path

STEP = 4  # plot every 4th cell (~2 km) - plenty for a slide, and fast
DATA = Path("data")
FIGS = Path("figures")
FIGS.mkdir(exist_ok=True)


def load(path):
    with rasterio.open(path) as src:
        a = src.read(1, out_shape=(src.height // STEP, src.width // STEP)).astype("float32")
        if src.nodata is not None and not np.isnan(src.nodata):
            a[a == src.nodata] = np.nan
        b = src.bounds
    return a, [b.left, b.right, b.bottom, b.top]


def sym_limit(a, pct=98):
    """Symmetric colour limit so 0 sits at the neutral middle of the diverging map."""
    return float(np.nanpercentile(np.abs(a), pct))


def tile_grid(ax, extent, size=2):
    for x in np.arange(np.ceil(extent[0] / size) * size, extent[1], size):
        ax.axvline(x, color="0.35", lw=0.4, alpha=0.6)
    for y in np.arange(np.ceil(extent[2] / size) * size, extent[3], size):
        ax.axhline(y, color="0.35", lw=0.4, alpha=0.6)


def style(ax, title):
    ax.set_title(title, fontsize=12, loc="left")
    ax.set_xlabel("Longitude (°)")
    ax.set_ylabel("Latitude (°)")
    ax.tick_params(labelsize=9)
    for s in ax.spines.values():
        s.set_color("0.7")


depth, ext = load(DATA / "depth_480m.tif")
grav, _ = load(DATA / "grav_480m.tif")
vgg, _ = load(DATA / "vgg_480m.tif")

g_lim, v_lim = sym_limit(grav), sym_limit(vgg)
panels = [
    ("Label: multibeam depth (m)", depth, dict(cmap="Blues_r"), "Depth (m)"),
    ("Input: gravity anomaly (mGal)", grav, dict(cmap="RdBu_r", vmin=-g_lim, vmax=g_lim), "mGal"),
    ("Input: vertical gravity gradient (Eötvös)", vgg, dict(cmap="RdBu_r", vmin=-v_lim, vmax=v_lim), "Eötvös"),
]

# --- combined 3-panel figure for the slide -------------------------------
fig, axes = plt.subplots(1, 3, figsize=(16, 6.2), constrained_layout=True)
for ax, (title, arr, kw, unit) in zip(axes, panels):
    ax.set_facecolor("#f2f2f2")  # gaps (no ship data) show as light grey
    im = ax.imshow(arr, extent=ext, origin="upper", interpolation="nearest", **kw)
    tile_grid(ax, ext)
    style(ax, title)
    fig.colorbar(im, ax=ax, shrink=0.8, label=unit)
fig.suptitle("NW African margin, 9–34°N, 30–9°W  ·  all grids at ~480 m  ·  grey lines = 2°×2° split tiles",
             fontsize=11, color="0.3")
fig.savefig(FIGS / "quicklook_panels.png", dpi=200)
print("Saved quicklook_panels.png to figures/")

# --- single-panel versions ------------------------------------------------
for (title, arr, kw, unit), name in zip(panels[1:], ["quicklook_gravity.png", "quicklook_vgg.png"]):
    fig, ax = plt.subplots(figsize=(7, 7.5), constrained_layout=True)
    im = ax.imshow(arr, extent=ext, origin="upper", interpolation="nearest", **kw)
    style(ax, title)
    fig.colorbar(im, ax=ax, shrink=0.8, label=unit)
    fig.savefig(FIGS / name, dpi=200)
    print("Saved", FIGS / name)

valid = np.isfinite(depth)
print(f"\nLabelled cells shown: {valid.mean():.1%} of the map")
print(f"Gravity range (2-98%): {np.nanpercentile(grav, 2):.0f} to {np.nanpercentile(grav, 98):.0f} mGal")
print(f"VGG range (2-98%):     {np.nanpercentile(vgg, 2):.0f} to {np.nanpercentile(vgg, 98):.0f} Eötvös")