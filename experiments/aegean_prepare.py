"""
Second region: Aegean Sea (23.25-29 E, 34-41 N), prepared exactly like the NW Africa data so that models
trained off NW Africa can be applied there (experiment log E20).

Labels: EMODnet Bathymetry DTM 2024, tile F7, "no_gebco" version (cells filled from GEBCO removed), keeping
only cells that are not interpolated, block-averaged to the same ~480 m cell size (1/231 degree) as NW Africa.
A 480 m cell is labelled if >= 50% of its EMODnet cells are survey-based (same rule as NW Africa).
Inputs: the same global grids (Sandwell & Smith V34 gravity / VGG / error, Seton 2020 age, GlobSed) cropped
with a 2-degree margin, the same features, and land mask / distance to coast from a GEBCO_2026 subset.

Raw files (not in git): data/aegean/raw/global/ (downloads), data/aegean/raw/gebco/ (GEBCO subset tifs).

    python -m experiments.aegean_prepare      # -> data/aegean/*.tif and data/aegean/cells.npz
"""
import io
import zipfile
from pathlib import Path

import numpy as np
import rasterio
import xarray as xr
from rasterio.transform import from_origin

import download_external as de
from src.dataset import FEATURES, SMOOTH_KM, _at_cells, _gradients, _smooth
from src.features import bandpass
from src.split import DATA

WEST, EAST, SOUTH, NORTH = 23.25, 29.0, 34.0, 41.0
MARGIN = 2.0
CELL = 1 / 231  # same cell size as the NW Africa grid
AEG = DATA / "aegean"
RAW = AEG / "raw"
GLOB = RAW / "global"
EMO_ZIP = GLOB / "F7_2024_no_gebco.emo.zip"
MIN_VALIDFRAC = 0.5


def grid():
    w = int(round((EAST - WEST) / CELL))
    h = int(round((NORTH - SOUTH) / CELL))
    t = from_origin(WEST, NORTH, CELL, CELL)
    profile = dict(driver="GTiff", height=h, width=w, count=1, dtype="float32", crs="EPSG:4326", transform=t,
                   nodata=np.nan, compress="deflate", tiled=True)
    lons = WEST + CELL * (np.arange(w) + 0.5)
    lats = NORTH - CELL * (np.arange(h) + 0.5)
    return profile, lons, lats


def write(name, a, profile):
    with rasterio.open(AEG / name, "w", **profile) as dst:
        dst.write(a.astype("float32"), 1)
    print("  wrote", AEG / name, a.shape)


# ------------------------------------------------------------------ inputs
def crop(src, var_hint=None):
    """Crop a global (lat, lon) grid to the region + margin, longitudes -180..180, lat ascending."""
    with xr.open_dataset(src) as ds:
        var = var_hint or [v for v in ds.data_vars if ds[v].ndim == 2][0]
        da = ds[var]
        lon, lat = de.lon_lat_names(da)
        if float(da[lon].max()) > 180:
            da = da.assign_coords({lon: ((da[lon] + 180) % 360) - 180}).sortby(lon)
        da = da.sortby(lat)
        sub = da.sel({lon: slice(WEST - MARGIN, EAST + MARGIN), lat: slice(SOUTH - MARGIN, NORTH + MARGIN)}).load()
    return sub.rename({lon: "lon", lat: "lat"})


def globsed_path():
    z = zipfile.ZipFile(GLOB / "GlobSed.zip")
    nc = [m for m in z.namelist() if m.lower().endswith(".nc")][0]
    out = GLOB / Path(nc).name
    if not out.exists():
        out.write_bytes(z.read(nc))
    return out


def to_grid(da, lons, lats):
    out = da.interp(lon=xr.DataArray(lons, dims="x"), lat=xr.DataArray(lats, dims="y"), method="linear")
    return out.transpose("y", "x").values.astype("float32")


# ------------------------------------------------------------------ labels
def read_emo(path):
    """Survey-based EMODnet cells inside the region -> lon, lat, depth (m, negative).

    .emo lines: lon;lat;min;max;mean depth (positive down);std;n soundings;interpolation flag;smoothed;
    offset;CDI survey id;composite-DTM source;... A cell counts as survey-based when it is not interpolated
    (flag 0), has soundings (n > 0) and carries a survey id (CDI). Cells that come only from composite DTMs
    (no CDI) are left out, the closest match to the raw multibeam labels of NW Africa.
    """
    from array import array
    lon, lat, dep = array("d"), array("d"), array("d")
    with zipfile.ZipFile(path) as z, z.open(z.namelist()[0]) as fh:
        for raw in io.TextIOWrapper(fh, encoding="latin-1"):
            p = raw.split(";")
            if len(p) < 11 or not p[10].strip() or p[7] != "0" or not p[6] or p[6] == "0" or not p[4]:
                continue
            x, y = float(p[0]), float(p[1])
            if WEST <= x < EAST and SOUTH < y <= NORTH:
                lon.append(x)
                lat.append(y)
                dep.append(-float(p[4]))
    return np.frombuffer(lon), np.frombuffer(lat), np.frombuffer(dep)


def labels(profile, lons, lats):
    lon, lat, dep = read_emo(EMO_ZIP)
    interp = np.zeros(lon.size, dtype=int)
    h, w = profile["height"], profile["width"]
    inside = (lon >= WEST) & (lon < EAST) & (lat > SOUTH) & (lat <= NORTH)
    col = np.floor((lon - WEST) / CELL).astype(int)
    row = np.floor((NORTH - lat) / CELL).astype(int)
    ok = inside & (row >= 0) & (row < h) & (col >= 0) & (col < w)
    survey = ok & (interp == 0) & np.isfinite(dep)
    s = np.bincount(row[survey] * w + col[survey], dep[survey], h * w)
    n = np.bincount(row[survey] * w + col[survey], minlength=h * w).astype("float64")
    # number of EMODnet cells (1/16 arc-minute lattice) whose centre falls in each 480 m cell
    step = 1 / 960
    elon = np.arange(np.floor(WEST / step) * step + step / 2, EAST, step)
    elat = np.arange(np.floor(SOUTH / step) * step + step / 2, NORTH, step)
    ecol = np.floor((elon[(elon >= WEST)] - WEST) / CELL).astype(int)
    erow = np.floor((NORTH - elat[elat > SOUTH]) / CELL).astype(int)
    tot = np.outer(np.bincount(erow, minlength=h)[:h], np.bincount(ecol, minlength=w)[:w]).ravel()
    with np.errstate(invalid="ignore", divide="ignore"):
        depth = np.where(n > 0, s / n, np.nan).reshape(h, w)
        frac = np.where(tot > 0, n / tot, 0).reshape(h, w)
    depth[depth >= 0] = np.nan  # sea floor only
    frac[np.isnan(depth)] = 0
    return depth.astype("float32"), frac.astype("float32")


def main():
    AEG.mkdir(parents=True, exist_ok=True)
    profile, lons, lats = grid()
    print(f"Aegean grid {profile['width']} x {profile['height']} cells")

    print("1) labels from EMODnet")
    depth, frac = labels(profile, lons, lats)
    write("depth_480m.tif", depth, profile)
    write("validfrac_480m.tif", frac, profile)
    lab = (frac >= MIN_VALIDFRAC) & np.isfinite(depth)
    print(f"  labelled cells: {lab.sum():,} ({lab.mean():.1%}); depth {np.nanmin(depth[lab]):.0f} .. "
          f"{np.nanmax(depth[lab]):.0f} m")

    print("2) inputs")
    grav, vgg = crop(GLOB / "grav_34.1.nc"), crop(GLOB / "curv_34.1.nc")
    gerr, age = crop(GLOB / "grav_error_34.1.nc"), crop(GLOB / "age.2020.1.GTS2012.1m.nc")
    sed = crop(globsed_path())
    for name, da in [("grav_480m.tif", grav), ("vgg_480m.tif", vgg), ("grav_error_480m.tif", gerr),
                     ("age_480m.tif", age), ("sed_480m.tif", sed)]:
        write(name, to_grid(da, lons, lats), profile)
    write("grav_bp_480m.tif", to_grid(bandpass(grav), lons, lats), profile)

    print("3) GEBCO: land mask, distance to coast, TID")
    de.RAW, de.OUT = RAW, AEG
    de.regrid_gebco(dict(profile))

    print("4) per-cell table")
    row, col = np.nonzero(lab)
    clon, clat = lons[col], lats[row]

    def g(name):
        with rasterio.open(AEG / name) as src:
            return src.read(1)[row, col].astype("float32")

    out = dict(row=row.astype("int32"), col=col.astype("int32"), lon=clon, lat=clat, depth=depth[row, col],
               validfrac=frac[row, col], tid_measured=g("tid_measured_frac_480m.tif"))
    out["grav"] = _at_cells(grav, clon, clat)
    out["grav_bp"] = _at_cells(bandpass(grav), clon, clat)
    for k in SMOOTH_KM:
        out[f"grav_s{k}"] = _at_cells(_smooth(grav, k), clon, clat)
    gx, gy = _gradients(grav)
    out["grav_dx"], out["grav_dy"] = _at_cells(gx, clon, clat), _at_cells(gy, clon, clat)
    out["vgg"] = _at_cells(vgg, clon, clat)
    out["vgg_s20"] = _at_cells(_smooth(vgg, 20), clon, clat)
    out["sed"], out["age"], out["dist_coast"] = g("sed_480m.tif"), g("age_480m.tif"), g("dist_coast_km_480m.tif")
    np.savez(AEG / "cells.npz", **out)
    print(f"  wrote {AEG / 'cells.npz'}")
    for f in FEATURES:
        v = out[f]
        print(f"   {f:11s} NaN {np.isnan(v).mean():6.1%}  range {np.nanmin(v):9.2f} .. {np.nanmax(v):9.2f}")


if __name__ == "__main__":
    main()
