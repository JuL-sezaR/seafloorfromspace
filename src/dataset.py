"""
Per-cell table of the labelled cells: features + target, one row per cell (the "data contract").

    python -m src.dataset      # writes data/cells_480m.npz (~0.3 GB, not committed)

Arrays in the file (all length = number of labelled cells, ~2.98 M):
    row, col        position on the 480 m grid (use with src.split.load_roles to get train/val/test)
    lon, lat        cell centre - for maps and the split only, NEVER a model input
    depth           target (m, negative), validfrac (share of 40 m multibeam pixels in the cell)
    tid_measured    share of the cell GEBCO marks as directly measured - analysis only, never an input
    one array per name in FEATURES

Gravity-based features are computed on the 1 arc-min crops WITH their 2-degree margin
(data/raw/*_crop.nc) and then interpolated to the cell centres, so filters have no edge effects.
"""
import numpy as np
import rasterio
import xarray as xr

from src.features import BAND_KM, KM_PER_DEG_LAT, KM_PER_DEG_LON_EQ, bandpass, gaussian_lowpass_km
from src.split import DATA, load_labels

CELLS = DATA / "cells_480m.npz"
SMOOTH_KM = (5, 20, 50)   # Gaussian sigma of the smoothed gravity versions

FEATURES = (
    ["grav", "grav_bp"]
    + [f"grav_s{k}" for k in SMOOTH_KM]
    + ["grav_dx", "grav_dy", "vgg", "vgg_s20", "sed", "age", "dist_coast"]
)
FEATURE_INFO = {
    "grav": "free-air gravity anomaly (mGal)",
    "grav_bp": f"gravity band-passed {BAND_KM[0]:g}-{BAND_KM[1]:g} km",
    **{f"grav_s{k}": f"gravity smoothed, sigma {k} km" for k in SMOOTH_KM},
    "grav_dx": "east-west gravity gradient (mGal/km)",
    "grav_dy": "north-south gravity gradient (mGal/km)",
    "vgg": "vertical gravity gradient (Eotvos)",
    "vgg_s20": "VGG smoothed, sigma 20 km",
    "sed": "sediment thickness, GlobSed (m)",
    "age": "crustal age, Seton et al. 2020 (Ma); NaN on the continental margin",
    "dist_coast": "distance to coast from the GEBCO land mask (km)",
}


def _load_crop(name):
    with xr.open_dataset(DATA / "raw" / f"{name}_crop.nc") as ds:
        return ds["z"].load()


def _at_cells(da, lon, lat):
    pts = da.interp(lon=xr.DataArray(lon, dims="cell"), lat=xr.DataArray(lat, dims="cell"), method="linear")
    return pts.values.astype("float32")


def _smooth(da, sigma_km):
    lats = da["lat"].values
    dlat = abs(float(lats[1] - lats[0]))
    dlon = abs(float(da["lon"].values[1] - da["lon"].values[0]))
    return da.copy(data=gaussian_lowpass_km(da.values.astype("float64"), sigma_km, lats, dlat, dlon))


def _gradients(da):
    lats = da["lat"].values
    dlat = abs(float(lats[1] - lats[0]))
    dlon = abs(float(da["lon"].values[1] - da["lon"].values[0]))
    z = da.values.astype("float64")
    dy = np.gradient(z, axis=0) / (dlat * KM_PER_DEG_LAT) * np.sign(lats[1] - lats[0])
    km_x = dlon * KM_PER_DEG_LON_EQ * np.cos(np.radians(lats))[:, None]
    dx = np.gradient(z, axis=1) / km_x
    return da.copy(data=dx), da.copy(data=dy)


def build():
    depth, labelled, t = load_labels()
    row, col = np.nonzero(labelled)
    lon = t.c + t.a * (col + 0.5)
    lat = t.f + t.e * (row + 0.5)

    def grid(name):
        with rasterio.open(DATA / name) as src:
            return src.read(1)[row, col].astype("float32")

    out = dict(row=row.astype("int32"), col=col.astype("int32"), lon=lon, lat=lat,
               depth=depth[row, col].astype("float32"), validfrac=grid("validfrac_480m.tif"),
               tid_measured=grid("tid_measured_frac_480m.tif"))

    grav, vgg = _load_crop("grav"), _load_crop("vgg")
    out["grav"] = _at_cells(grav, lon, lat)
    out["grav_bp"] = _at_cells(bandpass(grav), lon, lat)
    for k in SMOOTH_KM:
        out[f"grav_s{k}"] = _at_cells(_smooth(grav, k), lon, lat)
    gx, gy = _gradients(grav)
    out["grav_dx"], out["grav_dy"] = _at_cells(gx, lon, lat), _at_cells(gy, lon, lat)
    out["vgg"] = _at_cells(vgg, lon, lat)
    out["vgg_s20"] = _at_cells(_smooth(vgg, 20), lon, lat)
    out["sed"] = grid("sed_480m.tif")
    out["age"] = grid("age_480m.tif")
    out["dist_coast"] = grid("dist_coast_km_480m.tif")

    np.savez(CELLS, **out)
    print(f"wrote {CELLS}: {row.size:,} cells")
    for f in FEATURES:
        v = out[f]
        print(f"  {f:11s} NaN {np.isnan(v).mean():6.2%}  range {np.nanmin(v):10.2f} .. {np.nanmax(v):10.2f}  {FEATURE_INFO[f]}")


def load_cells():
    with np.load(CELLS) as z:
        return {k: z[k] for k in z.files}


if __name__ == "__main__":
    build()
