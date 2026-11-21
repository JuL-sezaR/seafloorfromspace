"""
Engineered input features on the 480 m grid.

Band-pass gravity (Smith & Sandwell 1997 style): keep wavelengths between ~15 and ~160 km, where
gravity and topography are most coherent. Filtering is done on the 1 arc-min gravity crop WITH its
2-degree margin (data/raw/grav_crop.nc from download_external.py), so the study area has no edge
effects, and only then interpolated to the 480 m grid.

    python -m src.features      # writes data/grav_bp_480m.tif
"""
import numpy as np
import rasterio
import xarray as xr
from scipy.ndimage import gaussian_filter1d

from src.split import DATA

KM_PER_DEG_LAT = 110.57
KM_PER_DEG_LON_EQ = 111.32
BAND_KM = (15.0, 160.0)


def sigma_for_cutoff(wavelength_km):
    """Gaussian sigma (km) whose low-pass response is 0.5 at the given wavelength."""
    return wavelength_km * np.sqrt(np.log(2) / 2) / np.pi


def gaussian_lowpass_km(a, sigma_km, lats, dlat_deg, dlon_deg, mode="reflect"):
    """Gaussian low-pass with sigma in km on a lat/lon grid (rows = lats).

    Separable: one pass along latitude with a constant sigma, then a pass along longitude per row
    with a sigma that grows towards the poles (a degree of longitude shrinks with cos(lat)).
    """
    out = gaussian_filter1d(a, sigma_km / (dlat_deg * KM_PER_DEG_LAT), axis=0, mode=mode)
    for i, lat in enumerate(lats):
        px = dlon_deg * KM_PER_DEG_LON_EQ * np.cos(np.radians(lat))
        out[i] = gaussian_filter1d(out[i], sigma_km / px, mode=mode)
    return out


def bandpass(da, band_km=BAND_KM):
    """Band-pass a 2-D (lat, lon) DataArray: low-pass(short cutoff) - low-pass(long cutoff)."""
    lats = da["lat"].values
    dlat = abs(float(lats[1] - lats[0]))
    dlon = abs(float(da["lon"].values[1] - da["lon"].values[0]))
    a = da.values.astype("float64")
    short = gaussian_lowpass_km(a.copy(), sigma_for_cutoff(band_km[0]), lats, dlat, dlon)
    long_ = gaussian_lowpass_km(a.copy(), sigma_for_cutoff(band_km[1]), lats, dlat, dlon)
    return da.copy(data=short - long_)


def to_480m_grid(da):
    """Bilinear interpolation of a (lat, lon) DataArray onto the cell centres of depth_480m.tif."""
    with rasterio.open(DATA / "depth_480m.tif") as ref:
        t, h, w, profile = ref.transform, ref.height, ref.width, ref.profile
    lons = t.c + t.a * (np.arange(w) + 0.5)
    lats = t.f + t.e * (np.arange(h) + 0.5)
    out = da.interp(lon=xr.DataArray(lons, dims="x"), lat=xr.DataArray(lats, dims="y"), method="linear")
    return out.transpose("y", "x").values.astype("float32"), profile


def write_like_reference(path, array, profile):
    p = dict(profile, dtype="float32", nodata=np.nan, compress="deflate", tiled=True)
    with rasterio.open(path, "w", **p) as dst:
        dst.write(array.astype("float32"), 1)
    print("wrote", path)


def make_bandpass_gravity():
    with xr.open_dataset(DATA / "raw" / "grav_crop.nc") as ds:
        grav = ds["z"].load()
    bp, profile = to_480m_grid(bandpass(grav))
    write_like_reference(DATA / "grav_bp_480m.tif", bp, profile)
    return bp


if __name__ == "__main__":
    make_bandpass_gravity()
