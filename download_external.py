"""
Download the external datasets the project needs, crop them to our region
(plus a margin), and put them on the same ~480 m grid as data/depth_480m.tif.

Run from the repo root:
    uv run python download_external.py            # download + crop + regrid
    uv run python download_external.py --regrid   # only regrid (files already in data/raw/)

Raw downloads go to data/raw/ (git-ignored). Regridded outputs go to data/.

Datasets (see README / report for citations):
  Sandwell & Smith V34   free-air gravity, VGG (curv) and gravity error, 1 arc-min
                         https://topex.ucsd.edu/pub/global_grav_1min/
  Seton et al. 2020      seafloor (crustal) age grid, 1 arc-min, GTS2012 timescale
                         https://www.earthbyte.org/webdav/ftp/earthbyte/agegrid/2020/Grids/
  GlobSed v3             total sediment thickness, 5 arc-min (Straume et al. 2019)
                         Caltech Data mirror of the retired NCEI page
  GEBCO_2026 + TID       15 arc-sec elevation and type identifier grid.
                         NOT downloaded here: get a subset from https://download.gebco.net
                         (West -32, East -7, South 7, North 36, layers Bathymetry + TID,
                         format GeoTIFF) and unzip it into data/raw/gebco/.

The gravity grids are re-cropped with a 2-degree margin so band-pass filters
(up to ~160 km) have no edge effects inside the study area.
"""
import argparse
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import rasterio
import xarray as xr

# study area (must match data/depth_480m.tif) and the margin kept around it
WEST, EAST, SOUTH, NORTH = -30.0, -9.0, 9.0, 34.0
MARGIN = 2.0

RAW = Path("data/raw")
OUT = Path("data")
REF = OUT / "depth_480m.tif"

TOPEX = "https://topex.ucsd.edu/pub/global_grav_1min/"
DOWNLOADS = {
    # name: (url, file name on disk)
    "grav": (TOPEX + "grav_34.1.nc", "grav_34.1.nc"),
    "vgg": (TOPEX + "curv_34.1.nc", "curv_34.1.nc"),
    "grav_error": (TOPEX + "grav_error_34.1.nc", "grav_error_34.1.nc"),
    "age": ("https://www.earthbyte.org/webdav/ftp/earthbyte/agegrid/2020/Grids/age.2020.1.GTS2012.1m.nc",
            "age.2020.1.GTS2012.1m.nc"),
    "sed": ("https://data.caltech.edu/api/records/k4070-ngc79/files/GlobSed.zip/content", "GlobSed.zip"),
}


# --------------------------------------------------------------------- download
def download(url, dest):
    if dest.exists():
        print(f"  {dest.name}: already downloaded")
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  {dest.name}: downloading {url}")
    # some servers (EarthByte) refuse urllib's default User-Agent
    req = urllib.request.Request(url, headers={"User-Agent": "seafloorfromspace-download/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"    {done / 1e6:7.0f} / {total / 1e6:.0f} MB", end="\r")
    print()
    tmp.rename(dest)
    return dest


def find_2d_var(ds):
    return [v for v in ds.data_vars if ds[v].ndim == 2][0]


def lon_lat_names(da):
    lon = [d for d in da.dims if "lon" in d.lower() or d.lower() == "x"][0]
    lat = [d for d in da.dims if "lat" in d.lower() or d.lower() == "y"][0]
    return lon, lat


def crop_netcdf(src, dest):
    """Cut a global grid down to the study area + margin, longitudes in -180..180."""
    w, e, s, n = WEST - MARGIN, EAST + MARGIN, SOUTH - MARGIN, NORTH + MARGIN
    with xr.open_dataset(src) as ds:
        var = find_2d_var(ds)
        da = ds[var]
        lon, lat = lon_lat_names(da)
        if float(da[lon].max()) > 180:  # 0..360 grid -> -180..180
            da = da.assign_coords({lon: ((da[lon] + 180) % 360) - 180}).sortby(lon)
        lat_slice = slice(s, n) if da[lat].values[0] < da[lat].values[-1] else slice(n, s)
        sub = da.sel({lon: slice(w, e), lat: lat_slice}).load()
    sub.to_dataset(name=var).to_netcdf(dest)
    print(f"  {dest.name}: variable '{var}', cropped to {dict(sub.sizes)}")


def fetch_all(keep_global):
    RAW.mkdir(parents=True, exist_ok=True)
    glob = RAW / "global"
    glob.mkdir(exist_ok=True)

    for name, (url, fname) in DOWNLOADS.items():
        print(f"[{name}]")
        crop = RAW / f"{name}_crop.nc"
        if crop.exists():
            print(f"  {crop.name}: already there")
            continue
        src = download(url, glob / fname)
        if src.suffix == ".zip":
            with zipfile.ZipFile(src) as z:
                ncs = [m for m in z.namelist() if m.lower().endswith((".nc", ".grd"))]
                print(f"  zip contains: {ncs}")
                z.extract(ncs[0], glob)
                src = glob / ncs[0]
        crop_netcdf(src, crop)

    if not keep_global:
        shutil.rmtree(glob)
        print("Removed global files (use --keep-global to keep them).")


# ----------------------------------------------------------------------- regrid
def target_grid():
    with rasterio.open(REF) as ref:
        t, h, w = ref.transform, ref.height, ref.width
        profile = ref.profile
    lons = t.c + t.a * (np.arange(w) + 0.5)
    lats = t.f + t.e * (np.arange(h) + 0.5)
    return lons, lats, profile


def write_tif(path, array, profile):
    p = dict(profile, dtype="float32", nodata=np.nan, compress="deflate", tiled=True)
    with rasterio.open(path, "w", **p) as dst:
        dst.write(array.astype("float32"), 1)
    print(f"  wrote {path} {array.shape}")


def interp_to_grid(nc, lons, lats, method="linear"):
    with xr.open_dataset(nc) as ds:
        da = ds[find_2d_var(ds)].load()
    lon, lat = lon_lat_names(da)
    out = da.interp({lon: xr.DataArray(lons, dims="x"), lat: xr.DataArray(lats, dims="y")},
                    method=method)
    return out.transpose("y", "x").values


def regrid_all():
    lons, lats, profile = target_grid()
    jobs = {"grav_error": "grav_error_480m.tif", "age": "age_480m.tif", "sed": "sed_480m.tif"}
    for name, out in jobs.items():
        nc = RAW / f"{name}_crop.nc"
        if not nc.exists():
            print(f"  skip {name}: {nc} missing")
            continue
        write_tif(OUT / out, interp_to_grid(nc, lons, lats), profile)
    print("  (grav/vgg crops with margin are kept in data/raw/ for filtering; "
          "the existing data/grav_480m.tif and data/vgg_480m.tif are unchanged)")
    regrid_gebco(profile)


# ------------------------------------------------------------------------ GEBCO
# TID codes 10-17 are direct measurements (singlebeam, multibeam, seismic, ...);
# 40+ are predicted / interpolated, 0 is land. See the GEBCO TID documentation.
TID_MEASURED = range(10, 18)


def regrid_gebco(profile):
    from rasterio.warp import Resampling, reproject
    from scipy.spatial import cKDTree

    gdir = RAW / "gebco"
    tifs = sorted(gdir.glob("*.tif")) if gdir.exists() else []
    tid_tif = next((p for p in tifs if "tid" in p.name.lower()), None)
    elev_tif = next((p for p in tifs if "tid" not in p.name.lower()), None)
    if elev_tif is None or tid_tif is None:
        print(f"  skip GEBCO: put the GeoTIFF subset (elevation + TID) in {gdir}/")
        return
    print(f"  GEBCO elevation: {elev_tif.name}, TID: {tid_tif.name}")

    dst_shape = (profile["height"], profile["width"])

    def to_grid(src_arr, src_transform, how):
        dst = np.full(dst_shape, np.nan, dtype="float32")
        reproject(src_arr.astype("float32"), dst, src_transform=src_transform, src_crs="EPSG:4326",
                  dst_transform=profile["transform"], dst_crs="EPSG:4326", resampling=how)
        return dst

    with rasterio.open(elev_tif) as src:
        elev, et = src.read(1), src.transform
    with rasterio.open(tid_tif) as src:
        tid, tt = src.read(1), src.transform

    # mean GEBCO elevation (reference model only - never an input, it would leak labels)
    gebco = to_grid(elev, et, Resampling.average)
    write_tif(OUT / "gebco_480m.tif", gebco, profile)

    # land mask: more than half of the 15" GEBCO cells inside the 480 m cell are above sea level
    land_frac = to_grid((elev > 0).astype("float32"), et, Resampling.average)
    write_tif(OUT / "land_mask_480m.tif", (land_frac > 0.5).astype("float32"), profile)

    # share of each 480 m cell that GEBCO built from direct soundings (leakage check)
    measured = np.isin(tid, list(TID_MEASURED)).astype("float32")
    write_tif(OUT / "tid_measured_frac_480m.tif", to_grid(measured, tt, Resampling.average), profile)

    # distance to coast (km), great-circle, using coast pixels of the full GEBCO subset
    # (incl. the margin, so islands and coasts just outside the box count)
    land = elev > 0
    p = np.pad(land, 1, mode="edge")  # edge padding: the subset border is not a coast
    all_land_nbrs = p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    coast = land & ~all_land_nbrs
    rows, cols = np.nonzero(coast)
    clon = et.c + et.a * (cols + 0.5)
    clat = et.f + et.e * (rows + 0.5)

    def xyz(lon, lat):
        lo, la = np.radians(lon), np.radians(lat)
        return np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])

    tree = cKDTree(xyz(clon, clat))
    t = profile["transform"]
    lons = t.c + t.a * (np.arange(dst_shape[1]) + 0.5)
    lats = t.f + t.e * (np.arange(dst_shape[0]) + 0.5)
    dist = np.empty(dst_shape, dtype="float32")
    for i, la in enumerate(lats):  # row by row keeps memory small
        chord, _ = tree.query(xyz(lons, np.full_like(lons, la)))
        dist[i] = 2 * 6371.0 * np.arcsin(np.clip(chord / 2, 0, 1))
    dist[land_frac > 0.5] = 0.0
    write_tif(OUT / "dist_coast_km_480m.tif", dist, profile)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--regrid", action="store_true", help="skip downloading, only regrid")
    ap.add_argument("--keep-global", action="store_true", help="keep the global source files")
    args = ap.parse_args()
    if not REF.exists():
        sys.exit(f"{REF} not found: run from the repo root")
    if not args.regrid:
        fetch_all(args.keep_global)
    print("Regridding to the 480 m grid...")
    regrid_all()
