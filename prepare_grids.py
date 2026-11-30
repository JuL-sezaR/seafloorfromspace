"""
Step 1 of the bathymetry project: put the multibeam labels and the satellite
gravity inputs onto ONE common grid (~480 m pixels), memory-safely.

What it produces (all GeoTIFFs, same size, same pixels, EPSG:4326):
    depth_480m.tif      mean multibeam depth per cell (target / label), NaN where no data
    validfrac_480m.tif  fraction (0-1) of 40 m multibeam pixels that had data in each cell
    grav_480m.tif       free-air gravity anomaly (mGal), Sandwell & Smith V34
    vgg_480m.tif        vertical gravity gradient (Eotvos), Sandwell & Smith V34

All four are written to data/ (where src.split, src.dataset and download_external.py read them). They are
committed in git, so this script is only needed to rebuild them from the sources:

    uv run python prepare_grids.py --multibeam <PANGAEA 994084 GeoTIFF> --grav <grav_*.nc> --vgg <curv_*.nc>
"""
import argparse
from pathlib import Path


import numpy as np
import rasterio
import xarray as xr
from rasterio.transform import Affine

OUT = Path(__file__).resolve().parent / "data"
FACTOR = 12          # 12 x 40 m source pixels -> ~480 m target cells
ROWS_PER_CHUNK = 60  # target rows processed at once (60*12 = 720 source rows, ~85 MB)
# ---------------------------------------------------------------------------


def write_tif(path, array, transform, nodata=np.nan):
    profile = dict(
        driver="GTiff", height=array.shape[0], width=array.shape[1], count=1,
        dtype="float32", crs="EPSG:4326", transform=transform, nodata=nodata,
        compress="deflate", tiled=True,
    )
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(array.astype("float32"), 1)
    print("  wrote", path, array.shape)


def block_average_multibeam(path, factor):
    """Mean depth and valid fraction in factor x factor blocks, read in strips."""
    with rasterio.open(path) as src:
        nodata = src.nodata
        out_h, out_w = src.height // factor, src.width // factor
        depth = np.full((out_h, out_w), np.nan, dtype="float32")
        frac = np.zeros((out_h, out_w), dtype="float32")

        for r0 in range(0, out_h, ROWS_PER_CHUNK):
            r1 = min(r0 + ROWS_PER_CHUNK, out_h)
            window = rasterio.windows.Window(0, r0 * factor, out_w * factor, (r1 - r0) * factor)
            block = src.read(1, window=window).astype("float32")
            valid = np.isfinite(block) & (block != nodata)  # also right when nodata is NaN or unset
            block[~valid] = 0.0

            # reshape to (rows, factor, cols, factor) and sum each block
            shp = (r1 - r0, factor, out_w, factor)
            n_valid = valid.reshape(shp).sum(axis=(1, 3))
            s = block.reshape(shp).sum(axis=(1, 3))

            with np.errstate(invalid="ignore", divide="ignore"):
                depth[r0:r1] = np.where(n_valid > 0, s / n_valid, np.nan)
            frac[r0:r1] = n_valid / factor**2
            print(f"  multibeam rows {r0}-{r1} of {out_h}", end="\r")

        t = src.transform
        out_transform = Affine(t.a * factor, t.b, t.c, t.d, t.e * factor, t.f)
    print()
    return depth, frac, out_transform


def cell_centres(transform, shape):
    h, w = shape
    lons = transform.c + transform.a * (np.arange(w) + 0.5)
    lats = transform.f + transform.e * (np.arange(h) + 0.5)
    return lons, lats


def resample_netcdf(path, lons, lats):
    """Bilinear-interpolate a global GMT-style netCDF grid onto our cell centres."""
    ds = xr.open_dataset(path)
    var = [v for v in ds.data_vars if ds[v].ndim == 2][0]
    da = ds[var]
    lon_name = [d for d in da.dims if "lon" in d.lower() or d.lower() == "x"][0]
    lat_name = [d for d in da.dims if "lat" in d.lower() or d.lower() == "y"][0]

    # handle grids stored as 0..360 longitude
    target_lons = lons.copy()
    if float(da[lon_name].max()) > 180:
        target_lons = np.where(target_lons < 0, target_lons + 360, target_lons)

    # crop first (with a margin) so interpolation stays small and fast
    pad = 0.1
    lat_vals = da[lat_name].values
    lat_slice = (slice(lats.min() - pad, lats.max() + pad) if lat_vals[0] < lat_vals[-1]
                 else slice(lats.max() + pad, lats.min() - pad))
    sub = da.sel({lon_name: slice(target_lons.min() - pad, target_lons.max() + pad),
                  lat_name: lat_slice}).load()
    print(f"  {path}: variable '{var}', cropped to {sub.shape}")

    out = sub.interp({lon_name: xr.DataArray(target_lons, dims="x"),
                      lat_name: xr.DataArray(lats, dims="y")}, method="linear")
    return out.transpose("y", "x").values.astype("float32")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--multibeam", required=True, help="PANGAEA 994084 multibeam GeoTIFF (~40 m pixels)")
    ap.add_argument("--grav", required=True, help="Sandwell & Smith V34 gravity anomaly netCDF (grav_*.nc)")
    ap.add_argument("--vgg", required=True, help="Sandwell & Smith V34 vertical gravity gradient netCDF (curv_*.nc)")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)

    print("1) Block-averaging multibeam (this takes a few minutes)...")
    depth, frac, transform = block_average_multibeam(args.multibeam, FACTOR)
    write_tif(OUT / "depth_480m.tif", depth, transform)
    write_tif(OUT / "validfrac_480m.tif", frac, transform)
    print(f"  cells with any data: {np.isfinite(depth).mean():.1%}, "
          f"cells >=50% covered: {(frac >= 0.5).mean():.1%}")

    lons, lats = cell_centres(transform, depth.shape)

    print("2) Resampling gravity anomaly...")
    write_tif(OUT / "grav_480m.tif", resample_netcdf(args.grav, lons, lats), transform)

    print("3) Resampling vertical gravity gradient...")
    write_tif(OUT / "vgg_480m.tif", resample_netcdf(args.vgg, lons, lats), transform)

    print("\nDone. All four GeoTIFFs share the same grid and can be stacked pixel-by-pixel.")