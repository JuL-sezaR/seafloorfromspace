"""
Quick first look at a GeoTIFF (e.g. the PANGAEA NW Africa multibeam grid or a GEBCO tile).

run with:
python inspect_tif.py "path"
"""
import sys

import matplotlib.pyplot as plt
import numpy as np
import rasterio

path = sys.argv[1] if len(sys.argv) > 1 else "your_file.tif"

with rasterio.open(path) as src:
    print("File:          ", path)
    print("Size (cols x rows):", src.width, "x", src.height)
    print("Bands:         ", src.count)
    print("Data type:     ", src.dtypes[0])
    print("CRS:           ", src.crs)
    print("Pixel size:    ", src.res, "(units of the CRS: metres if projected, degrees if EPSG:4326)")
    print("Bounds:        ", src.bounds)
    print("NoData value:  ", src.nodata)

    # Read a downsampled version so huge grids don't eat all your RAM
    step = max(1, max(src.width, src.height) // 2000)
    data = src.read(
        1,
        out_shape=(src.height // step, src.width // step),
        masked=True,  # hides NoData pixels
    )

valid = data.compressed()
print(f"\nValid (non-gap) pixels: {valid.size / data.size:.1%} of the grid")
if valid.size:
    print(f"Depth/elevation range: {valid.min():.1f} to {valid.max():.1f}")
    print(f"Mean: {valid.mean():.1f}, median: {np.median(valid):.1f}")

plt.figure(figsize=(9, 7))
plt.imshow(data, cmap="viridis")
plt.colorbar(label="value (m for bathymetry; negative = below sea level)")
plt.title(f"{path}  (shown at 1/{step} resolution, gaps in white)")
plt.tight_layout()
plt.savefig("quicklook.png", dpi=150)
print("\nSaved quicklook.png")
plt.show()