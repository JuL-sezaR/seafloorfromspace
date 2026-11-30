"""prepare_grids: missing multibeam pixels must not count as valid, whatever the source's nodata value is."""
import numpy as np
import pytest
import rasterio
from rasterio.transform import Affine

from prepare_grids import block_average_multibeam


@pytest.mark.parametrize("nodata", [-9999.0, np.nan, None])
def test_missing_pixels_do_not_count_as_valid(tmp_path, nodata):
    hole = np.nan if nodata is None else nodata
    data = np.full((2, 4), -1000.0, dtype="float32")
    data[0, :2] = hole  # first 2x2 block: half missing
    data[:, 2:] = hole  # second block: all missing
    path = tmp_path / "multibeam.tif"
    with rasterio.open(path, "w", driver="GTiff", height=2, width=4, count=1, dtype="float32", nodata=nodata,
                       crs="EPSG:4326", transform=Affine(0.1, 0, -20.0, 0, -0.1, 20.0)) as dst:
        dst.write(data, 1)

    depth, frac, _ = block_average_multibeam(path, 2)

    np.testing.assert_array_equal(frac, [[0.5, 0.0]])
    assert depth[0, 0] == -1000.0
    assert np.isnan(depth[0, 1])
