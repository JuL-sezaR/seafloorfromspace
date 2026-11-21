import numpy as np
import pytest
import xarray as xr

from src.features import bandpass, sigma_for_cutoff


def _wave(lam_km, direction):
    lat = np.arange(-10, 10, 1 / 60)
    lon = np.arange(-15, 15, 1 / 60)
    LAT, LON = np.meshgrid(lat, lon, indexing="ij")
    km = LAT * 110.57 if direction == "ns" else LON * 111.32 * np.cos(np.radians(LAT))
    return xr.DataArray(np.sin(2 * np.pi * km / lam_km), coords=dict(lat=lat, lon=lon), dims=("lat", "lon"))


@pytest.mark.parametrize("direction", ["ns", "ew"])
@pytest.mark.parametrize("lam,expected,tol", [(5, 0.0, 0.02), (15, 0.5, 0.03), (40, 0.91, 0.03),
                                              (160, 0.5, 0.03), (600, 0.0, 0.08)])
def test_bandpass_response(direction, lam, expected, tol):
    bp = bandpass(_wave(lam, direction)).values[300:-300, 300:-300]  # away from the borders
    assert np.abs(bp).max() == pytest.approx(expected, abs=tol)


def test_sigma_for_cutoff_half_response():
    s = sigma_for_cutoff(100.0)
    k = 2 * np.pi / 100.0
    assert np.exp(-(k * s) ** 2 / 2) == pytest.approx(0.5)
