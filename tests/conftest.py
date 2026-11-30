"""Shared fixtures. Tests that need the data grids are skipped when data/ is not there."""
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA_FILES = ("depth_480m.tif", "grav_bp_480m.tif", "age_480m.tif", "sed_480m.tif", "cells_480m.npz")
HAS_DATA = all((ROOT / "data" / name).exists() for name in DATA_FILES)
needs_data = pytest.mark.skipif(not HAS_DATA, reason="data grids not available (run download_external.py etc.)")


@pytest.fixture(scope="session")
def labels():
    from src.split import load_labels
    depth, labelled, transform = load_labels()
    return depth.astype("float64"), labelled, transform


@pytest.fixture(scope="session")
def roles0():
    from src.split import load_roles
    return load_roles(0)


@pytest.fixture(scope="session")
def g_bp():
    from src.linear_baseline import read
    return read("grav_bp_480m.tif")


@pytest.fixture(scope="session")
def perturbed_depth(labels, roles0):
    """Depth with every NON-train labelled cell (val, test, buffer) changed by +/-1000 m.
    A leak-free model fitted on seed 0 must give identical predictions with this input."""
    from src.split import ROLE_TRAIN
    depth, labelled, _ = labels
    rng = np.random.default_rng(123)
    out = depth.copy()
    other = labelled & (roles0 != ROLE_TRAIN)
    out[other] += rng.choice([-1000.0, 1000.0], other.sum())
    return out
