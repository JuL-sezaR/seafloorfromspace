"""
Leakage tests: corrupt the labels a model must NOT see and check that its test predictions do not move.
A control corrupts labels it SHOULD see and checks that the predictions do move (so the test can fail).
"""
import numpy as np
import pytest

from src.split import ROLE_TEST, ROLE_TRAIN, ROLE_VAL
from tests.conftest import needs_data

pytestmark = needs_data


def _corrupt(depth, mask, seed=7):
    out = depth.copy()
    out[mask] += np.random.default_rng(seed).choice([-1000.0, 1000.0], mask.sum())
    return out


# ------------------------------------------------------------------ Baseline 1
@pytest.fixture(scope="module")
def baseline_preds(labels, roles0, g_bp):
    from src.linear_baseline import fit_predict
    depth, _, t = labels
    return fit_predict(depth, roles0, t, g_bp)


def test_baseline1_ignores_non_train_labels(labels, roles0, g_bp, perturbed_depth, baseline_preds):
    from src.linear_baseline import fit_predict
    _, _, t = labels
    p2 = fit_predict(perturbed_depth, roles0, t, g_bp)
    test = roles0 == ROLE_TEST
    for k in ("sounding trend only", "sounding trend + k * g_bp"):
        assert np.array_equal(baseline_preds[k][test], p2[k][test]), k


def test_baseline1_control_train_labels_matter(labels, roles0, g_bp, baseline_preds):
    from src.linear_baseline import fit_predict
    depth, _, t = labels
    p2 = fit_predict(_corrupt(depth, roles0 == ROLE_TRAIN), roles0, t, g_bp)
    test = roles0 == ROLE_TEST
    assert not np.allclose(baseline_preds["sounding trend + k * g_bp"][test], p2["sounding trend + k * g_bp"][test])


def test_physical_trend_ignores_non_train_labels(labels, roles0, g_bp, perturbed_depth):
    from src.linear_baseline import fit_predict, read
    depth, _, t = labels
    age, sed = read("age_480m.tif"), read("sed_480m.tif")
    a = fit_predict(depth, roles0, t, g_bp, age, sed, shrink=1.0)["physical trend + k * g_bp"]
    b = fit_predict(perturbed_depth, roles0, t, g_bp, age, sed, shrink=1.0)["physical trend + k * g_bp"]
    test = roles0 == ROLE_TEST
    assert np.array_equal(a[test], b[test])


# ---------------------------------------------------------------------- Ridge
def test_ridge_ignores_non_train_labels(labels, roles0, perturbed_depth):
    from src.cnn import ridge_grid
    from src.dataset import load_cells
    depth, _, _ = labels
    cells = load_cells()
    rc = roles0[cells["row"], cells["col"]]
    a = ridge_grid(cells, rc, 0, depth.shape)
    cells2 = dict(cells, depth=perturbed_depth[cells["row"], cells["col"]].astype("float32"))
    b = ridge_grid(cells2, rc, 0, depth.shape)
    test = roles0 == ROLE_TEST
    assert np.array_equal(a[test], b[test])
    # control
    cells3 = dict(cells, depth=_corrupt(depth, roles0 == ROLE_TRAIN)[cells["row"], cells["col"]].astype("float32"))
    assert not np.allclose(a[test], ridge_grid(cells3, rc, 0, depth.shape)[test])


# -------------------------------------------------------------------- LightGBM
def test_lightgbm_ignores_test_labels(labels, roles0):
    """Same protocol as src.tabular_models (train sample + early stopping on validation)."""
    import lightgbm as lgb

    from src.dataset import FEATURES, load_cells
    from src.tabular_models import LGB_PARAMS, TRAIN_SAMPLE, VAL_SAMPLE, sample
    depth, _, _ = labels
    cells = load_cells()
    X = np.column_stack([cells[f] for f in FEATURES]).astype("float32")
    rc = roles0[cells["row"], cells["col"]]

    def run(y):
        rng = np.random.default_rng(0)
        tr = sample(np.flatnonzero(rc == ROLE_TRAIN), TRAIN_SAMPLE, rng)
        va = sample(np.flatnonzero(rc == ROLE_VAL), VAL_SAMPLE, rng)
        m = lgb.LGBMRegressor(random_state=0, **dict(LGB_PARAMS, n_estimators=200))
        m.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], callbacks=[lgb.early_stopping(20, verbose=False)])
        return m.predict(X[rc == ROLE_TEST])

    y = cells["depth"].astype("float64")
    y_bad = _corrupt(depth, roles0 == ROLE_TEST)[cells["row"], cells["col"]]
    assert np.array_equal(run(y), run(y_bad))


# ---------------------------------------------------------------------- U-Net
def test_unet_ignores_test_labels(labels, roles0):
    """End to end (1 epoch, direct variant): corrupting TEST depths must not change test predictions.
    Validation labels are used for early stopping by design, so they are left alone."""
    import torch

    from src.cnn import INPUTS, load_inputs, train_one
    depth, _, t = labels
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x = load_inputs(INPUTS)
    d32 = depth.astype("float32")
    test = roles0 == ROLE_TEST
    bad = _corrupt(depth, test).astype("float32")
    a, *_ = train_one("direct", 0, x, d32, roles0, None, t, device, max_epochs=1)
    b, *_ = train_one("direct", 0, x, bad, roles0, None, t, device, max_epochs=1)
    assert np.isfinite(a[test]).all()
    assert np.allclose(a[test], b[test], atol=1e-3)
