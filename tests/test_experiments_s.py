"""Self-checks for the S1-S4 experiments (docs/experiments_s.md). Pure-function tests need no data."""
import numpy as np

from src.split import HOLDOUT_SEEDS
from tests.conftest import needs_data


# ----------------------------------------------------------------------------- shared helpers
def test_all_seeds_are_0_to_9():
    from experiments.s_common import ALL_SEEDS
    assert ALL_SEEDS == list(range(10))
    assert not set(ALL_SEEDS) & set(HOLDOUT_SEEDS)


def test_verdict_rules():
    from experiments.s_common import verdict
    assert verdict(np.ones(10)) == "confirmed"
    assert verdict(np.array([1.0] * 8 + [-0.1] * 2) * 5.0) == "supported"
    assert verdict(np.array([1.0, -1.0] * 5)) == "not confirmed"


@needs_data
def test_draw_samples_matches_tabular_models():
    from experiments.s_common import draw_samples, fit_ridge, load_table
    from src.evaluate import metrics
    from src.split import ROLE_TEST, load_roles
    X, y, cells = load_table()
    role = load_roles(0)[cells["row"], cells["col"]]
    tr, va, te = draw_samples(role, 0)
    assert (role[te] == ROLE_TEST).all() and te.size == (role == ROLE_TEST).sum()
    rmse = metrics(y[te], fit_ridge(X, y, tr).predict(X[te]))["rmse"]
    assert abs(rmse - 342.1) < 0.05
