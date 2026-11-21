import numpy as np
import pytest

from src.evaluate import by_group, evaluate_grid, metrics, summarize_runs


def test_metrics_hand_computed():
    m = metrics([-100, -200, -300, -400], [-90, -260, -300, -200])  # errors +10 -60 0 +200
    assert m["n"] == 4
    assert m["rmse"] == pytest.approx(np.sqrt((100 + 3600 + 0 + 40000) / 4))
    assert m["mae"] == pytest.approx(67.5)
    assert m["bias"] == pytest.approx(37.5)        # prediction - truth; positive = too shallow
    assert m["within_100m"] == pytest.approx(0.75)  # |200| is outside


def test_within_100m_boundary_inclusive():
    assert metrics([0, 0], [100, -100.0001])["within_100m"] == pytest.approx(0.5)


@pytest.mark.parametrize("pred", [[np.nan, 1, 1], [np.inf, 1, 1]])
def test_metrics_refuses_bad_predictions(pred):
    with pytest.raises(ValueError):
        metrics([1, 2, 3], pred)


def test_metrics_refuses_bad_truth_and_shapes():
    with pytest.raises(ValueError):
        metrics([np.nan, 2, 3], [1, 2, 3])
    with pytest.raises(ValueError):
        metrics([1, 2, 3], [1, 2])
    with pytest.raises(ValueError):
        metrics([], [])


def test_evaluate_grid_uses_only_requested_role():
    depth = np.array([[-1.0, -2.0], [-3.0, -4.0]])
    pred = np.array([[-1.0, 999.0], [-3.0, 999.0]])  # wrong only where role != 2
    role = np.array([[2, 0], [2, 1]])
    assert evaluate_grid(pred, depth, role, 2)["rmse"] == 0.0


def test_by_group_and_summary():
    g = by_group([0, 0, 0, 0], [1, 1, 3, 3], ["a", "a", "b", "b"])
    assert g["a"]["mae"] == 1 and g["b"]["mae"] == 3
    s = summarize_runs([metrics([0], [1]), metrics([0], [3])])
    assert s["n"][0] == 2
    assert s["rmse"][0] == pytest.approx(2.0)
    assert s["rmse"][1] == pytest.approx(np.std([1, 3], ddof=1))  # sample std, as reported
