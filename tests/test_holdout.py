"""Self-checks for experiments/holdout.py: the freeze guard, the verdict rule for 5 seeds and the tile statistics.
None of these tests loads seeds 10-14."""
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_protocol_is_frozen_only_when_the_status_line_says_so():
    from experiments.holdout import protocol_is_frozen
    assert protocol_is_frozen("# Holdout protocol\n\n**Status: FROZEN, 24 Nov 2026.** Binding.\n")
    assert not protocol_is_frozen("**Status: DRAFT, 22 Nov 2026.** becomes binding when a commit sets it to \"FROZEN\"")
    assert not protocol_is_frozen("some text\nthe plan is FROZEN later\n")


def test_the_holdout_is_used_up():
    """Frozen on 23 Nov and run once: the real protocol is FROZEN and the committed result blocks a second run."""
    from experiments.holdout import RESULT, check_ready, protocol_is_frozen
    text = (ROOT / "docs" / "holdout_protocol.md").read_text(encoding="utf-8")
    assert protocol_is_frozen(text) and RESULT.exists()
    with pytest.raises(SystemExit, match="already exists"):
        check_ready(text, [], RESULT.exists())


def test_check_ready_refuses_unless_frozen_clean_and_unused():
    from experiments.holdout import check_ready
    frozen = "**Status: FROZEN, 24 Nov 2026.**"
    check_ready(frozen, [], False)                                    # all conditions met: no exception
    with pytest.raises(SystemExit, match="FROZEN"):
        check_ready("**Status: DRAFT**", [], False)
    with pytest.raises(SystemExit, match="uncommitted"):
        check_ready(frozen, [" M src/cnn.py"], False)
    with pytest.raises(SystemExit, match="already exists"):
        check_ready(frozen, [], True)


def test_seeds_for_dev_and_holdout():
    from experiments.holdout import seeds_for
    assert seeds_for(dev=True) == (0, 1, 2, 3, 4)
    assert seeds_for(dev=False) == (10, 11, 12, 13, 14)


def test_verdict_for_five_seeds():
    from experiments.holdout import verdict
    assert verdict(np.array([5.0, 4.0, 6.0, 3.0, 2.0])) == "confirmed"
    assert verdict(np.array([10.0, 12.0, 9.0, 11.0, -1.0])) == "supported"          # 4/5 and mean 8.2 > std
    assert verdict(np.array([10.0, -9.0, 8.0, 9.0, -1.0])) == "not confirmed"       # 3/5
    assert verdict(np.array([1.0, 10.0, -8.0, 2.0, 3.0])) == "not confirmed"        # 4/5 but mean 1.6 < std


def _toy_tiles():
    """6 tiles; model 'a' has exactly half the squared error of 'b' everywhere."""
    S = np.column_stack([np.full(6, 50.0), np.full(6, 100.0)])
    N = np.full(6, 10.0)
    return S, N, ["a", "b"]


def test_tile_level_counts_tiles_won_and_cell_weighted_difference():
    from experiments.holdout import tile_level
    S, N, models = _toy_tiles()
    res = tile_level(S, N, models, [("a", "b")])["a vs b"]
    assert res["tiles"] == 6 and res["a_wins"] == 6
    assert res["cell_weighted_diff"] < 0 and res["median_diff"] < 0


def test_bootstrap_excludes_zero_for_a_uniformly_better_model():
    from experiments.holdout import bootstrap_pairs
    S, N, models = _toy_tiles()
    S = S * np.array([[1.0, 1.0]]) + np.arange(6)[:, None] * 0.1              # tiny tile-to-tile variation
    res = bootstrap_pairs(S, N, models, [("a", "b")], n_boot=300)["a - b"]
    assert res["hi"] < 0 and res["excludes_zero"] and res["p_a_better"] == 1.0


def test_tile_keys_follow_two_degree_tiles():
    from experiments.holdout import tile_keys

    class T:   # minimal affine stand-in: lon = c + a*(col+.5), lat = f + e*(row+.5)
        c, a, f, e = -30.0, 0.5, 34.0, -0.5
    keys = tile_keys(np.array([0, 3 * 10 + 7]), 10, T)       # (row 0, col 0) and (row 3, col 7), grid width 10
    assert keys[0] == -30 * 1000 + 32        # lon -29.75, lat 33.75 -> tile corner (-30, 32)
    assert keys[1] == -28 * 1000 + 32        # lon -26.25, lat 32.25 -> tile corner (-28, 32)
