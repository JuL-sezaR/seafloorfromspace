"""Self-checks for the S1-S7 experiments (docs/experiments_s.md). Pure-function tests need no data."""
import numpy as np
import pytest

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


# ----------------------------------------------------------------------------- S1
def test_weights_finite_clipped_mean_one():
    from experiments.s1_gravity_error import inverse_error_weights
    err = np.concatenate([np.linspace(0.21, 1.0, 1000), [36.8] * 5, [0.0]])  # heavy tail and a zero
    idx = np.arange(err.size)
    w = inverse_error_weights(err, 2.0, idx)
    assert np.isfinite(w).all()
    assert abs(w[idx].mean() - 1.0) < 1e-6
    assert w.max() / w.min() < 100   # unclipped 1/err^2 spans a factor of about 2e7 here


def test_weights_handle_equal_errors():
    from experiments.s1_gravity_error import inverse_error_weights
    w = inverse_error_weights(np.full(50, 0.7), 1.0, np.arange(50))
    assert np.allclose(w, 1.0)


@needs_data
def test_grav_err_at_cells_is_aligned_and_positive():
    from experiments.s1_gravity_error import grav_err_at_cells
    from src.dataset import load_cells
    cells = load_cells()
    g = grav_err_at_cells(cells)
    assert g.shape == cells["depth"].shape and np.isfinite(g).all() and g.min() > 0


# ----------------------------------------------------------------------------- S2
def _toy_grid():
    """8 tiles of 2x2 cells (grid 4x8); all train except one val, one test and one unlabelled cell."""
    tiles = np.repeat(np.repeat(np.arange(8).reshape(2, 4), 2, axis=0), 2, axis=1)
    role = np.zeros(tiles.shape, dtype="int8")
    role[0, 0], role[0, 1], role[1, 0] = 1, 2, -1
    return role, tiles


def test_subset_fraction_one_is_identity():
    from experiments.s2_label_efficiency import subset_train_tiles
    role, tiles = _toy_grid()
    assert np.array_equal(subset_train_tiles(role, tiles, 3, 1.0), role)


def test_subset_keeps_the_requested_number_of_tiles_and_is_nested():
    from experiments.s2_label_efficiency import subset_train_tiles
    role, tiles = _toy_grid()
    kept = {f: set(np.unique(tiles[subset_train_tiles(role, tiles, 3, f) == 0])) for f in (0.1, 0.25, 0.5, 1.0)}
    assert [len(kept[f]) for f in (0.1, 0.25, 0.5, 1.0)] == [1, 2, 4, 8]
    assert kept[0.1] <= kept[0.25] <= kept[0.5] <= kept[1.0]


def test_subset_leaves_val_test_and_unlabelled_untouched():
    from experiments.s2_label_efficiency import subset_train_tiles
    role, tiles = _toy_grid()
    out = subset_train_tiles(role, tiles, 3, 0.25)
    other = role != 0
    assert np.array_equal(out[other], role[other])


def test_dropped_train_cells_become_buffer_role_not_train():
    from experiments.s2_label_efficiency import subset_train_tiles
    role, tiles = _toy_grid()
    out = subset_train_tiles(role, tiles, 3, 0.25)
    changed = out != role
    assert (role[changed] == 0).all() and (out[changed] == 3).all()
    kept_tiles = set(np.unique(tiles[out == 0]))
    assert not kept_tiles & set(np.unique(tiles[changed]))   # a tile is either kept whole or dropped whole


@needs_data
def test_tile_grid_has_the_70_labelled_tiles():
    from experiments.s2_label_efficiency import tile_grid
    from src.split import load_labels
    depth, labelled, transform = load_labels()
    tiles = tile_grid(transform, depth.shape)
    assert tiles.shape == depth.shape and len(np.unique(tiles[labelled])) == 70


@needs_data
def test_fraction_one_reproduces_seed0():
    from experiments.s2_label_efficiency import run_seed
    res = run_seed(0, 1.0, ("baseline1", "ridge"))
    assert abs(res["ridge"]["rmse"] - 342.1) < 0.05
    assert abs(res["baseline1"]["rmse"] - 912.7) < 0.05


def test_claim_l2_rule():
    from experiments.s2_label_efficiency import claim_l2
    assert claim_l2(np.full(10, 5.0)) == "confirmed"
    assert claim_l2(np.array([5.0] * 8 + [20.0] * 2)) == "supported"
    assert claim_l2(np.array([5.0] * 7 + [20.0] * 3)) == "not confirmed"


# ----------------------------------------------------------------------------- S3
def test_coherence_of_identical_signals_is_one():
    from experiments.s3_coherence import ensemble_coherence
    a = np.random.default_rng(0).normal(size=(40, 128))
    res = ensemble_coherence(a, a, 0.45)
    assert res["n"] == 40
    assert np.allclose(res["coherence"], 1.0, atol=1e-9) and np.allclose(res["gain"], 1.0, atol=1e-9)


def test_coherence_of_independent_noise_is_low():
    from experiments.s3_coherence import ensemble_coherence
    rng = np.random.default_rng(1)
    res = ensemble_coherence(rng.normal(size=(200, 128)), rng.normal(size=(200, 128)), 0.45)
    assert res["coherence"].mean() < 0.1


def test_coherence_of_scaled_signal_has_gain_half():
    from experiments.s3_coherence import ensemble_coherence
    a = np.random.default_rng(2).normal(size=(40, 128))
    res = ensemble_coherence(0.5 * a, a, 0.45)
    assert np.allclose(res["coherence"], 1.0, atol=1e-9) and np.allclose(res["gain"], 0.5, atol=1e-9)


def test_coherence_ignores_a_linear_trend_and_excludes_zero_frequency():
    from experiments.s3_coherence import ensemble_coherence
    a = np.random.default_rng(3).normal(size=(40, 128))
    res = ensemble_coherence(a + 5.0 * np.arange(128) + 100.0, a, 0.5)
    assert np.allclose(res["coherence"], 1.0, atol=1e-6)
    assert abs(res["wavelength_km"][0] - 64.0) < 1e-9     # 128 cells * 0.5 km = 64 km is the longest wavelength


def test_extract_windows_inside_runs():
    from experiments.s3_coherence import extract_windows
    mask = np.zeros((2, 300), dtype=bool)
    mask[0, 10:140] = True       # run of 130 -> exactly one window of 128
    mask[0, 150:250] = True      # run of 100 -> none
    w = extract_windows(mask, 128, axis=1)
    assert w.tolist() == [[0, 10]]
    assert mask[0, 10:138].all()
    assert extract_windows(mask.T.copy(), 128, axis=0).tolist() == [[0, 10]]   # same cells seen north-south


def test_cut_windows_returns_the_requested_slices():
    from experiments.s3_coherence import cut_windows
    grid = np.arange(24, dtype=float).reshape(4, 6)
    assert cut_windows(grid, np.array([[1, 2]]), 3, axis=1).tolist() == [[8.0, 9.0, 10.0]]
    assert cut_windows(grid, np.array([[2, 1]]), 3, axis=0).tolist() == [[8.0, 14.0, 20.0]]


def test_band_mean_skips_thin_bands_and_empty_bands():
    from experiments.s3_coherence import band_mean
    res = {"wavelength_km": np.array([10.0, 18.0, 25.0]), "coherence": np.array([0.1, 0.5, 0.9]), "n": 100}
    assert band_mean(res, 15, 20) == 0.5
    assert band_mean(res, 30, 40) is None                      # no wavelength in the band
    assert band_mean({**res, "n": 10}, 15, 20) is None         # fewer than 30 windows


# ----------------------------------------------------------------------------- S4
def test_gp_interpolates_noise_free_points():
    from experiments.s4_sparse_soundings import gp_correct
    rng = np.random.default_rng(0)
    xy = rng.uniform(0, 50, size=(30, 2))
    resid = np.sin(xy[:, 0] / 10) + 0.5 * np.cos(xy[:, 1] / 12)
    fit = gp_correct(xy, resid, xy, length_km=15.0, noise_ratio=1e-8)
    assert np.abs(fit - resid).max() < 0.02 * np.abs(resid).max()


def test_gp_with_no_revealed_points_returns_zeros():
    from experiments.s4_sparse_soundings import gp_correct
    out = gp_correct(np.empty((0, 2)), np.empty(0), np.array([[1.0, 2.0], [3.0, 4.0]]), 10.0, 0.1)
    assert out.tolist() == [0.0, 0.0]


def test_gp_survives_duplicate_points():
    from experiments.s4_sparse_soundings import gp_correct
    xy = np.array([[0.0, 0.0], [0.0, 0.0], [5.0, 5.0]])
    out = gp_correct(xy, np.array([1.0, 1.1, -2.0]), np.array([[1.0, 1.0], [20.0, 0.0]]), 10.0, 0.01)
    assert np.isfinite(out).all()


def test_gp_reverts_to_zero_far_from_the_soundings():
    from experiments.s4_sparse_soundings import gp_correct
    xy = np.random.default_rng(1).uniform(0, 20, size=(10, 2))
    out = gp_correct(xy, np.ones(10) * 3.0, np.array([[1000.0, 1000.0]]), 10.0, 0.1)
    assert abs(out[0]) < 1e-6


def test_reveal_scatter_caps_k_and_has_no_duplicates():
    from experiments.s4_sparse_soundings import reveal_scatter
    rng = np.random.default_rng(0)
    assert reveal_scatter(100, 1000, rng).size == 50
    idx = reveal_scatter(100, 10, rng)
    assert idx.size == 10 and np.unique(idx).size == 10 and idx.max() < 100
    assert reveal_scatter(100, 0, rng).size == 0


def test_reveal_track_is_one_contiguous_row():
    from experiments.s4_sparse_soundings import reveal_track
    rows = np.concatenate([np.zeros(50, int), np.ones(20, int)])
    cols = np.concatenate([np.arange(50), np.arange(20)])
    idx = reveal_track(rows, cols, 30, np.random.default_rng(0))
    assert idx.size == 30 and np.unique(rows[idx]).size == 1
    assert (np.diff(np.sort(cols[idx])) == 1).all()
    assert reveal_track(rows, cols, 0, np.random.default_rng(0)).size == 0
    assert reveal_track(rows, cols, 500, np.random.default_rng(0)).size == 50       # longest run when none is long enough


@needs_data
def test_evaluate_seed_k0_equals_base_and_scoring_excludes_revealed():
    from experiments.s4_sparse_soundings import evaluate_seed
    params = {("ridge", "scatter"): (20.0, 0.1)}
    res = evaluate_seed(0, (0, 30), ("scatter",), params, bases=("ridge",))
    r0, r30 = res[("ridge", "scatter", 0)], res[("ridge", "scatter", 30)]
    assert abs(r0["metrics"]["rmse"] - 342.1) < 0.05
    assert r30["n_revealed"] > 0
    assert r30["metrics"]["n"] + r30["n_revealed"] == r0["metrics"]["n"]


# ----------------------------------------------------------------------------- S7
def _noisy(sd, y, rng):
    return y + rng.normal(0, sd, y.size)


def test_fit_weights_prefers_the_better_member():
    from experiments.s7_ensemble import fit_weights
    rng = np.random.default_rng(0)
    y = rng.normal(-3000, 500, 20_000)
    w = fit_weights(np.column_stack([_noisy(10, y, rng), _noisy(200, y, rng)]), y)
    assert w.min() >= 0 and abs(w.sum() - 1) < 1e-6 and w[0] > 0.95


def test_fit_weights_averages_independent_equal_errors():
    from experiments.s7_ensemble import fit_weights
    rng = np.random.default_rng(0)
    y = rng.normal(-3000, 500, 50_000)
    w = fit_weights(np.column_stack([_noisy(100, y, rng), _noisy(100, y, rng)]), y)
    assert np.allclose(w, 0.5, atol=0.05)


def test_fit_weights_stays_non_negative_for_a_worse_copy():
    from experiments.s7_ensemble import fit_weights
    rng = np.random.default_rng(0)
    y = rng.normal(-3000, 500, 20_000)
    e = rng.normal(0, 100, y.size)
    w = fit_weights(np.column_stack([y + e, y + 2 * e]), y)
    assert w[0] > 0.999 and w[1] >= 0


def test_fit_weights_refuses_nan():
    from experiments.s7_ensemble import fit_weights
    with pytest.raises(ValueError):
        fit_weights(np.array([[np.nan, 1.0]]), np.array([1.0]))


def test_combine_makes_every_choice_on_validation():
    from experiments.s7_ensemble import MODELS, combine
    rng = np.random.default_rng(1)
    y = rng.normal(-3000, 500, 4000)
    p = {"va": np.arange(2000), "te": np.arange(2000, 4000)}
    for i, m in enumerate(MODELS):
        p[f"va_{m}"] = _noisy(50 + 40 * i, y[p["va"]], rng)   # ridge best on validation
        p[f"te_{m}"] = _noisy(250 - 40 * i, y[p["te"]], rng)  # ridge worst on test
    out = combine(p, y)
    assert out["best_single"] == "ridge" and out["runs"]["best_val_single"] == out["runs"]["ridge"]
    moved = {**p, **{f"te_{m}": p[f"te_{m}"] + 1000.0 for m in MODELS}}
    again = combine(moved, y)
    assert again["best_single"] == "ridge" and np.allclose(again["weights"], out["weights"])


# ----------------------------------------------------------------------------- S6
def test_transfer_half_response_at_160_km_and_damps_short_waves():
    from experiments.s6_sandwell import transfer
    assert abs(float(transfer(np.array(1 / 160), 0.0, 0.0)) - 0.5) < 1e-9
    assert float(transfer(np.array(0.0), 4.0, 9500.0)) == 0.0
    assert float(transfer(np.array(0.2), 4.0, 9500.0)) < 0.05


def _wave():
    x = np.arange(400) * 2.0                       # exactly 20 wavelengths: periodic, so no padding is needed
    return np.tile(np.cos(2 * np.pi * x / 40.0), (200, 1))


def test_continuation_amplifies_a_sinusoid_by_exp_2pi_k_d():
    from experiments.s6_sandwell import continue_downward
    g = _wave()
    out = continue_downward(g, np.full(g.shape, 4.0), 0.0, 2.0, 2.0, pad=0)
    assert abs(out.max() / np.exp(2 * np.pi * 4 / 40) - 1) < 1e-3


def test_continuation_interpolates_between_depth_levels():
    from experiments.s6_sandwell import continue_downward
    g = _wave()
    at = {d: continue_downward(g, np.full(g.shape, d), 9500.0, 2.0, 2.0, pad=0) for d in (4.0, 4.25, 4.5)}
    assert np.allclose(at[4.25], (at[4.0] + at[4.5]) / 2)


def test_huber_fit_ignores_outliers():
    from experiments.s6_sandwell import huber_fit
    rng = np.random.default_rng(0)
    x = rng.normal(0, 10, 5000)
    y = 1 + 2 * x + rng.normal(0, 1, 5000)
    y[:250] += 500
    a, b = huber_fit(x, y)
    assert abs(b - 2) < 0.05 and abs(a - 1) < 0.5


def test_local_slope_varies_clips_and_falls_back():
    from affine import Affine

    from experiments.s6_sandwell import local_slope
    t = Affine(0.0043, 0, -20.0, 0, -0.0043, 23.0)
    rng = np.random.default_rng(0)
    x = rng.normal(0, 10, (600, 1200))
    resid = x * np.where(np.arange(1200) < 600, 1.0, 3.0)
    everywhere = np.ones(x.shape, bool)
    s = local_slope(x, resid, everywhere, 80.0, t)
    assert np.isfinite(s).all()
    assert abs(np.median(s[:, :300]) - 1) < 0.1 and abs(np.median(s[:, 900:]) - 3) < 0.1
    assert np.all(local_slope(x, -2 * x, everywhere, 80.0, t) == 0)
    left = np.zeros(x.shape, bool)
    left[:, :300] = True                            # no training cells on the right: global slope (about 1)
    assert abs(np.median(local_slope(x, resid, left, 80.0, t)[:, 900:]) - 1) < 0.1


@needs_data
def test_s6_uses_train_depths_only(labels, roles0, perturbed_depth):
    import xarray as xr

    from experiments.s6_sandwell import full_prediction
    from src.split import DATA
    path = DATA / "raw" / "grav_crop.nc"
    if not path.exists():
        pytest.skip("gravity crop not available")
    with xr.open_dataset(path) as ds:
        crop = ds["z"].load()
    depth, _, t = labels
    a = full_prediction(depth, roles0, t, crop, 9500.0, 160.0)
    b = full_prediction(perturbed_depth, roles0, t, crop, 9500.0, 160.0)
    assert np.isfinite(a).all() and np.allclose(a, b)


# ----------------------------------------------------------------------------- S5
def _boxes(n=3):
    r, c = np.mgrid[0:21 * n, 0:21 * n]
    return r.ravel(), c.ravel()


def test_split_boxes_is_a_checkerboard():
    from experiments.s5_survey import split_boxes
    legs, scored = split_boxes(*_boxes())
    assert len(legs) == 5 and all(len(leg) == 441 for leg in legs) and len(scored) == 4 * 441
    assert not set(np.concatenate(legs)) & set(scored)


def test_split_boxes_drops_thin_candidates():
    from experiments.s5_survey import split_boxes
    r, c = _boxes()
    first = (r < 21) & (c < 21)
    keep = ~first | (r * 21 + c < 99)               # the first candidate box keeps 99 cells
    legs, scored = split_boxes(r[keep], c[keep])
    assert len(legs) == 4 and len(scored) == 4 * 441


def test_leg_points_thins_evenly():
    from experiments.s5_survey import leg_points
    p = leg_points(np.arange(441))
    assert len(set(p)) == 50 and p[0] == 0 and p[-1] == 440
    assert np.array_equal(leg_points(np.arange(7)), np.arange(7))


def test_greedy_order_spreads_out_and_follows_weights():
    from experiments.s5_survey import greedy_order
    xy = np.array([[0.0, 0], [1.0, 0], [100.0, 0], [0.5, 0], [99.5, 0]])
    legs = [np.array([0]), np.array([1]), np.array([2])]
    order = greedy_order(xy, np.ones(5), legs, 16, 10.0, 0.01)
    assert order[0] in (0, 1) and order[1] == 2 and sorted(order) == [0, 1, 2]
    assert greedy_order(xy, np.array([0.0, 0, 1, 0, 1]), legs, 1, 10.0, 0.01) == [2]
    assert greedy_order(xy, np.ones(5), [], 4, 10.0, 0.01) == []


def test_budget_zero_is_the_base_and_tiles_without_candidates_survive():
    from experiments.s5_survey import STRATEGIES, evaluate_tiles, split_boxes
    from src.evaluate import metrics
    rng = np.random.default_rng(0)
    tiles = []
    for i in range(2):
        r, c = _boxes()
        legs, scored = split_boxes(r, c)
        truth = rng.normal(-3000, 100, r.size)
        tiles.append({"id": i, "xy": np.column_stack([c, r]) * 0.48, "truth": truth,
                      "base": truth + rng.normal(50, 20, r.size), "legs": legs if i == 0 else [], "scored": scored,
                      "weights": {s: np.ones(r.size) for s in ("disagreement", "applicability")}})
    out = evaluate_tiles(tiles, (0, 4, 16), 20.0, 0.1)
    want = metrics(np.concatenate([t["truth"][t["scored"]] for t in tiles]),
                   np.concatenate([t["base"][t["scored"]] for t in tiles]))["rmse"]
    for s in STRATEGIES:
        assert abs(out[s][0]["rmse"] - want) < 1e-9 and out[s][0]["revealed"] == 0
        assert out[s][16]["rmse"] < want and out[s][16]["revealed"] <= 5 * 50
