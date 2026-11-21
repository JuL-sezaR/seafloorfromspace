"""The split must follow its rules, be reproducible, and never be overwritten."""
import filecmp

import numpy as np
import pytest

from src import split as S
from tests.conftest import needs_data

ALL_SEEDS = list(S.SEEDS) + list(S.CONFIRM_SEEDS)


@needs_data
def test_frozen_tables_are_reproducible(tmp_path):
    """Rebuilding with the same rules gives byte-identical tables (frozen and confirmation seeds)."""
    S.build_tiles(S.SEEDS, tmp_path / "tiles.csv")
    S.build_tiles(S.CONFIRM_SEEDS, tmp_path / "tiles_confirm.csv")
    assert filecmp.cmp(tmp_path / "tiles.csv", S.TILES_CSV, shallow=False)
    assert filecmp.cmp(tmp_path / "tiles_confirm.csv", S.TILES_CONFIRM_CSV, shallow=False)


def test_build_refuses_to_overwrite(tmp_path):
    p = tmp_path / "tiles.csv"
    p.write_text("frozen")
    with pytest.raises(FileExistsError):
        S.build_tiles(S.SEEDS, p)
    assert p.read_text() == "frozen"


@needs_data
def test_tile_table_has_all_seeds_and_valid_roles():
    tiles = S.read_tiles()
    assert len(tiles) == 70
    for t in tiles:
        for s in ALL_SEEDS:
            assert t[f"seed{s}"] in ("train", "val", "test")


@needs_data
@pytest.mark.parametrize("seed", ALL_SEEDS)
def test_split_rules(seed, labels):
    depth, labelled, transform = labels
    role = S.load_roles(seed)
    n = labelled.sum()

    # every labelled cell has a role, unlabelled cells have none
    assert np.array_equal(role >= 0, labelled)

    # 70/15/15 of labelled cells (buffer cells count as train, they were train before the buffer)
    train_like = (role == S.ROLE_TRAIN) | (role == S.ROLE_BUFFER)
    for mask, target in [(train_like, 0.70), (role == S.ROLE_VAL, 0.15), (role == S.ROLE_TEST, 0.15)]:
        assert abs(mask.sum() / n - target) <= S.FRAC_TOL + 1e-9

    # validation and test resemble train in depth
    d_tr = depth[train_like]
    for r in (S.ROLE_VAL, S.ROLE_TEST):
        d = depth[role == r]
        assert abs(d.mean() - d_tr.mean()) <= S.DEPTH_TOL_M
        assert abs(np.mean(d > S.SHALLOW_M) - np.mean(d_tr > S.SHALLOW_M)) <= S.SHALLOW_TOL

    # buffer: no remaining train cell within BUFFER_KM of a validation or test tile
    lon, lat = S.cell_lonlat(transform, depth.shape)
    tr = role == S.ROLE_TRAIN
    lo, la = lon[tr], lat[tr]
    held = [(int(t["lon_min"]), int(t["lat_min"])) for t in S.read_tiles() if t[f"seed{seed}"] != "train"]
    dmin = np.min([S._km_to_tile(lo, la, a, b).min() for a, b in held])
    assert dmin >= S.BUFFER_KM


@needs_data
def test_roles_follow_tiles(labels):
    """All labelled cells of one tile share its role (no cell-level mixing), seed 0."""
    depth, labelled, transform = labels
    role = S.load_roles(0)
    lon, lat = S.cell_lonlat(transform, depth.shape)
    lo0, la0 = S.tile_corner(lon, lat)
    for t in S.read_tiles():
        sel = labelled & (lo0 == int(t["lon_min"])) & (la0 == int(t["lat_min"]))
        r = set(np.unique(role[sel]).tolist())
        want = S.ROLE_OF[t["seed0"]]
        assert r <= ({want, S.ROLE_BUFFER} if want == S.ROLE_TRAIN else {want})


@needs_data
def test_random_roles(labels):
    _, labelled, _ = labels
    a, b = S.random_roles(0), S.random_roles(0)
    assert np.array_equal(a, b)  # reproducible
    n = labelled.sum()
    for r, target in [(S.ROLE_TRAIN, 0.70), (S.ROLE_VAL, 0.15), (S.ROLE_TEST, 0.15)]:
        assert abs((a == r).sum() / n - target) < 0.005
    assert np.array_equal(a >= 0, labelled)


@needs_data
def test_cells_table_matches_grids(labels):
    """The per-cell table (src.dataset) holds the same depths as the label grid."""
    from src.dataset import FEATURES, load_cells
    depth, labelled, _ = labels
    c = load_cells()
    assert c["row"].size == labelled.sum()
    assert labelled[c["row"], c["col"]].all()
    assert np.array_equal(c["depth"], depth[c["row"], c["col"]].astype("float32"))
    assert set(FEATURES) <= set(c)
    for f in FEATURES:
        assert c[f].size == c["row"].size
