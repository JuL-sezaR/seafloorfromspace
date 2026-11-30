"""
Shared helpers for the S1-S4 experiments (docs/experiments_s.md). They reproduce the sampling and the fits of
src/tabular_models.py exactly, so a run that uses all the data gives M's numbers (seed 0: ridge 342.1 m).
Only seeds 0-9 exist here: the holdout seeds 10-14 are never loaded.
"""
import lightgbm as lgb
import numpy as np
from sklearn.pipeline import Pipeline

from src.dataset import FEATURES, load_cells
from src.split import CONFIRM_SEEDS, ROLE_TEST, ROLE_TRAIN, ROLE_VAL, SEEDS
from src.tabular_models import LGB_PARAMS, TRAIN_SAMPLE, VAL_SAMPLE, make_ridge, sample

ALL_SEEDS: list[int] = list(SEEDS) + list(CONFIRM_SEEDS)
RIDGE_ALPHA = 0.01  # chosen on validation by src.tabular_models


def verdict(d: np.ndarray) -> str:
    """Project rule for paired per-seed differences; d > 0 means the claim holds in that seed."""
    wins = int((d > 0).sum())
    if wins == d.size:
        return "confirmed"
    if wins >= d.size - (2 if d.size >= 10 else 1) and d.mean() > d.std(ddof=1):
        return "supported"
    return "not confirmed"


def load_table() -> tuple[np.ndarray, np.ndarray, dict]:
    """(X float32 of FEATURES, y float64 depth, cells dict) for the labelled cells."""
    cells = load_cells()
    X = np.column_stack([cells[f] for f in FEATURES]).astype("float32")
    return X, cells["depth"].astype("float64"), cells


def draw_samples(role_cells: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(train sample, validation sample, all test cells) as indices into the cell table."""
    rng = np.random.default_rng(seed)
    tr = sample(np.flatnonzero(role_cells == ROLE_TRAIN), TRAIN_SAMPLE, rng)
    va = sample(np.flatnonzero(role_cells == ROLE_VAL), VAL_SAMPLE, rng)
    return tr, va, np.flatnonzero(role_cells == ROLE_TEST)


def fit_ridge(X: np.ndarray, y: np.ndarray, tr: np.ndarray, weights: np.ndarray | None = None) -> Pipeline:
    model = make_ridge(RIDGE_ALPHA)
    if weights is None:
        return model.fit(X[tr], y[tr])
    return model.fit(X[tr], y[tr], ridge__sample_weight=weights[tr])


def fit_lgbm(X: np.ndarray, y: np.ndarray, tr: np.ndarray, va: np.ndarray, seed: int,
             weights: np.ndarray | None = None) -> lgb.LGBMRegressor:
    gbm = lgb.LGBMRegressor(random_state=seed, **LGB_PARAMS)
    gbm.fit(X[tr], y[tr], sample_weight=None if weights is None else weights[tr],
            eval_set=[(X[va], y[va])], callbacks=[lgb.early_stopping(100, verbose=False)])
    return gbm
