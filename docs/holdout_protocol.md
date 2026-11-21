# Holdout protocol (seeds 10–14)

**Status: DRAFT, 22 Nov 2026.** This file becomes binding when both M and S agree and a commit changes the
status line to "FROZEN" with the date. Nothing is run on seeds 10–14 before that commit. After it, the
protocol is not edited; any deviation is reported as a deviation.

## What the holdout measures
- Seeds 10–14 (`splits/tiles_holdout.csv`, built at `da372c4`, never looked at) are new assignments of the
  same 70 labelled 2° tiles, with the same split rules as seeds 0–9.
- They measure whether the main comparisons **replicate on new block assignments**. They do not measure
  transfer to another region (that is the Aegean test, E20) or extrapolation to a missing band (E18).
- They are used **once**. No model, feature, hyperparameter or metric is changed after seeing them.

## Models (exactly as in the code at the freeze commit)
Primary:
1. **Classical linear method** (Baseline 1): sounding trend (σ 30 km) + a + k · g_bp (`src/linear_baseline.py`).
2. **Ridge, all 12 features**, alpha 0.01, median imputation + missing flag (`src/tabular_models.py`).
3. **LightGBM, all 12 features**, `LGB_PARAMS`, early stopping (100) on validation cells.
4. **Residual U-Net with geology channels** on top of ridge, 64 × 64 patches (`src/cnn.py --geology`).

Secondary (reported, not used for the primary verdicts):
5. Baseline 1 with a spline gravity–depth relation (E24).
6. Ridge and LightGBM on geology only (E21).
7. Ridge + pointwise (1×1) MLP correction (E25), same training as the U-Net.

Train/validation sampling, seeds, epochs and early stopping as in the scripts above. No retuning.

## Metrics
- Primary: RMSE on test cells.
- Also reported for every model and seed: MAE, bias (prediction − truth), share within ±100 m, n cells.

## Claims (paired per seed, RMSE)
Sign convention: for "A < B", d = RMSE(A) − RMSE(B) per seed; negative d means A is better.

**Open decision for M and S before freezing:** which claims are primary. This draft uses P1–P4. A
review suggested instead: ridge–classical (P1), all inputs–geology only (P6), spline–linear (P5) and
U-Net–ridge (P2), with the LightGBM comparisons (P3, P4) secondary.

| # | claim | status before the holdout |
|---|---|---|
| P1 | ridge < classical linear method | confirmed on 5–9 |
| P2 | U-Net < ridge | not confirmed on 5–9 |
| P3 | U-Net < LightGBM | supported on 5–9 |
| P4 | ridge < LightGBM | not confirmed on 5–9 |
| P5 (secondary) | spline Baseline 1 < linear Baseline 1 | confirmed on 0–9 (follow-up) |
| P6 (secondary) | ridge, all features < ridge, geology only | confirmed on 0–9 (follow-up) |
| P7 (secondary) | U-Net < ridge + pointwise MLP (spatial context) | E25, seeds 0–9 (follow-up) |

## Decision rules (the project's own rules, not statistical tests)
- **confirmed:** better in 5/5 seeds;
- **supported:** better in 4/5 AND mean paired gain > standard deviation of the paired differences;
- **not confirmed:** anything else.
- Every claim is reported, including failures. No reruns, no dropped seeds.

## Reporting
- Holdout results appear as their own column next to seeds 0–4 (development) and 5–9 (confirmation).
- Means pooled over seeds are descriptive only; verdicts use the holdout seeds alone.
- Descriptive output (added 22 Nov, before freezing; no effect on the claims): the tile-level comparison of
  ridge, ridge + 1×1 MLP and ridge + U-Net as in `experiments/tile_level.py` (tiles won, median per-tile
  difference, cell-weighted difference) on the holdout test tiles.
- A single script (to be written and reviewed before the freeze) runs all models on seeds 10–14 and writes
  `results/holdout.json`. It prints nothing about seeds 10–14 before the freeze commit exists.
