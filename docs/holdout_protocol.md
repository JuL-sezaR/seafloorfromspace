# Holdout protocol (seeds 10–14)

**Status: FROZEN, 23 Nov 2026.** Agreed by M and S; the amendments marked [S 23 Nov] and [M 23 Nov] are part of the frozen protocol. This file becomes binding when both M and S agree and a commit changes the
status line to "FROZEN" with the date. Nothing is run on seeds 10–14 before that commit. After it, the
protocol is not edited; any deviation is reported as a deviation.

## What the holdout measures
- Seeds 10–14 (`splits/tiles_holdout.csv`, built at `141894e`, never looked at) are new assignments of the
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
7. Ridge + pointwise (1×1) MLP correction (E25), same training as the U-Net (also used for P8).

Train/validation sampling, seeds, epochs and early stopping as in the scripts above. No retuning.

## Metrics
- Primary: RMSE on test cells.
- Also reported for every model and seed: MAE, bias (prediction − truth), share within ±100 m, n cells.

## Claims (paired per seed, RMSE)
Sign convention: for "A < B", d = RMSE(A) − RMSE(B) per seed; negative d means A is better.

**Proposed final set (22 Nov, after the eighth review; binding only once M and S freeze it):**

| # | claim | role | status before the holdout |
|---|---|---|---|
| P1 | ridge < classical linear method | **primary** | confirmed on 5–9; tile bootstrap −352 m [−436, −274] |
| P8 | ridge + 1×1 MLP < ridge | **secondary** | 7/10 on 0–9 (follow-up); bootstrap −42 m [−80, −9] |
| P7 | U-Net vs ridge + 1×1 MLP | **always reported, either direction** | E25/E30: 1×1 lower on average; bootstrap includes 0 |
| P5 | spline Baseline 1 < linear Baseline 1 | additional | confirmed on 0–9 (follow-up) |
| P6 | ridge, all features < ridge, geology only | additional | confirmed on 0–9 (follow-up) |
| P2 | U-Net < ridge | additional | not confirmed on 5–9 |
| P3 | U-Net < LightGBM | additional | supported on 5–9 |
| P4 | ridge < LightGBM | additional | not confirmed on 5–9 |

**How the primary RMSE is combined:**
- per seed: RMSE over all test cells of that seed, every cell weighted equally (as in every result so far);
- verdicts: the 5 paired per-seed differences (decision rules below);
- reported next to it: the mean of the 5 per-seed RMSEs ± std, the per-seed values, the tile-equal summary
  (`experiments/tile_level.py`: tiles won, median per-tile difference) and the tile-cluster bootstrap interval
  (`experiments/bootstrap_tiles.py`, repeats of a tile over seeds kept together).

**Overlap with earlier tests (counted from the tile assignment only; no label or result of seeds 10–14 was
read):** 45 distinct test tiles in seeds 10–14, of which 37 were test tiles in seeds 0–9 and 8 were not.
This stage is therefore called **validation on pre-assigned splits**, not a new geographic holdout.

**Settings:** the defaults (E33 selected the default settings of both networks on validation data).

## Decision rules (the project's own rules, not statistical tests)
- **confirmed:** better in 5/5 seeds;
- **supported:** better in 4/5 AND mean paired gain > standard deviation of the paired differences;
- **not confirmed:** anything else.
- Every claim is reported, including failures. No reruns, no dropped seeds.
- [S 23 Nov] **One exception:** if the run crashes before `results/holdout.json` is written, it may be started again,
  unchanged, and the crash and the restart are logged in the report. Once `results/holdout.json` exists, nothing is rerun.
- [S 23 Nov] **P7 is reported in both directions** (U-Net < MLP and MLP < U-Net), each with the rule above. At most one
  can hold; neither is an expected outcome.
- [S 23 Nov] **P1 is expected to hold** (ridge beat the classical method in 10/10 development seeds and the tile
  bootstrap excludes 0), so it is primary because it is the main published claim, not because it is uncertain. The
  open questions are P7 and P8.

## Reporting
- Holdout results appear as their own column next to seeds 0–4 (development) and 5–9 (confirmation).
- Means pooled over seeds are descriptive only; verdicts use the holdout seeds alone.
- Descriptive output (added 22 Nov, before freezing; no effect on the claims): the tile-level comparison of
  ridge, ridge + 1×1 MLP and ridge + U-Net as in `experiments/tile_level.py` (tiles won, median per-tile
  difference, cell-weighted difference) on the holdout test tiles.
- A single script (to be written and reviewed before the freeze) runs all models on seeds 10–14 and writes
  `results/holdout.json`. It prints nothing about seeds 10–14 before the freeze commit exists.

## Execution [S 23 Nov, proposed]
- The only way to produce holdout numbers is `experiments/holdout.py`. It refuses to run on seeds 10–14 unless
  (a) the status line of this file starts with `**Status: FROZEN`, (b) tracked files have no uncommitted changes, and
  (c) `results/holdout.json` does not exist.
- It is run **at the freeze commit**. The result file records the commit hash, the SHA-256 of this file, the Python,
  PyTorch, LightGBM and scikit-learn versions, the GPU, and the time. Training seeds are the split seeds
  (`train_seed` default in `src/cnn.py`), as in every earlier run.
- `python -m experiments.holdout --dev` runs the same code on development seeds 0–4, writes nothing, and compares
  every model's per-seed RMSE with the saved results of the earlier scripts. The six CPU models must agree to
  0.05 m before the freeze (dry run of 23 Nov on S's machine: all six within 0.002 m). The two networks are not
  bit-reproducible across machines: on S's RTX 5080 the 1×1 MLP differed from the saved results by −3.1 to +3.0 m
  (mean −0.5) and the U-Net by −22.8 to +40.3 m (mean +7.8) on seeds 0–4, in line with the 5–20 m training-seed spread
  of E30. The holdout is therefore **run on one machine, stated in the result file**, and the network verdicts (P2,
  P3, P7, P8) are read with that run-to-run spread in mind. Nothing prints about seeds 10–14 before the freeze
  commit exists.
- Output reported: per-seed metrics for all seven models, the verdicts for P1–P8, the tile-level comparison
  (tiles won, median per-tile difference, cell-weighted difference), the tile-cluster bootstrap for every claim pair,
  and a descriptive result on the 8 holdout test tiles that were never a test tile in seeds 0–9 (small n; not used
  for any verdict).

## Freeze checklist [S 23 Nov, proposed]
- [x] M and S have read this file and agree (23 Nov).
- [x] `experiments/holdout.py` is reviewed (M, 23 Nov) and its `--dev` check agrees with the saved development
  results: on M's machine (RTX 3060) all eight models, the two networks included, match to 0.000 m on seeds 0–4.
- [x] [M 23 Nov] The holdout is run on M's machine, where all saved results were produced and the networks
  are bit-reproducible.
- [x] Commit hash `141894e` confirmed with M (23 Nov).
- [x] One commit changes the status line to `**Status: FROZEN, <date>.**` (this commit); the holdout is then run once.
