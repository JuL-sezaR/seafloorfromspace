# Experiments S1–S4 (author: S)

Plans are written and committed **before** any of these experiments is run. Design and rationale:
`docs/superpowers/specs/2026-11-23-extra-experiments-design.md`; implementation plan:
`docs/superpowers/plans/2026-11-23-extra-experiments.md`. M's experiments are E1–E42 in `docs/experiment_log.md`.

**Conventions (same as M's).**
- Seeds 0–9 only (0–4 development, 5–9 confirmation). Seeds 10–14 (holdout) are never loaded.
- Paired per-seed comparison on test RMSE. Verdicts: **confirmed** = better in 10/10 seeds; **supported** = better in
  ≥ 8/10 and mean gain > standard deviation (ddof = 1) of the paired differences; **not confirmed** = anything else.
- Every choice (weight form, GP length scale) is made on validation tiles only.
- Every claim is reported, including failures. No reruns and no dropped seeds.
- `FEATURES` in `src/dataset.py`, the split files and all existing results are not changed.

---

## S1. Gravity-error-aware models

**Question.** The Sandwell & Smith gravity error grid is used only for error analysis (E16: ridge error rises from
311 m below 1 mGal to 483 m above 4 mGal). Does using it as an input or a sample weight help?

**Design.** Ridge and LightGBM exactly as in `src/tabular_models.py` (same 12 features, same samples).
- (a) **Input:** add `log(grav_err)` as a 13th column, built inside the script (`data/grav_error_480m.tif` at the
  labelled cells).
- (b) **Weight:** weight each training cell by `err^-p`, with p ∈ {1, 2} chosen on validation RMSE (separately for
  ridge and LightGBM), clipped to the 5th–95th percentile of the training weights and normalised to mean 1.
- The error grid has no NaN on labelled cells; median 0.69 mGal, 95th percentile 1.03, maximum 36.8 (checked 23 Nov).

**Claims.** G1 ridge + input < ridge. G2 LightGBM + input < LightGBM. G3 ridge weighted < ridge. G4 LightGBM
weighted < LightGBM. Descriptive: the RMSE gain by gravity-error bin (< 1, 1–2, 2–4, > 4 mGal; the upper bins are
thin) and LightGBM's gain share for `grav_err`.

**Expectation.** A gain of under 10 m at best, because high gravity error coincides with slopes and coasts that the
models already find hard. **Guard:** the grid could act as a location proxy, as crustal age does (E19); the plain
models are the control and the importance share is reported.

---

## S2. Label-efficiency curve

**Question.** How much ship coverage does each method need?

**Design.** For each seed, order the training tiles by a seeded permutation (`default_rng(10000 + seed)`) and keep
the first 10, 25, 50 and 100% (nested). Validation, test and the buffer are unchanged, so every fraction is scored on
the same test cells. Dropped training tiles are removed from training entirely, including from Baseline 1's sounding
trend (their cells get the buffer role). Models: Baseline 1, ridge, LightGBM, ridge + 1×1 MLP. Secondary: the
U-Net on seeds 0–4 at fractions 25% and 100% (GPU). With fewer tiles there are also fewer cells until the
600,000-cell sample cap binds (about 30% of the tiles); that is part of "less coverage".

**Claims.**
- **L1** ridge with 25% of the tiles < Baseline 1 with 100% of the tiles (project verdict rule).
- **L2** ridge with 50% of the tiles is within ±10 m of ridge with 100%. Verdict (decided here): confirmed if the
  absolute difference is under 10 m in 10/10 seeds, supported if in ≥ 8/10, otherwise not confirmed.

Descriptive: the slope of each curve.

**Expectation.** Baseline 1 improves steadily with coverage; ridge flattens early, because its inputs exist
everywhere.

---

## S3. Spectral coherence by wavelength

**Question.** At which wavelengths does each model agree with the truth? M's resolution floor (E17) averaged both
fields over blocks; coherence shows where machine learning adds skill beyond the classical 15–160 km band.

**Design.** Labels are sparse tracks, so the analysis is along-track. Cut non-overlapping windows from runs of
consecutive labelled **test** cells (finite prediction and truth), remove a linear trend, apply a Hann taper, and
compute the ensemble coherence `|ΣP·T*|² / (Σ|P|²·Σ|T|²)` and gain `|ΣP·T*| / Σ|T|²` per wavelength.
- 128-cell windows (≈ 61 km), east–west and north–south: bands 15–20, 20–30, 30–40, 40–60 km.
- 256-cell windows, east–west only: band 60–120 km.
- A band with fewer than 30 windows is not reported. Counts are reported for every band.
- Cell size: east–west `|transform.a| · 111.32 · cos(21.5°)` km, north–south `|transform.e| · 110.57` km
  (study-area mean latitude).
- Models: Baseline 1, ridge, LightGBM on seed 0 from `results/predictions_seed0_test.npz`; ridge and Baseline 1
  recomputed for seeds 1–9; the 1×1 MLP and U-Net only if M's prediction files are available.

**Limit, stated in advance.** The tracks cannot give wavelengths above about 120 km (about 60 km for north–south), so the
long wavelengths that dominate the classical method's trend are not visible.

**P1 (descriptive, not a verdict).** Ridge coherence exceeds the classical method's by more than 0.1 in the
40–60 km band, and the two are within 0.1 of each other in 15–30 km. Reported per seed.

---

## S4. Sparse-sounding hybrid

**Question.** Given a held-out tile, how many ship soundings inside it does it take to correct the gravity model, and
how does that compare with the classical method?

**Design.** Base models: ridge and Baseline 1. For each test tile reveal K labelled cells, K ∈ {0, 10, 30, 100, 300,
1000} (capped at half of the tile's labelled cells), in two patterns: **scatter** (random cells; an optimistic bound)
and **track** (K consecutive labelled cells along one east–west row; the realistic case). Fit a zero-mean RBF
Gaussian process to the residuals `y − base` at the revealed cells and predict `base + residual` for the other cells.
Length scale ∈ {5, 10, 20, 40, 80} km and noise ratio ∈ {0.01, 0.1, 1} are chosen on **validation tiles** at K = 100,
one choice per pattern, applied to all K. Revealed cells are excluded from scoring. Also report RMSE by distance
to the nearest revealed cell (< 2, 2–5, 5–10, 10–25, > 25 km), because neighbouring cells are nearly identical.

**Claims.** **K1** ridge + GP at K = 100 scatter < ridge (project verdict rule). **K2** (descriptive) RMSE falls
monotonically with K. Descriptive headline: the smallest K at which Baseline 1 + GP reaches ridge's K = 0 RMSE, or
"not within 1000".

**Caveat, stated in advance.** The revealed soundings come from test tiles. This is a different task (sparse in-tile
data); it is never used to choose or tune a model for the main comparison.

---

# Results

## S1 results (`results/s1_gravity_error.json`, `results/s1_control.json`; run 23 Nov, seeds 0–9)

Test RMSE in metres over the 4.47 M test cells of the ten assignments, mean ± std over seeds. The plain models
reproduce M's seed-0 numbers exactly (ridge 342.1, LightGBM 364.8).

| model | RMSE (m) |
|---|---|
| Ridge | 328.0 ± 63.4 |
| Ridge + `log(grav_err)` input | 324.5 ± 61.0 |
| Ridge, weighted (p chosen on validation) | 330.1 ± 62.6 |
| LightGBM | 369.8 ± 40.5 |
| LightGBM + input | 361.7 ± 45.0 |
| LightGBM, weighted | 374.5 ± 37.0 |

| claim | mean gain (m) | seeds better | verdict |
|---|---|---|---|
| G1 ridge + input < ridge | +3.5 | 7/10 | **not confirmed** |
| G2 LightGBM + input < LightGBM | +8.1 | 9/10 | **supported** (but see the control) |
| G3 ridge weighted < ridge | −2.1 | 3/10 | **not confirmed** |
| G4 LightGBM weighted < LightGBM | −4.7 | 4/10 | **not confirmed** |

**Control (added after seeing G2; post-hoc and exploratory, not a pre-registered claim).** LightGBM with a
**shuffled** copy of `log(grav_err)` as the 13th column, which carries no information, improves on plain LightGBM
by **+9.7 m** (std 8.5 m; better in 8/10 seeds), as much as the real input (+8.1 m). So G2's gain is **not
evidence that the gravity error is informative**. A likely cause is that an extra column changes LightGBM's column
subsampling (`colsample_bytree` 0.8); this was not tested. The real input also has a LightGBM gain share of only
0.1%.

**By gravity-error bin** (pooled test RMSE, m; n = 3,933,369 / 433,658 / 47,595 / 59,313 cells):

| bin (mGal) | Ridge | Ridge + input | LightGBM | LightGBM + input |
|---|---|---|---|---|
| < 1 | 315 | 315 | 362 | 356 |
| 1–2 | 436 | 430 | 420 | 398 |
| 2–4 | 460 | 392 | 496 | 498 |
| > 4 | 508 | 388 | 522 | 541 |

The input lowers ridge's error by about 70–120 m in the two highest bins, which hold 2.4% of the test cells, and
changes nothing in the largest bin. This could be genuine information about unreliable gravity, or the grid acting
as a coastal location proxy (the guard in the plan); the experiment cannot tell which.

**Expectation check.** The expectation of a gain under 10 m held for every pooled number. Using the gravity error as
a sample weight does not help (it hurts in most seeds).

**Reading.** Gravity error is not a useful extra input or weight for these models. The useful by-product is a
warning about the baseline: adding any extra column moved LightGBM by about 10 m, so differences of that size
between LightGBM variants should not be over-read.
