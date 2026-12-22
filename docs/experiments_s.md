# Experiments S1–S7 (author: S)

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

## S5. Survey planning inside a held-out tile

Sections S5–S7 were written on 30 Nov, before any S5–S7 run. Design:
`docs/superpowers/specs/2026-11-29-s5-s7-design.md`; implementation plan:
`docs/superpowers/plans/2026-11-29-s5-s7.md`. All three use seeds 0–9, which have been examined before, so they are
**follow-ups, not confirmation**. Numbering follows `docs/TODO.md`; **run order: S7, S6, S5** (S5 reads S7's predictions).

**Question.** Given a budget of ship legs inside an unseen tile, does choosing them cleverly beat choosing them at
random?

**Design.** Each test tile is cut into 10 km boxes: box = (row // 21, col // 21) of the 480 m grid, and the labelled
cells of one box are one **leg**. Boxes with even box_row + box_col and at least 100 labelled cells are **candidate**
legs; all labelled cells of the odd boxes are **scored** and never revealed. Base model: ridge, corrected by S4's
Gaussian process on the residuals at the revealed legs (at most 50 evenly spaced cells per leg). Length scale
∈ {5, 10, 20, 40, 80, 160} km and noise ratio ∈ {0.01, 0.1, 1} are chosen per seed on validation tiles with random
legs at 4 legs. Budgets 0, 1, 2, 4, 8, 16 legs per tile (a tile with fewer candidates takes all); **primary: 4**.
Score: RMSE over all scored cells of a seed's test tiles; revealed cell counts are reported next to it.

**Strategies** (greedy, one leg at a time, no depth from the tile):
- **random:** the mean RMSE over 20 draws, nested across budgets;
- **spread:** the leg that most lowers the Gaussian process variance (unit signal variance) summed over the tile's
  labelled-cell positions, so the planner knows where the map is scored but not the depth there;
- **disagreement:** the same, each cell weighted by |1×1 MLP − ridge| (S7's first MLP);
- **applicability** (secondary): weighted by E40's dissimilarity index, reference = 60,000 of the seed's training cells.

Planning approximation: at most 2,000 evenly spaced target cells per tile and 10 points per leg. Scoring is not
approximated.

**Claims** (at 4 legs). **T1** spread < random. **T2** disagreement < spread.

**Expectation.** T1 likely; T2 uncertain, since disagreement is only a rough sign of where ridge is wrong.

**Caveats, stated in advance.** The checkerboard puts a candidate box next to every scored box, so gains are optimistic
compared with a sparse real survey; ship time between legs is ignored; a box is not a ship's full line. The revealed
soundings come from test tiles, so nothing here is used to choose a model for the main comparison.

---

## S6. A closer Smith & Sandwell baseline

**Question.** Does machine learning still win against a closer version of the Smith & Sandwell method than Baseline 1?

**Design.** Regional depth: Baseline 1's sounding trend, unchanged. Gravity: Gaussian high-pass (half response at
160 km), then in the wavenumber domain `exp(2πkd) / (1 + A·k⁴·exp(4πkd))` with k in cycles/km and d the depth in km.
Prediction: `trend + a + S(x)·g`, S fitted on training cells only. This is **our** version: we could not check the filter
form or its constant against the 1994 paper, and the final "polishing" through measured soundings is not reproduced.

**Fixed settings.**
- FFT on the 1 arc-min gravity crop with constant spacing (north–south from the grid, east–west at 21.5°N; true
  east–west distances are about 6% longer than assumed at 9°N and 11% shorter at 34°N), reflect padding 100 cells.
- Filtered at depth levels 0–6 km every 0.5 km and blended linearly by each pixel's depth, taken as −trend.
- S: Huber regression (k = 1.345, scale = MAD / 0.6745, 20 reweighting steps) in square windows stepped by half a side.
  A window needs at least 500 training cells and uses at most 5,000; otherwise it takes the global slope, fitted on at
  most 200,000 cells. Sampling seed 0. S is set to 0 where the slope is negative (physically wrong sign), and is
  bilinear between window centres. The intercept `a` is the median training residual after `S·g`.
- A ∈ {2000, 6233, 9500, 20000, 50000} km⁴ and window side ∈ {80, 160, 320} km are chosen for the full method on
  **seed 0 validation** only.

**Variants.** (1) global least-squares slope on band-pass gravity (this is Baseline 1); (2) global least-squares slope on
continued gravity; (3) local Huber slope on band-pass gravity; (4) local Huber slope on continued gravity (**full**).

**Claims** (same test cells as the saved seeds 0–9 results). **F1** full < Baseline 1. **F2** ridge (all features) <
full. Also reported: full against the spline baseline (E24) and all variants.

**Expectation.** A modest gain at most, because Baseline 1's error is mostly regional-trend error (E2, E17); F2 holds.

---

## S7. Ensemble across model families

**Question.** Do the four model families make different enough errors that combining them helps?

**Design.** Members: ridge, LightGBM (12 features, `experiments.s_common`), ridge + 1×1 MLP and ridge + U-Net
(`src.cnn.train_one`, residual, geology channels). Networks are trained once per seed on the local GPU, so they will
not match M's saved numbers exactly (E30: training-seed standard deviation 5–20 m). One set of weights per seed,
non-negative and summing to 1, minimising the mean squared error on **all validation cells** (SLSQP). Control: a second
1×1 MLP per seed (training seed = seed + 100), averaged with the first.

**Claims.** **N1** weighted ensemble < the member with the lowest validation RMSE in that seed. **N2** weighted ensemble
< the two-MLP average. Also reported: equal weights, the weights, and the test-error correlation between members.

**Expectation.** A small gain (5–20 m); N2 may well fail.

**Caveat, stated in advance.** Validation tiles were already used for early stopping, so the networks and LightGBM look
a little better there than they are, which can tilt the weights towards them.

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

## S2 results (`results/s2_label_efficiency.json`, `figures/s2_label_efficiency.png`; run 23 Nov, seeds 0–9)

Test RMSE (m), mean ± std over the 10 seeds, on the same 4.47 M test cells at every fraction. At 100% the rows
reproduce M's numbers (Baseline 1 674.2, ridge 328.0, LightGBM 369.8, ridge + 1×1 MLP 285.7).

| share of training tiles | Baseline 1 | Ridge | LightGBM | Ridge + 1×1 MLP |
|---|---|---|---|---|
| 10% | 1239 ± 229 | 708 ± 342 | 658 ± 106 | 688 ± 349 |
| 25% | 1064 ± 137 | 401 ± 51 | 563 ± 119 | 393 ± 38 |
| 50% | 945 ± 204 | 360 ± 52 | 453 ± 53 | 328 ± 35 |
| 100% | 674 ± 140 | 328 ± 63 | 370 ± 41 | 286 ± 51 |

Secondary, **seeds 0–4 only** (not comparable with the table above, which uses 10 seeds): ridge + U-Net 382 m at 25%
and 293 m at 100%, against ridge + 1×1 MLP 393 and 266 m on the same seeds. The U-Net is better than the MLP in
4/5 seeds at 25% and in 0/5 at 100%.

| claim | result | verdict |
|---|---|---|
| L1 ridge with 25% of the tiles < Baseline 1 with 100% | 401 vs 674 m; ridge better in 10/10 seeds, mean gain 273 m | **confirmed** |
| L2 ridge at 50% within ±10 m of ridge at 100% | 360 vs 328 m; the gap is under 10 m in only 3/10 seeds | **not confirmed** |

**Descriptive slopes** (mean RMSE change between steps, m): Baseline 1 −174, −120, −271 (10→25→50→100%); ridge −307,
−41, −32; LightGBM −95, −110, −83; ridge + 1×1 MLP −295, −65, −42.

**Expectation check.** The expectation that Baseline 1 improves steadily held. That ridge flattens early held only
in part: ridge gets most of its gain by 25% of the tiles but is still improving at 50%, so L2 failed.

**Reading.**
- A ridge model with a quarter of the training tiles beats the classical method with all of them, in every seed.
  The classical method needs coverage; the gravity-plus-geology models need much less.
- With only 10% of the tiles (about 5) everything is unstable: ridge's spread over seeds is ±342 m, and LightGBM
  is the best of the four there while being the worst at 25%, so which tiles are kept dominates.
- The 1×1 MLP's advantage over ridge grows with more data (ridge minus MLP: +20, +8, +33, +42 m at 10, 25, 50, 100%;
  the MLP is better in 6, 6, 7 and 8 of 10 seeds). This is descriptive, not a pre-registered claim.
- With less coverage there are also fewer training cells until the 600,000-cell sample cap binds (at about 30% of
  the tiles), so "less coverage" here includes "fewer cells". In the figure the U-Net points are seeds 0–4 only.

## S3 results (`results/s3_coherence.json`, `figures/s3_coherence.png`; run 23 Nov)

Windows per seed: east–west 128 cells 494–899, north–south 128 cells 381–1166, east–west 256 cells 73–194 (seed 0:
499, 517 and 79). The longest wavelengths the windows can see are 57 km (EW128), 61 km (NS128) and 115 km (EW256);
**wavelengths above about 120 km, which dominate the classical method's trend, are not observable here.** Because a
window has only a few Fourier bins, the plan's bands are sparse: the 30–40 km and 60–120 km bands are empty for
EW128, and the 40–60 km band is empty for NS128 (its longest wavelength is 61.3 km).

**Mean coherence over seeds 0–9 (Baseline 1 / Ridge; mean ± std over seeds):**

| band (km) | EW128 | NS128 | EW256 |
|---|---|---|---|
| 15–20 | 0.22±0.16 / 0.26±0.12 | 0.03±0.03 / 0.02±0.03 | 0.16±0.14 / 0.11±0.09 |
| 20–30 | 0.31±0.23 / 0.49±0.23 | 0.16±0.15 / 0.26±0.14 | 0.27±0.22 / 0.37±0.31 |
| 30–40 | empty | 0.43±0.19 / 0.48±0.13 | 0.26±0.21 / 0.35±0.24 |
| 40–60 | 0.34±0.30 / 0.49±0.29 | empty | 0.37±0.31 / 0.44±0.28 |
| 60–120 | empty | 0.57±0.22 / 0.65±0.13 | 0.27±0.31 / 0.55±0.20 |

**Seed 0, all five models** (coherence at the four longest wavelengths of each orientation):

| model | EW128: 57, 29, 19, 14 km | NS128: 61, 31, 20, 15 km |
|---|---|---|
| Baseline 1 | 0.20, 0.26, 0.16, 0.04 | 0.08, 0.10, 0.05, 0.01 |
| Ridge | 0.51, 0.45, 0.29, 0.06 | 0.66, 0.56, 0.34, 0.09 |
| LightGBM | 0.46, 0.40, 0.23, 0.10 | 0.49, 0.40, 0.24, 0.09 |
| Ridge + 1×1 MLP | 0.64, 0.56, 0.37, 0.19 | 0.62, 0.49, 0.27, 0.20 |
| Ridge + U-Net | 0.67, 0.66, 0.58, 0.37 | 0.55, 0.42, 0.21, 0.08 |

**P1 (descriptive): not met.** On EW128 the ridge advantage over Baseline 1 in the 40–60 km band exceeds 0.1 in 6/10
seeds, but ridge also exceeds the classical method by more than 0.1 at 15–30 km in 6/10 seeds, so the pre-registered
pattern ("high gap at long wavelengths, converging at short ones") holds in 0/10 seeds: where ridge is better it is
better at all the wavelengths seen. NS128 cannot test P1 (its 40–60 km band is empty).

**Reading.**
- Every model's coherence rises with wavelength and is close to zero below about 12 km, which agrees with M's finding
  that the error is mostly large-scale (E17).
- Over the ten seeds ridge has higher mean coherence than Baseline 1 at 20–60 km (+0.05 to +0.18). These
  differences are smaller than each model's own seed-to-seed spread, but compared seed by seed ridge is higher in
  10/10 seeds in both EW128 bands and in 5 to 8 of 10 in the other five. This was looked at after the results and is
  not a pre-registered claim.
- Single-seed pictures mislead: Baseline 1's NS coherence at 61 km is 0.08 on seed 0 and 0.57 ± 0.22 over the seeds.
  The seed-0 table is shown because it is the only seed with all five models.
- East–west coherence at 15–20 km (0.2–0.3) is much higher than north–south (about 0.02). Not investigated.
- On seed 0 the networks look better than ridge at 14–29 km in the east–west direction (U-Net 0.58 against 0.29 at
  19 km) but not in the north–south direction, so this is not a finding.
- The 256-cell analysis has only 73–194 windows and its curves are noisy (non-monotonic on seed 0); treat it as
  indicative.

## S4 results (`results/s4_sparse_soundings.json`, `figures/s4_sparse_soundings.png`; run 23 Nov, seeds 0–9)

Test RMSE (m) on the **unrevealed** test cells, mean ± std over seeds. K = 0 reproduces M's numbers (ridge 328.0,
Baseline 1 674.2). Revealed cells are never scored. The GP settings were chosen per seed on that seed's validation
tiles at K = 100 (see the notes below).

| K per test tile | Ridge + GP, scatter | Ridge + GP, track | Baseline 1 + GP, scatter | Baseline 1 + GP, track |
|---|---|---|---|---|
| 0 | 328.0 ± 63.4 | same | 674.2 ± 140.3 | same |
| 10 | 207.8 ± 26.8 | 292.0 ± 40.8 | 299.5 ± 44.4 | 515.2 ± 67.3 |
| 30 | 167.2 ± 16.4 | 298.4 ± 70.5 | 208.8 ± 29.6 | 546.0 ± 87.4 |
| 100 | 122.9 ± 14.9 | 285.7 ± 40.9 | 144.8 ± 24.7 | 487.3 ± 72.9 |
| 300 | 103.8 ± 14.9 | 275.8 ± 40.4 | 117.6 ± 16.0 | 472.4 ± 87.1 |
| 1000 | 94.8 ± 16.4 | 264.1 ± 29.2 | 107.4 ± 15.4 | 456.3 ± 84.2 |

| claim | result | verdict |
|---|---|---|
| K1 ridge + GP < ridge at K = 100, scatter (same cells) | 327.8 → 122.9 m, gain 204.9 m, better in 10/10 seeds | **confirmed** |
| K2 RMSE falls monotonically with K (descriptive) | scatter: yes for both bases; track: no (ridge 292 → 298 m from K = 10 to 30; Baseline 1 515 → 546 m) | partly |

**Headline.** With soundings scattered over the tile, Baseline 1 + GP matches ridge's K = 0 error (328 m) at K = 10
(300 m). With a single straight track it does not within 1000 cells (456 m).

**By distance to the nearest revealed cell** (pooled RMSE, m; bins < 2, 2–5, 5–10, 10–25, > 25 km):
ridge + GP scatter K = 100: 93, 105, 120, 154, 260. Ridge + GP track K = 100: 92, 108, 146, 191, 309, where 82% of
the scored cells are more than 25 km from the track. So the benefit stays close to the revealed cells.

**Reading.**
- Soundings spread across a tile are very valuable: 100 per tile cut ridge's error by 63% and made even the classical
  method competitive (145 m).
- Scatter is an optimistic bound, not how ships survey. With one straight track the gain is small (ridge 328 → 286 m
  at K = 100, 264 m at K = 1000), because most cells are far from the track. Where the revealed cells lie matters
  more than how many there are.
- With sparse, clustered soundings the gravity-based prior matters: ridge + track (286 m) is about 200 m better than
  Baseline 1 + track (487 m); with scattered soundings at K ≥ 100 the two come within 20 to 25 m.
- Notes: (i) the track pattern always chose the largest length scale in the grid (80 km) on validation, so the grid
  may be too narrow for tracks; (ii) track runs are often shorter than K, so K = 100 revealed about 1,000 cells per
  seed in total and K = 1000 about 2,700 (scatter: 1,100 and 11,200); (iii) only one east–west track per tile was
  tested; (iv) the revealed soundings come from test tiles, so this is a different task from the main comparison
  and is never used to choose a model for it.

---

## S5 results (`results/s5_survey.json`, `figures/s5_survey.png`; run 30 Nov, seeds 0–9)

Test RMSE (m) on the scored cells, mean ± std over seeds. Every strategy fits the same number of soundings at each
budget (each leg gives 50): about 570, 1120, 2220, 4350 and 8190 per seed at 1, 2, 4, 8 and 16 legs.

| legs per tile | random (20 draws) | spread | disagreement | applicability |
|---|---|---|---|---|
| 0 (ridge alone) | 327.0 ± 63.5 | 327.0 ± 63.5 | 327.0 ± 63.5 | 327.0 ± 63.5 |
| 1 | 283.7 ± 44.3 | 275.6 ± 47.0 | 268.4 ± 25.5 | 287.8 ± 39.9 |
| 2 | 259.9 ± 31.7 | 254.2 ± 51.1 | 241.9 ± 24.0 | 258.0 ± 33.9 |
| **4 (primary)** | 232.9 ± 28.0 | 204.8 ± 25.8 | 217.4 ± 30.8 | 217.9 ± 33.9 |
| 8 | 199.6 ± 24.7 | 169.6 ± 16.8 | 180.5 ± 19.4 | 181.6 ± 24.6 |
| 16 | 171.5 ± 22.1 | 145.8 ± 14.5 | 157.3 ± 21.6 | 150.6 ± 15.5 |

| claim (4 legs) | result | verdict |
|---|---|---|
| T1 spread < random | spread is 28.1 m better on average (std 20.4), 10/10 seeds | **confirmed** |
| T2 disagreement < spread | disagreement is 12.5 m **worse** on average, better in 1/10 seeds | **not confirmed** |

**Reading.** Choosing legs to cover the tile beats choosing them at random: 4 spread legs (204.8 m) come close to
8 random ones (199.6 m), and 8 spread legs (169.6 m) match 16 random ones (171.5 m) with about half the soundings.
Weighting the choice by the disagreement between the MLP and ridge did not improve on plain coverage at the primary
budget. The comparisons across budgets here are descriptive, not claims.

Not claimed in advance: disagreement is ahead of spread on average at 1 and 2 legs (by 7 and 12 m), but only in 5 of
10 seeds, and behind it from 4 legs on. We did not check why. The applicability weighting (secondary) is also behind
spread at 4 legs, and close to random at 1 and 2.

**Notes.** (i) The noise ratio chosen on validation was the **largest in its grid (1) in all ten seeds**, and the
length scale was the largest (160 km) in three; wider grids were not tried. (ii) Of 115 tile evaluations, 5 had fewer
than 4 candidate legs, 23 fewer than 16 and 1 had none, so the larger budgets are not fully used everywhere. (iii) The
0-leg value is ridge on the scored cells only, so it differs slightly from ridge on all test cells (328.0 m). (iv) The
checkerboard caveat above applies: these gains are optimistic compared with a real survey, and ship time is ignored.

---

## S6 results (`results/s6_sandwell.json`, `figures/s6_sandwell.png`; run 30 Nov, seeds 0–9)

Chosen on seed 0 validation: A = 2000 km⁴, window 80 km (full method 665.9 m). Both are the **smallest values in their
grids**. A hardly matters (all five within 1.6 m at any window); the window does (about 666, 672 and 705 m at 80, 160
and 320 km), and windows below 80 km were not tried. The global-slope band-pass variant reproduced the saved Baseline 1
numbers in all ten seeds.

| variant | test RMSE (m), mean ± std | gain over Baseline 1 (m) | seeds better |
|---|---|---|---|
| global slope, band-pass (= Baseline 1) | 674.2 ± 140.3 | – | – |
| global slope, continued gravity | 684.8 ± 140.1 | −10.6 | 1/10 |
| local slope, band-pass | 676.5 ± 134.8 | −2.3 | 5/10 |
| local slope, continued (**full**) | 684.5 ± 135.4 | −10.3 | 3/10 |
| spline baseline (E24) | 639.6 ± 139.5 | +34.5 | 10/10 |
| ridge (all features) | 328.0 ± 63.4 | | |

| claim | result | verdict |
|---|---|---|
| F1 full < Baseline 1 | the full method is 10.3 m **worse** on average, better in 3/10 seeds | **not confirmed** |
| F2 ridge < full | ridge is 356.4 m better, 10/10 seeds | **confirmed** |

Full against the spline baseline: 44.8 m worse, better in 0/10.

**Reading.** Neither ingredient helped here: downward continuation costs about 10 m, and the local slope changes
little. The local slope is also fitted robustly (Huber) while Baseline 1's global slope is least squares, so that
comparison changes two things at once and does not isolate regional variation. The expected modest gain did not appear.
The spline remains the strongest classical variant, and ML's margin over the classical method does not come from
leaving these two steps, in our form, out of Baseline 1.

Added after seeing the results (a diagnostic, training cells of seed 0 only): the continued gravity behaves as expected
physically, with larger amplitude and a slope of 8.9 m/mGal (band-pass: 12.8; an infinite slab with a density contrast
of 1700 kg/m³ gives about 14), but its linear correlation with the depth residual is slightly lower (0.63 against 0.65).

**Notes.** (i) This is our version of the method: the filter form and A were not checked against the 1994 paper, and
there is no polishing step. It is not a test of the published global grid. (ii) The local-slope variants take the
intercept as a median residual and end up about 30 m biased (Baseline 1: +8 m); how much comes from the median and how
much from the robust slopes was not separated. (iii) East–west spacing in the FFT is
approximate (see the plan).

---

## S7 results (`results/s7_ensemble.json`; run 30 Nov, seeds 0–9)

Ridge reproduced the saved results in all ten seeds (within 0.05 m). The retrained 1×1 MLP is within 3.1 m of the saved
run in every seed; the U-Net differs by up to 40 m in single seeds (mean difference +0.9 m), more than the 5–20 m
training-seed spread of E30.

| model or combination | test RMSE (m), mean ± std |
|---|---|
| ridge | 328.0 ± 63.4 |
| LightGBM | 369.8 ± 40.5 |
| ridge + 1×1 MLP | 285.7 ± 50.5 |
| ridge + U-Net | 298.7 ± 40.9 |
| second 1×1 MLP (control) | 289.1 ± 36.4 |
| best single member chosen on validation | 315.7 ± 73.6 |
| two-MLP average | 282.4 ± 44.2 |
| ensemble, weights fitted on validation | 283.6 ± 49.9 |
| ensemble, equal weights | 277.2 ± 47.4 |

| claim | result | verdict |
|---|---|---|
| N1 weighted < best single (chosen on validation) | 32.1 m better, 8/10 seeds, but the standard deviation of the paired gain (41.4 m) exceeds its mean | **not confirmed** |
| N2 weighted < two-MLP average | 1.2 m **worse**, better in 5/10 seeds | **not confirmed** |

**Weights** (mean over seeds; range 0 to the value shown): ridge 0.22 (0.49), LightGBM 0.23 (0.49), 1×1 MLP 0.36
(0.89), U-Net 0.19 (0.46). **Test-error correlation** (mean over seeds): MLP and U-Net 0.90; ridge with MLP 0.75, with
U-Net 0.72; LightGBM with the others 0.57–0.60.

**Reading.** Mixing families did not beat plain averaging of two MLPs. The validation tiles picked the member that
was also best on test (the 1×1 MLP) in 6 of 10 seeds. Most of the gain under N1 comes from their failures: they picked
LightGBM in seeds 5 and 9 and ridge in seed 3, each last of the four on test and 86–97 m behind the fitted weights
(272 of the 321 m summed gain). In seed 8 they picked ridge, which came second. So validation tiles are an unreliable,
not a useless, guide to which model will do best on other tiles.

Comparisons made after seeing the results (no claims): equal weights (277.2 m) were better on average than fitted
weights (283.6 m), though fitted weights still won 4/10 seeds; against always using the 1×1 MLP, the model that
happened to do best on test, the fitted ensemble gains 2.1 m (6/10) and equal weights 8.5 m (6/10).

**Notes.** (i) Validation cells were also used for early stopping, as stated in advance. (ii) Seed 3 is the largest
loss for the fitted weights against the two-MLP average (−48.6 m): ridge had the lowest validation error (293 m), got
weight 0.49 and scored 459 m on test.

---

# Summary for the report

All seven experiments use seeds 0–9 and the project's verdict rule; the plans were committed before running.
S5–S7 are follow-ups on seeds already examined, not confirmation on fresh data.

- **S1, gravity error as input or weight: no useful gain.** Ridge + input improves by 3.5 m (not confirmed, 7/10).
  LightGBM + input improves by 8.1 m (supported, 9/10), but a shuffled, information-free column improves it by 9.7 m,
  so that gain is not evidence about gravity error. As a sample weight it hurts. Side finding: adding any extra
  column moves LightGBM by about 10 m, so differences of that size between LightGBM variants should not be over-read.
- **S2, label efficiency: the classical method needs coverage, ridge needs little.** Ridge with 25% of the training
  tiles (401 m) beats Baseline 1 with all of them (674 m) in 10/10 seeds (L1 confirmed). Ridge is still improving
  between 50% and 100% of the tiles (360 → 328 m), so L2 (flat by 50%) is not confirmed.
- **S3, coherence: skill is at long wavelengths and is not specific to the classical band.** Coherence rises with
  wavelength and is near zero below about 12 km for every model. Ridge is 0.05–0.18 more coherent than Baseline 1
  at 20–60 km (in every seed in the two EW128 bands, in 5 to 8 of 10 elsewhere; not a pre-registered claim). The
  expected "converges at short wavelengths" pattern (P1) held in
  0/10 seeds. The tracks cannot see wavelengths above about 120 km.
- **S4, sparse soundings: where the soundings lie matters more than how many.** 100 soundings scattered over a test tile
  cut ridge's RMSE from 328 to 123 m (K1 confirmed, 10/10) and let even the classical method reach 145 m. A single
  straight track of up to 100 cells only gets ridge to 286 m, because 82% of the cells are more than 25 km away. With
  sparse, clustered soundings the gravity-based prior is worth about 200 m over the classical method.
- **S5, survey planning: choosing ship legs to cover a tile beats choosing them at random.** With 4 legs of about
  10 km per test tile, the coverage-based choice gives 205 m against 233 m for random legs (T1 confirmed, 10/10).
  Weighting the choice by the MLP–ridge disagreement is worse than plain coverage (217 m; T2 not confirmed).
- **S6, a closer Smith & Sandwell baseline: no gain.** Downward continuation plus a local, robustly fitted slope gives
  684 m against 674 m for Baseline 1 (F1 not confirmed); ridge stays 356 m ahead (F2 confirmed, 10/10).
- **S7, ensemble: mixing model families does not beat plain averaging.** Weights fitted on validation give 284 m
  against 316 m for the single member chosen on validation (8/10, but too variable: N1 not confirmed) and 282 m for the
  average of two MLP runs (N2 not confirmed). Equal weights give 277 m, which was not a claim.

**Limits to state in the report.** S3 covers only 15–120 km (the longest wavelength per window is 57–115 km). S4 is a
different task from the main comparison (sparse in-tile data), uses scatter as an optimistic bound and tests one
east–west track per tile. S1's control and S3's per-seed breakdown were added or reported after seeing results and
are labelled as such. S5 is optimistic (a candidate leg lies next to every scored box, ship time is ignored) and its
validation-chosen noise ratio is at the edge of its grid in all seeds. S6 is our version of the method, not checked
against the 1994 paper, with both chosen settings at the smallest grid value. In S7 the validation tiles had already
been used for early stopping, and the retrained networks differ from the saved ones (U-Net by up to 40 m). All
results come from seeds 0–9, which M's other experiments have also used; none of these experiments touched seeds
10–14.
