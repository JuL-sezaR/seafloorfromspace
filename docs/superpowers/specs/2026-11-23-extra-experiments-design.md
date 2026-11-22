# Four extra experiments (S1–S4): design

**Status: DRAFT for approval, 23 Nov 2026.** Author: S (with Claude). Nothing here has been run.

## Intent and why

M has built the pipeline, the baselines, the U-Net variants and about 40 experiments (E1–E42,
`docs/experiment_log.md`). S wants to add work of their own that is **new, not a rerun**, and that answers
questions the project has not asked yet. A search of the log and notes found nothing on ensembles, wavelength-
dependent skill, label efficiency, test-time soundings or the gravity error grid as an input.

The four experiments share one question from two sides: *where does gravity-based prediction help, and how much
ship data does it save?*

## The four experiments

All use **seeds 0–9 only** (development 0–4, confirmation 5–9). Seeds 10–14 are reserved for the holdout
(`docs/holdout_protocol.md`, still a draft) and must not be touched. Verdicts follow the project's own rule,
paired per seed on test RMSE: **confirmed** = better in 10/10; **supported** = better in ≥ 8/10 and mean gain >
std of the paired differences; **not confirmed** = anything else.

### S1. Gravity-error-aware models (cheapest, do first)

*Question.* The Sandwell & Smith gravity error grid is used only for error analysis (E16: ridge error rises from
311 m below 1 mGal to 483 m above 4 mGal). Does using it **as an input or as a sample weight** help?

*Facts checked.* `data/grav_error_480m.tif` has no NaN on labelled cells. Median 0.69 mGal, 95th percentile
1.03, maximum 36.8: heavy-tailed, so use `log(error)` as the input and clip any weight.

*Design.* Models: ridge and LightGBM, exactly as in `src/tabular_models.py`, same 12 features and samples.
Variants: (a) + `log(grav_err)` as a 13th input; (b) weight each training cell by an inverse-error weight
(form chosen on validation among `1/err` and `1/err²`, clipped to the 5th–95th percentile of the weights).
The script builds the extra column itself; **`FEATURES` in `src/dataset.py` is not changed**, so no existing
result moves.

*Claims.* G1 ridge + input < ridge. G2 LightGBM + input < LightGBM. G3 ridge weighted < ridge. G4 LightGBM
weighted < LightGBM. *Descriptive:* where the gain falls by gravity-error bin (95% of cells are below 1 mGal,
so the top bins are thin).

*Expectation, written before running.* Small gain (under 10 m) at best, because high gravity error coincides
with slopes and coasts the models already struggle on. *Guard:* the error grid could act as a location proxy
the way crustal age does (E19). Report feature importance, and the result without the input.

### S2. Label-efficiency curve

*Question.* How much ship coverage does each method need? M's E4 and E34 show the classical method depends on
nearby soundings; this measures it directly as a learning curve.

*Design.* For each seed, order the training tiles with a seeded permutation and keep the first 10, 25, 50 and
100% (seed 0 has 49 train tiles, so about 5, 12, 24, 49). Subsets are nested. Validation, test and the buffer
are **unchanged**, so every fraction is scored on the same test cells. Dropped training tiles are removed from
training entirely, including from Baseline 1's sounding trend. Models: Baseline 1, ridge, LightGBM, ridge + 1×1
MLP. The U-Net is secondary (seeds 0–4, fractions 25% and 100%, GPU). Fewer tiles also means fewer cells until
the 600,000-cell sample cap binds (about 30% of tiles); that is part of "less coverage", and is stated.

*Claims.* L1 ridge with 25% of the tiles < Baseline 1 with 100%. L2 ridge at 50% is within 10 m of ridge at 100%
(the same ±10 m practical-equivalence margin as E39). *Descriptive:* the slope of each curve.

*Expectation.* Baseline 1 improves steadily; ridge flattens early, because its inputs exist everywhere.

### S3. Spectral coherence by wavelength

*Question.* At which wavelengths does each model agree with the truth? M's resolution floor (E17) averaged both
fields over blocks; coherence is the standard geophysical answer and shows where ML adds skill beyond the
classical 15–160 km band.

*Facts checked.* Labels are sparse tracks, so 2D spectra are out. Along-track runs of consecutive labelled test
cells on seed 0: east–west runs ≥ 128 cells (61 km): 377, ≥ 256 cells (123 km): 79; north–south ≥ 128: 514, ≥ 256:
only 3. **So the analysis reaches wavelengths of about 15 to 60 km (and to about 120 km on the east–west runs
only). It cannot see the wavelengths above 160 km that dominate the classical method's trend.** That limit goes in
the report.

*Design.* Cut non-overlapping 128-cell windows from runs, remove a linear trend, apply a Hann taper, and compute
ensemble magnitude-squared coherence and transfer gain between prediction and truth per wavelength. Models:
Baseline 1, ridge, LightGBM from the saved seed-0 predictions (`results/predictions_seed0_test.npz`, present in
the repo). The 1×1 MLP and U-Net need M's prediction files or a rerun (see "Dependencies"). Then repeat over seeds
0–9 for ridge and Baseline 1.

*Expectation (descriptive, not a verdict).* Ridge coherence exceeds the classical method's at wavelengths of 40 km
and above by more than 0.1, and the two converge below 30 km, because M found the gravity term gains only about 40 m
and most of the difference is the long-wavelength trend.

### S4. Sparse-sounding hybrid (largest, do last)

*Question.* Given a held-out tile, how many ship soundings inside it does it take to correct the gravity model,
and how does that compare with the classical method? This is the Smith & Sandwell workflow (sparse soundings
calibrate a gravity-based map) and the practical question behind the whole project.

*Design.* Base model: ridge (and Baseline 1 for comparison). For each test tile reveal K labelled cells, with
K in {0, 10, 30, 100, 300, 1000}. Fit a Gaussian-process (or kriging) model to the residuals `y − base` at the
revealed cells and predict `base + residual` for the other cells. Two reveal patterns: **random scatter** (an
optimistic upper bound) and a **straight east–west track** (the realistic case; K is then the track length in
cells). The kernel length scale and noise are chosen on **validation tiles only**, using the same reveal
protocol. Revealed cells are excluded from scoring. Report RMSE overall and by distance to the nearest revealed
cell (under 2, 2–5, 5–10, 10–25, over 25 km), because neighbouring cells are nearly identical.

*Claims.* K1 ridge + residual GP at K = 100 scatter < ridge (paired, 10 seeds). K2 (descriptive) RMSE falls
monotonically with K. *Descriptive headline:* the K at which Baseline 1 + soundings reaches ridge's K = 0 error,
or "never within 1000".

*Guard.* Revealed soundings come from test tiles. This is a **different task** (sparse in-tile data), never used
to choose or tune a model for the main comparison, and the text must say so.

## Goals, non-goals, anti-goals

- **Goals.** Four self-contained experiments with pre-written plans, results in the project's usual files, and
  each reportable in the progress or final report. Enough rigour that they sit comfortably next to M's.
- **Non-goals.** New datasets (SWOT gravity, other gravity versions), retraining the U-Net across many settings,
  changing any of M's models or results.
- **Anti-goals.** Tuning on test cells. Touching seeds 10–14. Presenting an examined result as confirmatory.
  Editing frozen files (`splits/*.csv`, `src/split.py`, `FEATURES`). Committing `.tif` or `.npz` files.

## Constraints

- Seeds 0–9; paired per-seed comparisons; plans committed **before** the run, as M does.
- Choices (weight form, kernel, thresholds) on validation tiles only.
- Python env is `.venv` (PyTorch 2.11 + CUDA, RTX 5080 16 GB). The rebuilt data are in `data/` and verified
  against M's seed-0 numbers (Baseline 1 912.7 m, ridge 342.1 m, LightGBM 364.8 m, exact match).
- 15 days to the 8 Dec progress report; the final report is 31 Dec.

## Approaches considered for how to organise the work

1. **Put plans and results into M's `docs/experiment_log.md` and `docs/report_notes.md`.** Consistent, but M is
   editing both files heavily; concurrent edits would conflict.
2. **A separate file, `docs/experiments_s.md`, plus one script per experiment (`experiments/s1_…py`, …) and
   `results/s*.json`.** Same conventions, no merge conflicts, clear authorship. *Chosen (Claude's proposal; S has
   not been asked to pick separately).* One line is added to `TODO.md` and the experiment log linking to it.
3. **A feature branch.** Safest for conflicts, but adds a merge step near the deadline for little gain.

## Order and effort

| order | experiment | effort | needs GPU | ready to start |
|---|---|---|---|---|
| 1 | S1 gravity error | low | no | yes |
| 2 | S2 label efficiency | low–medium | optional (U-Net) | yes |
| 3 | S3 coherence | medium | no | seed 0 yes; more needs M's predictions |
| 4 | S4 sparse soundings | medium–high | no | yes |

Aim to finish S1–S3 before 8 Dec and S4 by 18 Dec.

## Dependencies

- M's saved predictions (`results/main_preds.npz`, `results/context_vs_pointwise_preds.npz`) are gitignored. Only
  seed 0 for three models is in the repo. S3 for the MLP and U-Net, and any seed-by-seed S3 beyond ridge and
  Baseline 1, needs those two files from M, or a rerun of his scripts.
- Tell M what S is taking, so the two do not overlap.

## Left to the builder

The exact weight form in S1 (within the stated candidates), the Gaussian-process implementation and kernel in S4,
the window length in S3 if the run counts allow longer windows, and how Baseline 1's sounding trend is rebuilt
for a tile subset in S2. Each needs a small synthetic self-check (coherence of a signal with itself is 1; a GP
passes through noise-free revealed points; a 100% subset reproduces the existing result).

## Calls made without asking S (please check)

1. S1 first, S4 last (cheapest first; S4 is the most interesting but the most work).
2. Separate docs file instead of editing M's logs.
3. Random scatter **and** track reveal in S4, with the track as the headline.
4. U-Net only as a secondary model in S2.
5. S3 limited to 15–60 km (and 120 km on one orientation) because of the track geometry.
6. New experiments named S1–S4 to avoid clashing with M's E-numbers.
