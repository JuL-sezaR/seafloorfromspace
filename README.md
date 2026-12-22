# Seeing the Seafloor from Space

AID202 (Fall 2026) course project, Project 09 · Sezer Aptourachman · Yusuf Mert Yıldız

We predict **seafloor depth from satellite gravity** off Northwest Africa (9–34°N, 30–9°W) and evaluate it
**on regions that no ship has surveyed in the training data**. Labels are ship multibeam depths (480 m
cells). Inputs are satellite gravity (anomaly + vertical gravity gradient) plus geological covariates.
Global bathymetry products such as GEBCO probably include our surveys, so GEBCO depths are used as a reference
only, never as an input (only GEBCO's land mask is used, for distance to coast).

- Proposal: [`docs/proposal.md`](docs/proposal.md)
- Results so far, ordered by report section: [`docs/report_notes.md`](docs/report_notes.md)
- Task list and decisions: [`TODO.md`](TODO.md)
- Progress report section drafts (due 8 Dec): [`docs/progress_report/`](docs/progress_report/)

## Main results so far
Test RMSE (m) on held-out 2°×2° tiles, mean ± std over tile assignments (details: `docs/report_notes.md`). Seeds
10–14 were run once under a frozen protocol (§7.33):

| model | seeds 0–9 | holdout, seeds 10–14 |
|---|---|---|
| classical linear method (sounding trend + k · band-pass gravity) | 674 ± 140 | 748 ± 46 |
| LightGBM, all features | 370 ± 41 | 390 ± 133 |
| ridge, all features | 328 ± 63 | 380 ± 21 |
| ridge + residual U-Net with geology channels | 298 ± 30 | 352 ± 49 |
| ridge + residual 1×1 MLP | 286 | 333 ± 52 |

On the holdout, ridge beats the classical method in 5/5 assignments; neither network's gain over ridge is confirmed.

With a random cell split, LightGBM scores 56 m; with the geographic split, 363 m (6.5×). The model ranking
flips.

## Setup
Requires [uv](https://docs.astral.sh/uv/) and Python ≥ 3.14 (uv can install it).

```
uv sync            # creates .venv from uv.lock (PyTorch with CUDA 12.8 on Windows/Linux)
uv run pytest      # 116 tests; data-dependent tests are skipped until the data below exist
```

## Data
Only four grids are in git (`data/depth_480m.tif`, `data/validfrac_480m.tif`, `data/grav_480m.tif`,
`data/vgg_480m.tif`). They come with `git clone`; a zip of the working folder may not contain them. Everything
else is built once:

1. **Labels and gravity/VGG grids** (`data/depth_480m.tif`, `data/validfrac_480m.tif`, `data/grav_480m.tif`,
   `data/vgg_480m.tif`): **already in git**. They were made by `prepare_grids.py` from the PANGAEA
   multibeam compilation (doi:10.1594/PANGAEA.994084) and Sandwell & Smith V34. To rebuild them:
   ```
   uv run python prepare_grids.py --multibeam <multibeam .tif> --grav <grav_*.nc> --vgg <curv_*.nc>
   ```
   It writes the four files into `data/`, where every other script reads them.
2. **GEBCO_2026 + TID subset** (manual, the GEBCO bulk server may be unreachable):
   - go to <https://download.gebco.net>;
   - enter North 36, South 7, West −32, East −7;
   - choose the layers *Bathymetry* + *Type identifier grid (TID)*, format *GeoTIFF*;
   - submit the basket and unzip the two `.tif` files into `data/raw/gebco/`.
3. **Everything else**, downloaded into `data/raw/`, cropped and put on the 480 m grid of `data/depth_480m.tif`
   (~1.7 GB download, about 30 min; `--regrid` skips the download if `data/raw/` is already filled):
   ```
   uv run python download_external.py   # gravity error, crustal age, GlobSed, GEBCO, land mask,
                                        # TID share, distance to coast -> data/*_480m.tif
   uv run python -m src.features        # band-pass gravity  -> data/grav_bp_480m.tif
   uv run python -m src.dataset         # per-cell feature table -> data/cells_480m.npz
   uv run python -m src.terrain         # terrain classes (H3 analyses only) -> data/terrain_480m.npz
   ```

**Quick check after the data steps** (seed 0 only, a few minutes, writes nothing):
```
uv run python -m src.tabular_models --seed0
```
It prints the seed-0 test RMSE of the classical method, ridge and LightGBM and compares each with
`results/tabular_models.json` (expected: 913, 342 and 365 m, all "MATCH").

## Data contract
`uv run python -m src.dataset` writes `data/cells_480m.npz` (about 0.3 GB, not committed): one row per
labelled cell, about 2.98 million cells. Every array has the same length. Read it with
`src.dataset.load_cells()`.

| array | meaning | model input? |
|---|---|---|
| `depth` | target, mean multibeam depth (m, negative) | no, the target |
| `validfrac` | share of the cell covered by multibeam pixels (≥ 0.5 by construction) | no |
| `row`, `col` | position on the 4851 × 5775 grid of 480 m cells | no |
| `lon`, `lat` | cell centre, for maps and the split only | **never** |
| `tid_measured` | share of the cell GEBCO marks as directly measured | **never** (analysis only) |
| `grav`, `grav_bp`, `grav_s5`, `grav_s20`, `grav_s50` | gravity anomaly: raw, band-passed 15–160 km, smoothed σ 5/20/50 km | yes |
| `grav_dx`, `grav_dy` | east-west and north-south gravity gradient (mGal/km) | yes |
| `vgg`, `vgg_s20` | vertical gravity gradient (Eötvös), raw and smoothed σ 20 km | yes |
| `sed` | sediment thickness, GlobSed (m) | yes (see the GlobSed caveat in `docs/report_notes.md`) |
| `age` | crustal age (Ma); NaN on the continental margin (5.4% of cells) | yes |
| `dist_coast` | distance to coast (km) | yes |

- Missing values: `age` is NaN on 5.4% of cells and `sed` on 0.2%. The ridge model imputes the median and
  adds a missing flag; LightGBM handles NaN natively.
- Train, validation and test roles are not stored in this file. Use `src.split.load_roles(seed)`, an `int8`
  grid on the same 4851 × 5775 layout (`-1` unlabelled, `0` train, `1` validation, `2` test, `3` train cell
  dropped by the buffer), and index it with `row`, `col`.
- The feature list with units is `FEATURES` / `FEATURE_INFO` in `src/dataset.py`. The label grids
  (`data/depth_480m.tif`, `data/validfrac_480m.tif`) are made by `prepare_grids.py`.

## The split (frozen)
- `splits/tiles.csv` holds the train/validation/test assignment of the 70 labelled 2° tiles for seeds 0–4.
  It was frozen at commit `2617c05`. `splits/tiles_confirm.csv` holds the confirmation seeds 5–9.
- `src/split.py` turns the tables into per-cell roles, including a 16 km buffer around validation and test
  tiles.
- **Never rewrite these files after seeing results** (`build_tiles` refuses to overwrite them).

## Reproduce the results
Every script prints its tables and writes `results/<name>.json`. `docs/experiment_log.md` (E1–E42, the holdout,
S1–S7) says which experiment each one is; `docs/report_notes.md` has the full tables.

**Main results** (run in this order):

| command | produces | log |
|---|---|---|
| `uv run python -m src.evaluate` | GEBCO vs our labels, by TID (`gebco_reference.json`) | E1 |
| `uv run python -m src.linear_baseline` | classical method, sounding vs physical trend (`linear_baseline.json`) | E2–E3 |
| `uv run python -m src.tabular_models` | classical vs ridge vs LightGBM, seeds 0–4 (`tabular_models.json`) | E5 |
| `uv run python -m src.ablation` | input ablation (`ablation.json`) | E6 |
| `uv run python -m src.split_comparison` | random vs block split (`split_comparison.json`) | E7 |
| `uv run python -m src.cnn` | U-Net direct + residual (`cnn.json`; GPU) | E9 |
| `uv run python -m src.cnn --geology` | residual U-Net + geology channels (`cnn_geology.json`) | E10 |
| `uv run python -m src.cnn --geology --no-sediment` | same without sediment (`cnn_geology_nosed.json`) | E12 |
| `uv run python -m src.confirm` | all main models on seeds 5–9 (`confirm.json`) | E13 |
| `uv run python -m src.h3` | VGG gain by terrain class (`h3.json`; needs `src.terrain`) | E14 |
| `uv run python -m src.cnn --geology --patch 128` | patch 128 vs 64 (`cnn_geology_patch128.json`) | E15 |
| `uv run python -m src.error_analysis` | error by depth, sediment, gravity error (`error_analysis.json`) | E16 |
| `uv run python -m src.resolution` | resolution floor (`resolution.json`) | E17 |

**Follow-up experiments** (`experiments/`):

| command | produces | log |
|---|---|---|
| `uv run python -m experiments.baseline_diagnostics` | classical method: error vs distance, oracle trend (`baseline_diagnostics.json`) | E2 |
| `uv run python -m experiments.tile_size` | tile-size sensitivity (`tile_size.json`) | E4 |
| `uv run python -m experiments.leave_region_out` | leave a latitude band out (`leave_region_out.json`) | E18 |
| `uv run python -m experiments.location_features` | location features (`location_features.json`) | E19 |
| `uv run python -m experiments.aegean_prepare` then `experiments.aegean_transfer` | Aegean transfer (`aegean_transfer.json`; needs EMODnet + GEBCO subsets, see the script) | E20 |
| `uv run python -m experiments.geology_only` | geology only vs all inputs (`geology_only.json`) | E21 |
| `uv run python -m experiments.buffer_sensitivity` | 16 vs 32 km buffer (`buffer_sensitivity.json`) | E22 |
| `uv run python -m experiments.vgg_relief` | VGG and seamount relief (`vgg_relief.json`) | E23 |
| `uv run python -m experiments.spline_baseline` | spline vs linear classical method (`spline_baseline.json`) | E24 |
| `uv run python -m experiments.context_vs_pointwise` | ridge + 1×1 MLP vs ridge + U-Net (`context_vs_pointwise.json`; GPU) | E25 |
| `uv run python -m experiments.aegean_age` | Aegean: age information (`aegean_age.json`) | E26 |
| `uv run python -m experiments.feature_census` | seamount shape census (`feature_census.json`) | E27 |
| `uv run python -m experiments.seed8_vgg` | seed-8 VGG inspection (`seed8_vgg.json`) | E28 |
| `uv run python -m experiments.tile_level` | tile-level comparison (`tile_level.json`; after E25) | E29 |
| `uv run python -m experiments.init_seeds` | training-seed noise (`init_seeds.json`; GPU) | E30 |
| `uv run python -m experiments.main_preds` | saves test predictions (`main_preds.npz`, not committed) | E31 |
| `uv run python -m experiments.bootstrap_tiles` | tile bootstrap (`bootstrap_tiles.json`; needs both prediction files) | E31 |
| `uv run python -m experiments.label_noise` | label coverage and weighting (`label_noise.json`; needs both) | E32 |
| `uv run python -m experiments.tuning` | network settings, validation only (`tuning.json`; GPU) | E33 |
| `uv run python -m experiments.distance_error` | error vs distance (`distance_error.json`; needs both) | E34 |
| `uv run python -m experiments.importance` | input importance (`importance.json`) | E35 |
| `uv run python -m experiments.prediction_map` | predicted map (`prediction_map.json`) | E36 |
| `uv run python -m experiments.test_error_map` | seed-0 test-error map (`test_error_map_seed0.json`; needs both) | E36b |
| `uv run python -m experiments.receptive_field` | window-size sweep (`receptive_field.json`; GPU) | E37 |
| `uv run python -m experiments.local_base` | per-cell ridge base (`local_base.json`; GPU) | E38 |
| `uv run python -m experiments.bayes_rope` | Bayesian comparison (`bayes_rope.json`; needs both) | E39 |
| `uv run python -m experiments.aoa` | area of applicability (`aoa.json`; needs both) | E40 |
| `uv run python -m experiments.conformal` | conformal intervals (`conformal.json`) | E41 |
| `uv run python -m experiments.independent_soundings` | external reference (`independent_soundings.json`; GPU) | E42 |
| `uv run python -m experiments.holdout --dev` | checks the holdout code on seeds 0–4, writes nothing (GPU) | holdout |
| `uv run python -m experiments.s1_gravity_error` | gravity error as input or weight (`s1_gravity_error.json`) | S1 |
| `uv run python -m experiments.s1_gravity_error --control` | shuffled-column control (`s1_control.json`) | S1 |
| `uv run python -m experiments.s2_label_efficiency --unet` | label efficiency (`s2_label_efficiency.json`; GPU) | S2 |
| `uv run python -m experiments.s3_coherence` | coherence by wavelength (`s3_coherence.json`) | S3 |
| `uv run python -m experiments.s4_sparse_soundings` | soundings inside a test tile (`s4_sparse_soundings.json`) | S4 |
| `uv run python -m experiments.s7_ensemble` | ensemble (`s7_ensemble.json`, `s7_preds.npz`; GPU) | S7 |
| `uv run python -m experiments.s6_sandwell` | closer Smith & Sandwell baseline (`s6_sandwell.json`) | S6 |
| `uv run python -m experiments.s5_survey` | survey planning (`s5_survey.json`; after S7) | S5 |

"Both prediction files" are `results/main_preds.npz` and `results/context_vs_pointwise_preds.npz`. They are not
committed: run `experiments.main_preds` and `experiments.context_vs_pointwise` first. The second retrains networks on
the GPU and overwrites `results/context_vs_pointwise.json`, which later scripts read as their reference (E33, E37,
E38, the holdout check, S6, S7), so keep the committed copy (`git restore results/context_vs_pointwise.json`)
unless you mean to replace it.

Figures: `uv run python plot_explainers.py` (split figures) and `uv run python plot_results.py`
(`figures/results_*.png`); the follow-up scripts draw their own figures.

Split tables: `splits/tiles.csv` (seeds 0–4), `splits/tiles_confirm.csv` (5–9) and `splits/tiles_holdout.csv`
(10–14, used once by `experiments.holdout`, which now refuses to run again; see `docs/holdout_protocol.md`) are in git. `uv run python -m src.split --confirm` /
`--holdout` rebuild them only if missing.

All seeds are fixed. Re-runs on our machine (16-thread CPU + RTX 3060) reproduce the saved numbers exactly;
on other hardware, GPU results may differ slightly.

## Tables and figures of the final report
This list shows which script makes each figure and table, in the order of the report. Run a script with
`uv run python -m experiments.<name>`; names with `src.` are written in full. Names that start with `review` are
analyses that we added in December, after the holdout run.

| figure | command | uses the results of |
|---|---|---|
| **Figure 1**, study area and evaluation setup | `uv run python -m experiments.report_figures_v17 1 fig1.png` | no other script, only the grids in `data/` and the tile split of seed 0 |
| **Figure 2**, random versus spatial evaluation | `uv run python -m experiments.report_figures_v17 2 fig2.png` | `src.split_comparison`, `controlled_leakage`, `controlled_leakage_classical`, `review27_kriging_near` |
| **Figure 3**, error breakdown | `uv run python -m experiments.report_figures_v17 3 fig3.png` | `error_breakdown_extended`, `depth_terrain_breakdown`, `distance_error` |
| **Figure 4**, example predictions and full map | `uv run python -m experiments.report_figures_v17 4 fig4.png` | `main_preds`, `context_vs_pointwise`, `review19_direct_networks grids` |
| **Figure 5**, the Aegean Sea | `uv run python -m experiments.aegean_figure_v17 fig5.png` | `aegean_prepare`, `aegean_fewshot`, `aegean_fewshot_tracks` |
| **Figure 6**, larger distances to the training data | `uv run python -m experiments.report_figures_v17 6 fig6.png` | `review9_gap_size` |
| **Figure 7**, two layouts of 1,000 local cells | `uv run python -m experiments.report_figures_v17 7 fig7.png` | `aegean_prepare` |

The notes in brackets say which columns of the table a script makes. A script without a note makes all of them.

| table | rows | script |
|---|---|---|
| **Table 1**, role of the inputs | Mean training depth | `review17_mean_depth` (tiles), `review18_bands_inputs` (bands) |
| | Gravity; Gravity and location; Geology; All inputs | `coords_baseline` |
| | Gravity and regional map; All inputs and regional map | `regional_trend_input` (tiles), `review20_bands_regional_map` (bands) |
| | Geology and long or short wavelengths of gravity | `review26b_why_together` |
| | All without distance to coast, sediment or age | `geology_loo` (tiles), `review18_bands_inputs` (bands) |
| **Table 2**, model comparison | S&S\*, Ridge, LightGBM | `src.tabular_models` (seeds 0–4), `src.confirm` (seeds 5–9), `holdout` (seeds 10–14), `leave_region_out` (bands) |
| | Kriging, Ridge + kriging | `review27_kriging_near` |
| | LightGBM (tuned) | `lgbm_tuning` (seeds 0–9), `review3_two_stage_posthoc` (seeds 10–14, bands) |
| | MLP (direct), U-Net (direct) | `review19_direct_networks` |
| | Ridge + MLP | `context_vs_pointwise` (seeds 0–9), `holdout` (seeds 10–14), `far_region_mlp` (bands) |
| | Ridge + U-Net | `context_vs_pointwise` (seeds 0–9), `holdout` (seeds 10–14), `leave_region_out` (bands) |
| | Ridge + LightGBM | `ridge_lgbm_residual` (seeds 0–9), `review3_two_stage_posthoc` (seeds 10–14, bands) |
| **Table 3**, difference to GEBCO | Ridge, gravity; Ridge, all inputs | `review22_map_vs_gebco` |
| | Ridge + MLP, Ridge + U-Net | `review23_networks_outside_labels` |
| **Table 4**, additional checks | S&S\*, spline of *g* | `spline_baseline` |
| | S&S\*, varying *k* | `s6_sandwell` |
| | S&S\*, *T* without each cell's own tile | `review3_classical_cv` |
| | S&S\*, the three rows with *T* from geology | `review28_regional_map` |
| | Synthetic geology (ridge and LightGBM) | `review4_surrogate_geology` |
| | Geology averaged along the coast (ridge and LightGBM) | `review17_coast_profile` |
| | Geology and synthetic long wavelengths | `review26b_why_together` |
| | Networks with 3 × 3, 7 × 7 and 15 × 15 windows | `receptive_field` |
| | Ridge + U-Net, no maps of the surroundings | `local_base` |
| | Equal weight per tile (three rows) | `review21_tile_weighted` |
| **Table 5**, how certain are the improvements | Adding geology, adding gravity | `review30_geology_intervals` |
| | Comparisons of two models | `review16_seed_analysis` (mean, SD, other splits), `review11_block_bootstrap` (other areas) |
| **Table 6**, local calibration in the Aegean Sea | Rows without CV | `aegean_fewshot` (random), `aegean_fewshot_tracks` (clustered) |
| | Rows with CV | `review29_local_penalty_cv` |

The second model in each row of Table 4 is from Table 1 or 2, or from the same script where the table says *same*.

**Scripts with several steps.** Two environment variables name existing folders for large temporary files: `GRIDS` for
the input grids (about 2.5 GB) and `TMP26` for cell values and partial results. Set them first, for example with
`$env:GRIDS = "D:/grids"` in PowerShell or `export GRIDS=/data/grids` in bash.

| script | steps, in this order | folder |
|---|---|---|
| `review17_coast_profile` | `ridge`, `lgbm` | |
| `review19_direct_networks` | `grids` (also needed for Figure 4 and Table 3), `mlp`, `unet` (GPU) | `GRIDS` |
| `review26b_why_together` | `prepare` (also needed for `review28_regional_map`), `tiles`, `checks`, `lgbm 0 5`, `lgbm 5 10`, `lgbm bands`, `lgbm merge` | `TMP26` |
| `review27_kriging_near` | `random 0` to `random 4`, `tiles 0` to `tiles 14`, `band 0` to `band 2`, `remove 0` to `remove 7`, `merge` | `TMP26` |

**Saved predictions.** Some scripts read saved test predictions, which are not in git. Figure 4, the three scripts of
Figure 3, `review11_block_bootstrap` and `review21_tile_weighted` need `results/main_preds.npz` and
`results/context_vs_pointwise_preds.npz` (see above), and `review30_geology_intervals` needs the first of them. These three
`review` scripts also need `results/holdout_preds.npz`, which was written by the single holdout run.

## Repository layout
| path | content |
|---|---|
| `src/split.py` | frozen geographic split, buffer, random split |
| `src/evaluate.py` | shared metrics (RMSE, MAE, bias, % within ±100 m), used by every model |
| `src/features.py`, `src/dataset.py` | band-pass/smoothed gravity, gradients, per-cell table |
| `src/linear_baseline.py` | Baseline 1 (Smith & Sandwell style) |
| `src/tabular_models.py`, `src/ablation.py` | ridge, LightGBM, input ablation |
| `src/cnn.py` | U-Net (direct / residual / geology channels) |
| `src/split_comparison.py`, `src/confirm.py` | random vs block split, confirmation on seeds 5–9 |
| `download_external.py`, `prepare_grids.py` | data download / label gridding (both write to `data/`) |
| `experiments/` | follow-up experiments E2, E4, E18–E42, the holdout run, S1–S7 |
| `docs/experiment_log.md`, `docs/experiments_s.md`, `docs/holdout_protocol.md` | expectation vs result per experiment; holdout plan |
| `results/` | per-seed metrics (`*.json`), seed-0 test predictions, checkpoint notes |
| `figures/` | report figures |
| `tests/` | split rules, leakage tests, U-Net plumbing |

## Rules we follow
- Model choices use **validation** tiles only. Test tiles are for final numbers.
- Never used as inputs: latitude/longitude, GEBCO, or any surface derived from labels.
- Models are compared per seed (paired). Verdicts are the project's own rules, fixed before each test:
  **confirmed** = better in every seed; **supported** = better in all but one of 5 seeds (≥ 8 of 10) and the
  mean paired gain larger than the standard deviation of the paired differences; otherwise **not
  confirmed**.
