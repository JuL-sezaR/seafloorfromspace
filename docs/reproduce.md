# Details for reproducing the experiments

The [README](../README.md) explains the installation, the data and the main commands. This page holds the details: the
format of the data, the splits, our rules and the command of every experiment. All commands are run from the main folder
of the repository, and all paths start there.

- [Grids in the repository](#grids-in-the-repository)
- [Data contract](#data-contract)
- [The split (frozen)](#the-split-frozen)
- [Rules we follow](#rules-we-follow)
- [Main experiments](#main-experiments)
- [Follow-up experiments](#follow-up-experiments)
- [Saved predictions](#saved-predictions)
- [Source files](#source-files)

## Grids in the repository
Only four grids are in git: `data/depth_480m.tif`, `data/validfrac_480m.tif`, `data/grav_480m.tif` and
`data/vgg_480m.tif`. They come with `git clone`; a zip of the working folder may not contain them. They were made by
`prepare_grids.py` from the PANGAEA multibeam compilation (doi:10.1594/PANGAEA.994084) and version 34 of the gravity grids
of Sandwell and Smith. To rebuild them:
```
uv run python prepare_grids.py --multibeam <multibeam .tif> --grav <grav_*.nc> --vgg <curv_*.nc>
```
The script writes the four files into `data/`, where every other script reads them. `download_external.py` downloads the
other sources into `data/raw/`, crops them and puts them on the same grid; `--regrid` skips the download if `data/raw/` is
already filled.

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

Split tables: `splits/tiles.csv` (seeds 0–4), `splits/tiles_confirm.csv` (5–9) and `splits/tiles_holdout.csv`
(10–14, used once by `experiments.holdout`, which now refuses to run again; see `docs/holdout_protocol.md`) are in git. `uv run python -m src.split --confirm` /
`--holdout` rebuild them only if missing.

## Rules we follow
- Model choices use **validation** tiles only. Test tiles are for final numbers.
- Never used as inputs: latitude/longitude, GEBCO, or any surface derived from labels.
- Models are compared per seed (paired). Verdicts are the project's own rules, fixed before each test:
  **confirmed** = better in every seed; **supported** = better in all but one of 5 seeds (≥ 8 of 10) and the
  mean paired gain larger than the standard deviation of the paired differences; otherwise **not
  confirmed**.

The final report uses one rule only. It calls an improvement *consistent* if it appears in at least 8 of 10 seeds (or 4 of
5) and if its mean is larger than its standard deviation over the seeds. Some analyses of the report give the location or a
regional map built from training labels to a model on purpose, to show what they contribute (Table 1). The five main models
do not use the location, and only the classical method uses such a map, which is part of the method.

## Main experiments
Every script prints its tables and writes `results/<name>.json`. The column *log* gives the number of the experiment in
[experiment_log.md](experiment_log.md) (E1–E55 and the holdout run) or [experiments_s.md](experiments_s.md) (S1–S7);
[report_notes.md](report_notes.md) has the full tables. Run the main experiments in this order:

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

## Follow-up experiments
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

The list covers the experiments up to E42 and S1–S7. The scripts behind the figures and tables of the final report are listed in
the [README](../README.md#tables-and-figures-of-the-final-report), and the first lines of each script say what it does.

Figures: `uv run python plot_explainers.py` (split figures) and `uv run python plot_results.py`
(`figures/results_*.png`); the follow-up scripts draw their own figures.

## Saved predictions
"Both prediction files" are `results/main_preds.npz` and `results/context_vs_pointwise_preds.npz`. They are not
committed: run `experiments.main_preds` and `experiments.context_vs_pointwise` first. The second retrains networks on
the GPU and overwrites `results/context_vs_pointwise.json`, which later scripts read as their reference (E33, E37,
E38, the holdout check, S6, S7), so keep the committed copy (`git restore results/context_vs_pointwise.json`)
unless you mean to replace it.

## Source files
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
