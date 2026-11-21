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
Test RMSE on held-out 2°×2° tiles, mean ± std over 10 tile assignments (details: `docs/report_notes.md`):

| model | RMSE (m) |
|---|---|
| classical linear method (sounding trend + k · band-pass gravity) | 674 ± 140 |
| LightGBM, all features | 370 ± 41 |
| ridge, all features | 328 ± 63 |
| ridge + residual U-Net with geology channels | 298 ± 30 |

A random cell split instead of the geographic split makes LightGBM look 6.5× better (56 m) and flips the
model ranking.

## Setup
Requires [uv](https://docs.astral.sh/uv/) and Python ≥ 3.14 (uv can install it).

```
uv sync            # creates .venv from uv.lock (PyTorch with CUDA 12.8 on Windows/Linux)
uv run pytest      # 51 tests; data-dependent tests are skipped until the data below exist
```

## Data
Data files are not in git (except the label grids already in `data/`), so build them once.

1. **Labels** (`data/depth_480m.tif`, `data/validfrac_480m.tif`): committed. They were made by
   `prepare_grids.py` from the PANGAEA multibeam compilation (doi:10.1594/PANGAEA.994084). Rebuilding them
   needs that file and the paths at the top of the script.
2. **GEBCO_2026 + TID subset** (manual, the GEBCO bulk server may be unreachable):
   - go to <https://download.gebco.net>;
   - enter North 36, South 7, West −32, East −7;
   - choose the layers *Bathymetry* + *Type identifier grid (TID)*, format *GeoTIFF*;
   - submit the basket and unzip the two `.tif` files into `data/raw/gebco/`.
3. **Everything else**, downloaded, cropped and regridded automatically (~1.7 GB download, about 30 min):
   ```
   uv run python download_external.py   # Sandwell & Smith V34 gravity/VGG/error, crustal age, GlobSed,
                                        # land mask, distance to coast, GEBCO on the 480 m grid
   uv run python -m src.features        # band-pass gravity  -> data/grav_bp_480m.tif
   uv run python -m src.dataset         # per-cell feature table -> data/cells_480m.npz
   ```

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
Run in this order. Each step prints its tables and writes `results/*.json`:

```
uv run python -m src.evaluate            # GEBCO reference by TID
uv run python -m src.linear_baseline     # Baseline 1 (classical method)
uv run python -m src.tabular_models      # ridge + LightGBM vs Baseline 1
uv run python -m src.ablation            # input ablation
uv run python -m src.split_comparison    # random vs block split
uv run python -m src.cnn                 # U-Net direct + residual (GPU recommended)
uv run python -m src.cnn --geology       # residual U-Net + geology channels
uv run python -m src.cnn --geology --no-sediment
uv run python -m src.split --confirm     # only if splits/tiles_confirm.csv is missing
uv run python -m src.confirm             # all main models on fresh seeds 5-9
uv run python plot_explainers.py         # split figures
uv run python plot_results.py            # result figures -> figures/results_*.png
```

Optional analyses: `uv run python -m experiments.baseline_diagnostics` and
`uv run python -m experiments.tile_size`.

Each script takes a few minutes on a 16-thread CPU + RTX 3060. All seeds are fixed; re-runs reproduce the
saved numbers exactly.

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
| `download_external.py`, `prepare_grids.py` | data download / label gridding |
| `results/` | per-seed metrics (`*.json`), seed-0 test predictions, checkpoint notes |
| `figures/` | report figures |
| `tests/` | split rules, leakage tests, U-Net plumbing |

## Rules we follow
- Model choices use **validation** tiles only. Test tiles are for final numbers.
- Never used as inputs: latitude/longitude, GEBCO, or any surface derived from labels.
- Models are compared per seed (paired). "Better" means better in every seed, by more than the spread.
