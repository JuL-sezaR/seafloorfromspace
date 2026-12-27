<h1 align="center">Seeing the Seafloor from Space: Prediction&nbsp;of<br>Bathymetry from Satellite Gravity off Northwest Africa</h1>

<p align="center">
  <a href="https://github.com/ysfmerttyldz">Yusuf Mert Yıldız</a> &nbsp;&nbsp;&nbsp; <a href="https://github.com/JuL-sezaR">Sezer Aptourachman</a><br>
  AID202, Fall 2026, final report
</p>

<p align="center">
  <a href="report/seafloorfromspace_final.pdf"><b>Report</b></a> &nbsp;|&nbsp;
  <a href="report/latex"><b>LaTeX source</b></a> &nbsp;|&nbsp;
  <a href="#interactive-map"><b>Interactive map</b></a> &nbsp;|&nbsp;
  <a href="docs/experiment_log.md"><b>Experiment log</b></a>
</p>

<p align="center">
  <img src="figures/readme_3d.png" width="90%" alt="Predicted seafloor off Northwest Africa, seen from the southwest">
</p>
<p align="center">
  <b>The seafloor off Northwest Africa,</b> predicted by ridge regression from satellite gravity and geological maps.<br>
  Land is from GEBCO_2026. Heights are exaggerated 40 times.
</p>

This is the official repository of our final report for the AID202 course. It contains the code, the data splits and the
results of all experiments, and it names the script behind every figure and table.

## Abstract

Accurate maps of seafloor depth (bathymetry) are essential for ocean modelling and navigation, but ships have measured
only a small part of the ocean floor. The rest is predicted from satellite gravity. However, prediction models are
often tested close to their training data, where they appear more accurate than they are far from ships. To address
this issue, we evaluate a classical method, ridge regression, LightGBM and two neural networks on large regions held
out from training off Northwest Africa. Our results show that LightGBM clearly outperforms ridge regression under a
random split, but not on held-out regions, where the inputs matter more than the model. Adding sediment thickness,
seafloor age and distance to the coast to gravity reduces the error of ridge regression from 1,030 to 328 m, and by
about as much on splits kept for the end. Neither gravity nor geology is sufficient alone. A small neural network that
corrects ridge regression reduces the mean error further, but not consistently. The models have large errors in
shallow water, on crust younger than the training data and in another sea. These results show that depth maps should
be evaluated at the distances where they will be used, and that far from ships, better inputs improve the predictions
more than a more complex model.

## Approach

We treat depth prediction as a regression problem. For each cell of a grid of about 480 m, a model takes nine maps of
satellite gravity and three geological maps (sediment thickness, seafloor age and distance to the coast) and predicts
the depth. The depth labels are from multibeam surveys of 99 cruises and cover 2.98 million cells. GEBCO depths are
never an input, since they may include our ship surveys.

<p align="center">
  <img src="figures/readme_fig1.png" width="100%" alt="Measured depth, satellite gravity, sediment thickness and the tile split of seed 0">
</p>
<p align="center">
  <b>Figure 1 of the report.</b> (a) Measured depth, available only along ship tracks. (b) Gravity from satellites,
  available in every cell. (c) Sediment thickness. (d) Tile split of seed 0.
</p>

We compare five models: a simplified version of the classical method of Smith and Sandwell (S&S\*), ridge regression,
LightGBM, and two networks, an MLP and a U-Net, that learn the error of ridge regression. We test them on tiles of
2°×2° that are held out with a buffer of 16 km, on whole latitude bands and in the Aegean Sea. Seeds 0–9 were used
during development. The main models were evaluated on seeds 10–14 once at the end, with the models and the decision rule
fixed beforehand. These holdout seeds are not fully independent, since their test tiles partly overlap with those of the
development seeds. We call an improvement consistent if it appears in at least eight of ten seeds, or four of five, and
if its mean is larger than its standard deviation over the seeds.

## Results

### Random versus spatial evaluation

Under a random split, LightGBM clearly outperforms ridge regression, with an error of 56 m compared to 340 m. On
held-out tiles, the error of LightGBM is 6.5 times higher, while that of ridge regression is almost the same. This is
because a random split leaves training cells right next to the test cells, so it is almost sufficient to know where a
cell is. A low error under a random split thus does not mean that a model can predict depth far from ships.

<p align="center">
  <img src="figures/readme_fig2.png" width="100%" alt="Test RMSE under a random split and on held-out tiles, and test RMSE against the distance to the training data">
</p>
<p align="center">
  <b>Figure 2 of the report.</b> (a) Test RMSE on held-out tiles and under a random split, seeds 0–4. (b) Test RMSE when
  all training cells within a given distance of each test cell are removed.
</p>

### Role of the inputs

Far from ships, most of the improvement is due to geological inputs and not to more complex models. With gravity alone,
ridge regression is only slightly better than predicting the mean training depth (1,097 m). Geology alone is not
sufficient either, while both together reduce the error of ridge regression to about a third of that with gravity alone.

<div align="center">

<b>From Table 1 of the report.</b> Test RMSE (m) on held-out tiles, mean ± standard deviation (SD) over seeds 0–9.<br>
Bold: best of these three; underlined: second best.

| Inputs | Ridge ↓ | LightGBM ↓ |
|:--|:-:|:-:|
| Gravity | 1,030 ± 97.4 | 912 ± 89.9 |
| Geology | <ins>635 ± 115.6</ins> | <ins>613 ± 66.4</ins> |
| All inputs | **328 ± 63.4** | **370 ± 40.5** |

</div>

### Model comparison

The model matters much less than the inputs. LightGBM does not consistently outperform ridge regression. The two
correction networks achieve a lower mean error on the tiles, but this improvement is not consistent. The table shows our
five main models. Table 2 of the report also contains kriging and further variants, which were added after the holdout
run.

<div align="center">

<b>From Table 2 of the report.</b> Test RMSE (m) on held-out tiles (mean ± SD) and on latitude bands (mean of three).<br>
Bold: best of these five; underlined: second best.

| Model | Development ↓<br>(seeds 0–9) | Holdout ↓<br>(seeds 10–14) | Latitude<br>bands ↓ |
|:--|:-:|:-:|:-:|
| S&S\* | 674 ± 140.3 | 748 ± 45.9 | 1,278 |
| Ridge | 328 ± 63.4 | 380 ± 21.1 | **427** |
| LightGBM | 370 ± 40.5 | 390 ± 133.0 | 501 |
| Ridge + MLP | **286 ± 50.1** | **333 ± 52.0** | 438 |
| Ridge + U-Net | <ins>298 ± 30.2</ins> | <ins>352 ± 48.5</ins> | <ins>428</ins> |

</div>

### Example predictions and full map

The remaining error is mostly a wrong depth over wide areas and not missing detail. All models have large errors in
shallow water, and they fail where the inputs are outside the range of the training data, as on crust younger than the
training data and in the Aegean Sea. With errors of several hundred metres, such maps can help to plan surveys but
cannot replace them.

<p align="center">
  <img src="figures/readme_fig4.png" width="100%" alt="Measured and predicted depth on a test tile, the predicted map of the whole area, its difference to GEBCO and a depth profile">
</p>
<p align="center">
  <b>Figure 4 of the report.</b> (a) Measured depth, (b) prediction of ridge regression with the MLP and (c) its error on
  a typical test tile. (d) Ridge regression over the whole area and (e) its difference to GEBCO_2026. (f) Depth along a
  ship track in another test tile.
</p>

## Installation

The code requires [uv](https://docs.astral.sh/uv/) and Python 3.14 or later, which uv can install.

```bash
git clone https://github.com/JuL-sezaR/seafloorfromspace.git
cd seafloorfromspace
uv sync          # creates .venv with the package versions of uv.lock
uv run pytest    # 116 tests; those that need the data are skipped until it is built
```

On Windows and Linux, PyTorch is installed with CUDA 12.8. Only the networks benefit from a GPU. On one RTX 3060, a
network trains in a few minutes.

## Data

All data are from public sources. Please cite the original sources when you use them.

<div align="center">

| Data | Used for | Source |
|:--|:--|:--|
| Multibeam surveys of 99 cruises | depth labels off Northwest Africa | [Tang and Krastel, 2026](https://doi.org/10.1594/PANGAEA.994084) |
| Marine gravity grids, version 34 | gravity inputs | [Sandwell et al., 2021](https://topex.ucsd.edu/pub/global_grav_1min/) |
| GlobSed | sediment thickness | [Straume et al., 2019](https://doi.org/10.1029/2018GC008115) |
| Age of the oceanic crust | seafloor age | [Seton et al., 2020](https://doi.org/10.1029/2020GC009214) |
| GEBCO_2026 | land mask and external comparison | [GEBCO](https://www.gebco.net) |
| EMODnet bathymetry, 2024 | depth labels in the Aegean Sea | [EMODnet](https://doi.org/10.12770/cf51df64-56f9-4a99-b1aa-36b8d7b743a1) |

</div>

The labels and the gravity grids are already in this repository, in `data/`. The other grids are built once, in two
steps:

1. Download a subset of GEBCO_2026 from <https://download.gebco.net> with north 36, south 7, west −32 and east −7.
   Choose the layers *Bathymetry* and *Type identifier grid (TID)* and the format *GeoTIFF*, and unzip the two `.tif`
   files into `data/raw/gebco/`.
2. Download the other sources and build the input maps (about 1.7 GB, about 30 minutes):

   ```bash
   uv run python download_external.py   # downloads the sources and puts them on our grid
   uv run python -m src.features        # gravity at wavelengths of 15 to 160 km
   uv run python -m src.dataset         # table with one row per labelled cell
   uv run python -m src.terrain         # terrain classes, only for the error analysis
   ```

The data of the Aegean Sea are prepared by `experiments.aegean_prepare`, which describes the files that it needs. The
format of all files is explained in [docs/reproduce.md](docs/reproduce.md).

## Reproducing the results

To check the installation and the data, train the classical method, ridge regression and LightGBM on the first split:

```bash
uv run python -m src.tabular_models --seed0
```

This takes about a minute, compares the errors with the stored results (913, 342 and 365 m) and changes no file. The
following commands produce the main results. Every script prints its tables and writes them to `results/<name>.json`,
where the results of all our runs are already stored. `git restore results` brings back the stored files.

```bash
uv run python -m src.tabular_models                 # S&S*, ridge regression and LightGBM, seeds 0-4
uv run python -m src.confirm                        # the same models and ridge + U-Net, seeds 5-9
uv run python -m src.split_comparison               # random split compared to held-out tiles
uv run python -m experiments.coords_baseline        # gravity, geology or both as inputs
uv run python -m experiments.context_vs_pointwise   # ridge + MLP and ridge + U-Net, seeds 0-9 (GPU)
uv run python -m experiments.leave_region_out       # latitude bands
uv run python -m experiments.aegean_fewshot         # the Aegean Sea (after experiments.aegean_prepare)
```

Seeds 10–14 were evaluated by `experiments.holdout`, which refuses to run a second time. All seeds are fixed. On our
machine (16 threads, RTX 3060), repeated runs give exactly the stored numbers, while the results of the networks may
differ slightly on other hardware. The commands of all other experiments are in
[docs/reproduce.md](docs/reproduce.md), and the [experiment log](docs/experiment_log.md) describes what we expected from
each experiment and what we found.

### Tables and figures of the final report

The lists below name the script behind every figure and table row, in the order of the report. Run a script with
`uv run python -m experiments.<name>`; names with `src.` are written in full. Names that start with `review` are
analyses that we added in December, after the holdout run. Figures 2, 3 and 6 need only the stored results, so they can
be redrawn right after the installation.

<details>
<summary><b>Figures 1–8</b></summary>
<br>

<div align="center">

| Figure | Command | Uses the results of |
|---|---|---|
| **Figure 1**, study area and evaluation setup | `uv run python -m experiments.report_figures_v17 1 fig1.png` | no other script, only the grids in `data/` and the tile split of seed 0 |
| **Figure 2**, random versus spatial evaluation | `uv run python -m experiments.report_figures_v17 2 fig2.png` | `src.split_comparison`, `controlled_leakage`, `controlled_leakage_classical`, `review27_kriging_near` |
| **Figure 3**, error breakdown | `uv run python -m experiments.report_figures_v17 3 fig3.png` | `error_breakdown_extended`, `depth_terrain_breakdown`, `distance_error` |
| **Figure 4**, example predictions and full map | `uv run python -m experiments.report_figures_v17 4 fig4.png` | `main_preds`, `context_vs_pointwise`, `review19_direct_networks grids` |
| **Figure 5**, the Aegean Sea | `uv run python -m experiments.aegean_figure_v17 fig5.png` | `aegean_prepare`, `aegean_fewshot`, `aegean_fewshot_tracks` |
| **Figure 6**, larger distances to the training data | `uv run python -m experiments.report_figures_v17 6 fig6.png` | `review9_gap_size` |
| **Figure 7**, two layouts of 1,000 local cells | `uv run python -m experiments.report_figures_v17 7 fig7.png` | `aegean_prepare` |
| **Figure 8**, fewer training tiles and depths inside the test tiles | `uv run python -m experiments.report_figures_v17 8 fig8.png` | `s2_label_efficiency`, `s4_sparse_soundings` |

</div>

The pictures of this page are copies of Figures 1, 2 and 4 and of a 3D view from our slides, with even margins. They are
made by `uv run python -m experiments.readme_figures`.

</details>

<details>
<summary><b>Tables 1–6</b></summary>
<br>

The notes in brackets say which columns of the table a script makes. A script without a note makes all of them.

<div align="center">

| Table | Rows | Script |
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

</div>

The second model in each row of Table 4 is from Table 1 or 2, or from the same script where the table says *same*.

</details>

<details>
<summary><b>Scripts with several steps and saved predictions</b></summary>
<br>

Two environment variables name existing folders for large temporary files: `GRIDS` for
the input grids (about 2.5 GB) and `TMP26` for cell values and partial results. Set them first, for example with
`$env:GRIDS = "D:/grids"` in PowerShell or `export GRIDS=/data/grids` in bash.

<div align="center">

| Script | Steps, in this order | Folder |
|---|---|---|
| `review17_coast_profile` | `ridge`, `lgbm` | |
| `review19_direct_networks` | `grids` (also needed for Figure 4 and Table 3), `mlp`, `unet` (GPU) | `GRIDS` |
| `review26b_why_together` | `prepare` (also needed for `review28_regional_map`), `tiles`, `checks`, `lgbm 0 5`, `lgbm 5 10`, `lgbm bands`, `lgbm merge` | `TMP26` |
| `review27_kriging_near` | `random 0` to `random 4`, `tiles 0` to `tiles 14`, `band 0` to `band 2`, `remove 0` to `remove 7`, `merge` | `TMP26` |

</div>

**Saved predictions.** Some scripts read saved test predictions, which are not in git. Figure 4, the three scripts of
Figure 3, `review11_block_bootstrap` and `review21_tile_weighted` need `results/main_preds.npz` and
`results/context_vs_pointwise_preds.npz` (see
[docs/reproduce.md](docs/reproduce.md#saved-predictions)), and `review30_geology_intervals` needs the first of them. These three
`review` scripts also need `results/holdout_preds.npz`, which was written by the single holdout run. To
repeat this run in a copy of the repository, remove `results/holdout.json` and commit this change. After that,
`uv run python -m experiments.holdout` runs again (GPU).

</details>

## Interactive map

The file [demo/index.html](demo/index.html) is an interactive map of the study area. It shows the predicted depth, its
uncertainty and its difference to GEBCO, and it compares the predictions with the ship measurements on held-out tiles.
Download the file and open it in a browser; nothing has to be installed.

## Repository layout

```
├── report/                final report (PDF); report/latex can be uploaded to Overleaf as it is
├── src/                   data pipeline, splits, models and metrics
├── experiments/           scripts of the single experiments and of the figures
├── splits/                training, validation and test tiles of every seed
├── results/               results of every experiment (JSON)
├── figures/               figures of the experiments, the slides and this page
├── docs/                  all commands, experiment log, holdout protocol, proposal and progress report
├── demo/                  interactive map
├── tests/                 tests of the splits, the leakage rules and the models
├── data/                  labels and gravity grids; the scripts build the other grids here
├── download_external.py   downloads the other data sources
├── prepare_grids.py       makes the label and gravity grids from the original files
├── plot_*.py              figures of the data, the results and the slides
└── demo_build.py          makes the interactive map and material for the slides
```

## Citation

```bibtex
@misc{yildiz2026seafloor,
  title  = {Seeing the Seafloor from Space: Prediction of Bathymetry
            from Satellite Gravity off Northwest Africa},
  author = {Y{\i}ld{\i}z, Yusuf Mert and Aptourachman, Sezer},
  year   = {2026},
  note   = {AID202 Fall 2026, final report}
}
```

## Acknowledgements

This work was carried out as a project of the AID202 course in Fall 2026. It builds on open data from PANGAEA, the
satellite gravity grids of Sandwell and colleagues, GlobSed, the seafloor age grid of Seton and colleagues, GEBCO and
EMODnet. We thank the teams behind them.
