# Checkpoint 21 Nov 2026: data, split, Baseline 1, ridge / LightGBM, input ablation

Status: **local only, not pushed.** All numbers are RMSE etc. in metres on TEST cells of the frozen split
(`splits/tiles.csv`, commit `2617c05`), seeds 0–4, mean ± std, unless stated otherwise.

## 1. Data on the 480 m grid
- Labels: 2,981,947 cells (validfrac ≥ 0.5), 10.6% of the 28.0 M-cell grid. All grids aligned.
- Downloaded and regridded with `download_external.py`:
  - GEBCO_2026 + TID (reference only);
  - land mask, distance to coast;
  - Sandwell V34 gravity, VGG and gravity error, with a 2° margin;
  - GlobSed v3 sediment;
  - Seton 2020 crustal age.
- Missing values on labelled cells: crustal age 5.4% (continental margin, no oceanic crust), sediment 0.2%.
- The re-downloaded V34 gravity/VGG match the committed `grav_480m.tif` / `vgg_480m.tif` (max diff 3e-5).

## 2. Leakage: GEBCO_2026 vs our labels

| | RMSE | MAE | ±100 m |
|---|---|---|---|
| all labelled cells | 60.3 | 24.9 | 96.1% |
| test tiles, seeds 0–4 | 60.1 ± 13.1 | 25.0 ± 5.2 | 95.6% |
| seed 0 test, TID "measured" | 58.6 | 19.7 | 97.3% |
| seed 0 test, TID "not measured" | 101.7 | 50.6 | 86.8% |

GEBCO marks 69% of labelled cells as directly measured, so it already contains our surveys.
Reference only, never an input.

## 3. Split (frozen, `2617c05`)

- **Tiles and proportions:** 2°×2° tiles, 70 with labels. Each set holds 70/15/15% (±1%) of the
  *labelled cells*. Validation and test are depth-balanced to train (mean within 150 m, shallow share
  within 2 points).
- **Buffer:** train cells within 16 km of a validation or test tile are dropped.
- **Seed 0:** train 64.9%, val 15.8%, test 14.2%, buffer 5.1%.
- **Variability:** results vary a lot between seeds (±170 m for Baseline 1), so models are always
  compared with **paired per-seed differences**.

## 4. Baseline 1: classical linear method (`src/linear_baseline.py`)
Model: `depth = sounding trend (train labels, Gaussian sigma 30 km) + a + k · g_bp(15–160 km)`.

| model | RMSE | MAE | ±100 m |
|---|---|---|---|
| sounding trend only | 694 ± 160 | 449 | 24.8% |
| **trend + k·g_bp (official Baseline 1)** | **653 ± 172** | 445 | 25.2% |

- **Coefficient:** k ≈ 12.8 m/mGal. The gravity term only gains ~40 m.
- **Error grows with distance to the nearest train cell (seed 0):**

  | distance | RMSE |
  |---|---|
  | 16–30 km | 509 m |
  | 30–60 km | 753 m |
  | 60–100 km | 902 m |
  | > 100 km | 1164 m |

  62% of seed-0 test cells are more than 60 km from any train cell.
- **Diagnostic only (not a result):** a trend built from *all* labels gives 275 m. Most of the error
  therefore comes from extrapolating the long-wavelength trend into 2° tiles.
- **Physical age/sediment trend (GDH1, Stein & Stein 1992) rejected on validation:** 711 m vs 666 m.
  - GDH1 is flat for 46–194 Ma crust (5501–5640 m), while observed depth spans 0–5900 m.
  - In the fit, age acts as a proxy for margin position, with the wrong sign: corr(depth, age) = +0.58.

### Local experiment: tile size (not in repo, split NOT changed)

| tiles | Baseline 1 RMSE | train lost to buffer |
|---|---|---|
| 2° (frozen) | 651 ± 170 | 8% |
| 1° | 493 ± 34 | 18% |
| 0.5° | 492 ± 42 | 35% |

The evaluation choice alone moves RMSE by ~160 m and the seed spread by 5×. This is worth an analysis
paragraph next to hypothesis 4. The frozen 2° split stays.

## 5. Ridge and LightGBM on the same 12 features (`src/dataset.py`, `src/tabular_models.py`)

**Features:**
- gravity: raw, band-pass 15–160 km, smoothed (σ 5/20/50 km), x/y gradients;
- VGG: raw and smoothed (σ 20 km);
- sediment thickness, crustal age, distance to coast.

**Never used:** lat/lon, GEBCO, and the label-derived trend.

**Protocol:**
- ridge alpha is chosen on seed-0 validation cells;
- LightGBM uses early stopping on validation cells;
- each model trains on 600 k train cells per seed and is evaluated on all test cells.

| model | RMSE | MAE | bias | ±100 m |
|---|---|---|---|---|
| Baseline 1 | 653 ± 172 | 445 | −21 | 25.2% |
| **Ridge** | **331 ± 76** | 243 | −14 | 28.1% |
| LightGBM | 363 ± 33 | 288 | −68 | 21.6% |

Paired RMSE differences per seed (0 / 1 / 2 / 3 / 4):

| comparison | mean | per seed |
|---|---|---|
| Ridge − Baseline 1 | −322 | −571 / −388 / −141 / −142 / −368 |
| LightGBM − Baseline 1 | −290 | −548 / −351 / −42 / −229 / −282 |
| LightGBM − Ridge | +32 | +23 / +37 / +99 / −87 / +86 |

LightGBM gain share, seed 0:

| feature | share |
|---|---|
| age | 48% |
| grav_s20 | 13% |
| dist_coast | 11% |
| sed | 10% |
| grav_s50 | 7% |
| grav | 6% |
| all others (band-pass gravity, VGG, gradients, grav_s5) | ≤ 2% each |

LightGBM early-stops after 39–398 trees. Validation RMSE (seed 0): LightGBM 287 vs ridge 391, so its
validation advantage does not carry over to test.

## 6. Input ablation (`src/ablation.py`)

| inputs | Ridge | LightGBM |
|---|---|---|
| A gravity only | 1062 ± 82 | 936 ± 111 |
| B + VGG | 1018 ± 124 | 904 ± 97 |
| C + distance to coast | 867 ± 154 | 732 ± 73 |
| D + sediment | 460 ± 37 | 404 ± 56 |
| E + age (all) | 331 ± 76 | 361 ± 28 |

Paired change when adding each group (number of seeds that improve):

| group added | Ridge | LightGBM |
|---|---|---|
| + VGG | −45 (3/5) | −32 (5/5) |
| + dist_coast | −150 (4/5) | −172 (5/5) |
| + sediment | −408 (5/5) | −328 (5/5) |
| + age | −128 (4/5) | −43 (5/5) |

LightGBM − ridge per input set:

| inputs | difference | seeds where LightGBM is better |
|---|---|---|
| A | −126 | 5/5 |
| B | −114 | 3/5 |
| C | −135 | 4/5 |
| D | −55 | 4/5 |
| E | +30 | 1/5 |

## 6b. Random cell split vs block split (`src/split_comparison.py`, hypothesis 4)
Same models, same seeds. "Random" = labelled cells shuffled into 70/15/15, no buffer.

| model | block | random | random − block (per seed) | block / random |
|---|---|---|---|---|
| Baseline 1 | 653 ± 172 | 236 ± 0.8 | −417 (−677 −422 −199 −364 −423) | 2.8× |
| Ridge (all) | 331 ± 76 | 340 ± 0.4 | +9 (−2 +71 +46 −119 +48) | 1.0× |
| LightGBM (all) | 363 ± 33 | **56 ± 0.2** | −307 (−309 −251 −338 −316 −323) | **6.5×** |
| LightGBM (gravity only) | 936 ± 111 | 401 ± 1.5 | −535 (−496 −626 −677 −433 −443) | 2.3× |

- **Random split is far too optimistic for every model that can use neighbours:**
  - LightGBM (all) reaches 56 m and 94.8% of cells within ±100 m, i.e. GEBCO-on-measured-cells level.
  - LightGBM hits the 3000-tree cap without early stopping, because validation neighbours are also in
    train.
- **Ridge is unaffected (1.0×).** A linear model cannot memorise neighbours. This is a useful control:
  the gap is spatial memorisation.
- **The model ranking flips:**
  - block: Ridge < LightGBM (all) < Baseline 1 < LightGBM (gravity);
  - random: LightGBM (all) < Baseline 1 < Ridge < LightGBM (gravity).

  A random split would not just inflate scores; it would pick the wrong model.
- **False certainty:** under the random split the seed-to-seed std is < 2 m, against 33–172 m under
  the block split.

## 6c. CNN: U-Net on 64×64 gravity + VGG patches (`src/cnn.py`, RTX 3060)
- **U-Net direct** (the proposal's design) predicts depth.
- **U-Net residual** (added after the ablation) predicts the ridge model's error; final = ridge + U-Net.
- Hyperparameters were not tuned: see `docs/report_notes.md` §5.

| model | RMSE | MAE | bias | ±100 m |
|---|---|---|---|---|
| Ridge (all) | 331 ± 76 | 243 | −14 | 28.1% |
| U-Net direct (grav + VGG) | 887 ± 121 | 655 | −86 | 10.8% |
| U-Net residual on ridge | 340 ± 57 | 256 | −18 | 26.1% |

Paired per seed (0 / 1 / 2 / 3 / 4):

| comparison | mean | per seed |
|---|---|---|
| U-Net residual − Ridge | **+9** | −9 / +66 / −15 / −25 / +28 (better in 3/5) |
| U-Net direct − LightGBM, same inputs (set B) | −18 | +12 / −9 / +11 / −50 / −51 |
| U-Net direct − Ridge, same inputs (set B) | −131 | −185 / +38 / +104 / −165 / −447 |

Epochs at stop, with patience 6 (direct / residual):

| seed | direct | residual |
|---|---|---|
| 0 | 37 | 18 |
| 1 | 8 | 8 |
| 2 | 7 | 14 |
| 3 | 7 | 11 |
| 4 | 39 | 9 |

Learning curves are in `figures/results_cnn_learning_curves.png`:
- **Direct:** overfits in some seeds; validation improves only for seeds 0 and 4.
- **Residual:** stays near the ridge-alone reference, i.e. it has little to learn, which is different from
  overfitting.

A retrain with logging reproduced all test numbers exactly.

## 6d. Residual U-Net + geology channels (`python -m src.cnn --geology`)
Channels: gravity, VGG, distance to coast, sediment, age, plus missing flags.

**Test RMSE:** 285 ± 25 m (MAE 223, bias −39).

| comparison | mean | per seed | seeds better |
|---|---|---|---|
| vs ridge | −46 | −68 / +8 / +6 / −139 / −38 | 3/5 |
| vs plain residual U-Net | −55 | — | 4/5 |
| vs LightGBM (all) | −78 | — | 5/5 |

- Validation: beats "ridge alone" in 4/5 seeds.
- Training RMSE falls to ~165 m, with validation best at epochs 2–8: some memorisation.
- **[DISCLOSE]** chosen after the plain residual test results; GlobSed caveat applies.

## 6e. Sediment-free check (`python -m src.cnn --geology --no-sediment`)
GlobSed is removed from both the ridge base and the U-Net channels.

| model | test RMSE |
|---|---|
| Ridge, no sediment | 462 ± 131 |
| U-Net residual + geology, no sediment | 396 ± 46 |

| comparison | mean | per seed | seeds better |
|---|---|---|---|
| U-Net − Ridge (no sediment) | −66 | −152 / +97 / −33 / −201 / −38 | 4/5 |
| removing sediment, U-Net | +111 | — | worse in 5/5 |
| removing sediment, ridge | +130 | — | worse in 5/5 |
| U-Net (no sediment) − Baseline 1 | −257 | — | 5/5 |

The ML conclusions hold without sediment; the absolute numbers depend on it.

## 7. Hypotheses: where they stand
- **H1 (ML beats classical):** yes with geological inputs (all 5 seeds, ~300 m better). **No with
  gravity only**: 936–1062 m vs 653 m, because the classical method gets long wavelengths from nearby
  soundings. The report must state this nuance.
- **H2 (nonlinearity, same inputs):** supported for gravity-only inputs (A: 5/5 seeds). Not supported
  with all inputs (E: LightGBM worse in 4/5). Likely cause: LightGBM memorises location through crustal
  age.
- **H3 (VGG on steep features):** first sign only.
  - VGG helps LightGBM a little in 5/5 seeds.
  - A gravity + VGG U-Net adds nothing over ridge; with geology channels it does (§6d, §6e).
  - The terrain classes still need to be defined (before looking at results).
- **H1 without sediment:** the sediment-free ridge + residual U-Net beats Baseline 1 in 5/5 seeds (−257 m).
- **H4 (random vs block split):** strongly supported. For every model except ridge, the random split
  gives lower RMSE in all 5 seeds (2.3–6.5×, gaps far larger than the seed spread). It also flips the
  model ranking (section 6b).

## 8. Open issues
1. **GlobSed leakage, unverified.** Sediment gives the biggest gain (−330 to −410 m, 5/5 seeds).
   - If GlobSed thickness = basement depth − a bathymetry grid, it carries depth information.
   - Check the methods of Straume et al. 2019 (G-cubed, doi:10.1029/2018GC008115). The paper PDF could
     not be reached from this machine.
   - Until checked, report sediment-based results with this caveat.
2. **Crustal age acts as a location proxy** in this region. Mark it as optional in the proposal?
3. **Dependencies:** `scikit-learn` and `lightgbm` were added to `pyproject.toml`; `uv.lock` was not
   regenerated (run `uv lock`).
4. **The CNN needs a GPU machine** (TODO `[GPU]`). Suggested design:
   - predict the residual of the ridge model from 64×64 gravity + VGG patches;
   - reason: a 31 km patch cannot see the 100–200 km margin structure.

## 9. Reproduce

```
python download_external.py      # GEBCO subset must be placed in data/raw/gebco/ (download.gebco.net)
python -m src.features           # data/grav_bp_480m.tif
python -m src.dataset            # data/cells_480m.npz
python -m src.evaluate           # GEBCO reference table
python -m src.linear_baseline    # Baseline 1 (+ physical-trend check on validation)
python -m src.tabular_models     # ridge + LightGBM vs Baseline 1
python -m src.ablation           # input ablation
python -m src.split_comparison   # random vs block split (hypothesis 4)
```

Runtime on a 16-thread laptop: a few minutes per script.
