# Report notes: observations, results and decisions (for the progress and final reports)

Working notes from the experiments of 21 Nov 2026, ordered by report section. For "what we expected vs what happened" per experiment, see `docs/experiment_log.md`. Full numbers are in
`results/checkpoint_2026-11-21.md`.

Conventions used below:
- unless stated otherwise, numbers are test cells of the frozen 2° block split (commit `2617c05`),
  seeds 0–4, mean ± std, in metres;
- "paired" = difference within the same seed;
- **[VERIFY]** = not yet checked; do not state as fact;
- **[DISCLOSE]** = must be said openly in the report.

---

## 1. Introduction / motivation: points to make
- The headline story: **how you evaluate decides what you conclude.**
  - LightGBM's geographic-split RMSE (363 m) was 6.5× its random-split RMSE (56 m).
  - It also picks a different winner.
  - Global products (GEBCO) probably draw on our surveys: TID marks 69% of labelled cells as directly
    measured. TID gives the source *type*, not the cruise, so this is likely overlap, not proof.
- We now have evidence for the proposal's third motivation bullet ("easy to evaluate on data the product
  has already seen"); see sections 3 and 6.
- **Second headline: on unsurveyed tiles, ML with large-scale geology beats the classical method.** This
  is confirmed on fresh splits (§7.10). The ridge + residual U-Net has the lowest mean error, but its
  advantage over ridge alone was **not confirmed** (3/5 seeds in both groups); report it as not confirmed,
  not as equivalent (equivalence would need a margin defined in advance).

  | pipeline | test RMSE |
  |---|---|
  | classical (sounding trend + gravity) | 653 ± 171 |
  | sediment-free: ridge + residual U-Net (gravity, VGG, distance to coast, age) | **396 ± 46** |
  | with GlobSed sediment | 285 ± 25 (GlobSed here is Divins 2003, a seismic/drilling compilation; no bathymetry step described, §7.4) |

  The ranking and the gains hold with and without sediment (§7.8).

## 2. Data section
- **Labels:** multibeam compilation, NW African margin (Tang et al. 2026, PANGAEA.994084).
  - Block-averaged 40 m → ~480 m: 12 × 12 source pixels, grid 4851 × 5775 = 28.0 M cells.
  - 11.2% of cells have any data; 2,981,947 cells (10.6%) have ≥ 50% coverage and are used.
  - Depth range −14 to −5,891 m, median ≈ −3,750 m. No cell is above sea level.
  - Neighbouring labelled cells differ by a median of only **3.8 m**: the reason random splits leak.
- **Gravity:** Sandwell & Smith V34 at 1 arc-min: free-air anomaly, VGG, gravity error.
  - Extracted with a **2° margin** so 15–160 km filtering has no edge effects.
  - Bilinear to the 480 m grid.
  - Check: re-extracted grids match the earlier ones to 3e-5.
- **Covariates:**
  - GlobSed v3 sediment thickness (5 arc-min);
  - Seton et al. 2020 crustal age (1 arc-min);
  - distance to coast (great-circle, from the GEBCO land mask, coast pixels incl. the margin).
- **Missing values on labelled cells:**
  - age 5.4%: continental margin, no oceanic crust;
  - sediment 0.2%.
  - Ridge: median imputation + missing flag. LightGBM: handles NaN natively.
- **Reference only:** GEBCO_2026 elevation + TID (subset W −32, E −7, S 7, N 36, 15 arc-sec).
  Never an input.
- **Not used as inputs:** lat/lon, GEBCO, and any label-derived surface (see §4).
- **Gravity error grid:** has a few negative values in the source file (−5 mGal min). 94% of those cells
  are on land, so they are irrelevant.

## 3. Leakage quantification (risk section / results)

| GEBCO_2026 vs our labels | RMSE | MAE | ±100 m |
|---|---|---|---|
| all labelled cells | 60.3 | 24.9 | 96.1% |
| test tiles, seeds 0–4 | 60.1 ± 13.1 | 25.0 ± 5.2 | 95.6% |
| seed 0 test, TID "direct measurement" (10–17) | 58.6 | 19.7 | 97.3% |
| seed 0 test, TID other | 101.7 | 50.6 | 86.8% |

- **69%** of labelled cells are ≥ 50% "directly measured" in the GEBCO TID; 71% have any measured part.
- For scale: ~138 m global RMS of predicted bathymetry (Harper & Sandwell 2024, as quoted in the
  proposal; checked against the paper, §13).
- Even TID "not measured" cells score 102 m. GEBCO may be interpolating between our tracks or using
  regional grids built from them. Wording: "GEBCO is informed by these surveys", not "GEBCO equals our
  labels".

## 4. Split / experimental setup
- **Tiles:** 2° × 2°, aligned to even degrees; 143 tiles, 70 with labels. Labelled cells per tile range
  from 106 to 127,000, which is why tiles are balanced by **cell count, not tile count**.
- **Assignment rule:**
  - 70/15/15% of labelled cells ±1%;
  - validation and test resemble train in depth: mean within 150 m, share shallower than 1000 m within
    2 points.
  - Why: without the depth constraint, a pilot draw gave a test set 500 m shallower on average than train,
    with 3× the shallow share.
- **Buffer:** 16 km, around validation AND test tiles.
  - Why 16 km: about the resolution of satellite gravity (10–15 km). Costs 7–10% of train cells.
  - 32 km would cost 15% on the frozen seed 0 (19% on an earlier pilot assignment); see
    `figures/buffer_16km_vs_32km.png`.
  - The validation buffer is our addition beyond the original proposal; the reason is that model
    selection should not leak either.
  - Check: the minimum distance of any kept train cell to a validation/test tile is 16.0 km.
- **Seeds 0–4:** seed 0 is the main split. Frozen in `splits/tiles.csv` before any model was trained
  (commit `2617c05`).
- **Seed spread is large** (Baseline 1: ±172 m), so every comparison is reported as **paired per-seed
  differences**. "Better" = better in every seed and by more than the std. (Later refined into confirmed / supported / not confirmed: see `docs/reproduce.md`, "Rules we follow".)
- **Metrics:** RMSE, MAE, bias (prediction − truth; positive = too shallow), share within ±100 m. One
  shared function (`src/evaluate.py`) refuses NaN predictions instead of skipping them.
- **[DISCLOSE]** During development, **test results of Baseline 1 were looked at for diagnosis**
  (distance analysis, oracle trend). Every choice was made on validation only:
  - ridge alpha;
  - LightGBM early stopping;
  - the physical-trend choice.

  The frozen split was not changed after seeing results. The tile-size experiment was run locally
  without changing the split, and is reported only as an analysis.

## 5. Methods
- **Band-pass gravity:** difference of two Gaussian low-passes, half response at 15 km and 160 km.
  - Separable filter, longitude sigma scaled by cos(lat).
  - Synthetic check — passband: 0.50 at 15 km, 0.91 at 40–80 km, 0.49 at 160 km.
  - Synthetic check — stopband: 0.00 at 5 km, 0.10 at 400 km.
- **Baseline 1 (simplified Smith & Sandwell 1997):**
  - Model: depth = sounding trend + a + k · g_bp.
  - Sounding trend: train depths in 4.8 km blocks, normalised Gaussian smoothing with σ = 30 km (= half
    response at 160 km). Held-out tiles are filled with wider kernels (60/120/240 km); this uses train
    cells only.
- **Variant tried and rejected on validation:** physical regional depth from crustal age (GDH1, Stein &
  Stein 1992) + sediment, with a shrinking sounding correction (§7.2).
- **Tabular models: 12 features.**
  - gravity: raw, band-pass, smoothed σ 5/20/50 km, east/north gradients;
  - VGG: raw and smoothed σ 20 km;
  - sediment, age, distance to coast.
  - Ridge: median imputation + missing flags, standardisation, alpha = 0.01 (chosen on seed-0 validation;
    alpha barely matters).
  - LightGBM: lr 0.05, 63 leaves, min 200 per leaf, 0.8 row/column subsampling, early stopping (100
    rounds) on validation cells.
  - Training sample: 600 k train cells per seed. Evaluation: all test cells.
- **CNN (`src/cnn.py`), trained on an RTX 3060 (12 GB).**
  - **Architecture:** U-Net with 3 down/up levels (32/64/128/256 channels), blocks of 2 × (3×3 conv +
    BatchNorm + ReLU), transposed-conv upsampling; 1.93 M parameters.
  - **Inputs:** 64×64-cell (~31 km) patches of gravity anomaly + VGG, normalised with train-cell
    mean/std.
  - **Variants:**
    - **direct** (proposal design): predicts depth;
    - **residual** (added after the tabular results): predicts the error of the ridge model, final =
      ridge + U-Net.
  - **Loss:** MSE masked to train cells inside each patch, so validation/test/buffer labels never enter
    the loss.
  - **Training:** AdamW (lr 1e-3, weight decay 1e-4); LR halved after 2 epochs without validation
    improvement; batch 64; 150 steps per epoch; at most 40 epochs.
  - **Early stopping:** patience 6, min improvement 0.5 m on 1,500 fixed validation patches. The best
    epoch is restored.
  - **Other settings:** random 90° rotations + flips; fp16 mixed precision.
  - **Test inference:** each whole test tile + 32-cell input margin, fully convolutional.
  - **Hyperparameters were NOT tuned** (sensible defaults); say so in the report.
  - **[DISCLOSE]** The residual variant was designed after seeing the tabular / ablation test results.
    It was fixed before any CNN test result was seen, and nothing was changed afterwards.

## 6. Results: main tables

### 6.1 Baseline 1 and ML models

| model | RMSE | MAE | bias | ±100 m |
|---|---|---|---|---|
| Baseline 1 (sounding trend + k·g_bp) | 653 ± 172 | 445 | −21 | 25.2% |
| Ridge, all features | **331 ± 76** | 243 | −14 | 28.1% |
| LightGBM, all features | 363 ± 33 | 288 | −68 | 21.6% |

- **Paired per seed:**
  - Ridge − Baseline 1 = −322 (all 5 seeds better);
  - LightGBM − Baseline 1 = −290 (5/5);
  - LightGBM − Ridge = +32 (LightGBM better in only 1/5).
- **Gravity coefficient:** k ≈ 12.8 m/mGal, stable across trend variants (12.8–13.1). The Bouguer-slab
  value is 1/(2πGΔρ) ≈ 14 m/mGal for Δρ = 1670 kg/m³, so the estimate is physically reasonable
  (our own calculation).

### 6.2 Input ablation

| inputs | Ridge | LightGBM |
|---|---|---|
| A gravity only | 1062 ± 82 | 936 ± 111 |
| B + VGG | 1018 ± 124 | 904 ± 97 |
| C + distance to coast | 867 ± 154 | 732 ± 73 |
| D + sediment | 460 ± 37 | 404 ± 56 |
| E + age (all) | 331 ± 76 | 361 ± 28 |

Paired gains when adding each group (number of seeds that improve):

| group added | Ridge | LightGBM |
|---|---|---|
| VGG | −45 (3/5) | −32 (**5/5**) |
| distance to coast | −150 (4/5) | −172 (5/5) |
| sediment | **−408 (5/5)** | **−328 (5/5)** |
| age | −128 (4/5) | −43 (5/5) |

### 6.3 Random vs block split (hypothesis 4)

| model | block | random | block / random | random − block, per seed |
|---|---|---|---|---|
| Baseline 1 | 653 ± 172 | 236 ± 0.8 | 2.8× | all 5 negative |
| Ridge (all) | 331 ± 76 | 340 ± 0.4 | **1.0×** | mixed (−119 … +71) |
| LightGBM (all) | 363 ± 33 | **56 ± 0.2** | **6.5×** | all 5 negative |
| LightGBM (gravity only) | 936 ± 111 | 401 ± 1.5 | 2.3× | all 5 negative |

Model ranking:
- block: Ridge < LightGBM < Baseline 1 < LightGBM (gravity);
- random: LightGBM < Baseline 1 < Ridge < LightGBM (gravity).

### 6.4 Tile size (analysis only; Baseline 1; local run with the split rules, the frozen split unchanged)

| tiles | RMSE | train lost to buffer | test cells > 60 km from train |
|---|---|---|---|
| 2° | 651 ± 170 | 8% | 54% |
| 1° | 493 ± 34 | 18% | 22% |
| 0.5° | 492 ± 42 | 35% | 6% |

## 7. Observations and interpretation (discussion material)

### 7.1 Why the classical method fails on block splits
- Baseline 1 error grows with distance to the nearest train cell (seed 0):

  | distance | RMSE |
  |---|---|
  | 16–30 km | 509 m |
  | 30–60 km | 753 m |
  | 60–100 km | 902 m |
  | > 100 km | 1164 m |

  62% of test cells are > 60 km away.
- Oracle diagnostic (trend from *all* labels, cheating, diagnostic only): 275 m.
  **Most of the error is the long-wavelength trend extrapolated into unsurveyed tiles, not the gravity
  term.** The gravity term itself only gains ~40 m.
- Smaller tiles help until ~1° (−160 m, 5× smaller spread), then plateau at ~490 m even when 94% of test
  cells are within 60 km. Interpolating depth across a steep continental margin is hard even a few tens of
  km away.
- Message: the classical method relies on nearby soundings for long wavelengths. In truly unsurveyed areas
  it collapses. That is exactly the use case of predicted bathymetry.
- **On seed 0 the ML models' error does not rise with distance as the classical method's does** (seed 0
  only, bins 16–30/30–60/60–100/> 100 km; E34 repeats this for seeds 0–9 and all models; flat bin means do
  not show that distance has no effect within individual tiles) (test RMSE by distance to the nearest train
  cell; `figures/results_error_vs_distance.png`):

  | model | 16–30 km | 30–60 km | 60–100 km | > 100 km |
  |---|---|---|---|---|
  | Baseline 1 | 509 | 752 | 902 | 1164 |
  | Ridge | 410 | 369 | 343 | 277 |
  | LightGBM | 344 | 330 | 390 | 372 |

  Their inputs are available everywhere, so they do not depend on nearby soundings. Near training data
  the gap to Baseline 1 is small (~100–165 m); far away it is 800–900 m.
- **Error maps** (`figures/results_error_maps.png`, seed-0 test tiles 16–18°N, 26–22°W):

  | model | RMSE in the window |
  |---|---|
  | Baseline 1 | 519 m |
  | Ridge | 190 m |
  | LightGBM | 440 m |

  Baseline 1 makes large too-deep errors along tracks crossing steep features. LightGBM is systematically
  too deep over the whole window (uniform blue), a regional bias rather than local misses. Ridge errors are
  small and smooth.

### 7.2 Crustal age is a location proxy here, not physics
- Two populations, not to be mixed:
  - whole study area: crust 46–194 Ma, where GDH1 spans 4963–5640 m (~680 m);
  - **labelled cells: 90–194 Ma** (99% older than 99 Ma), where GDH1 spans only **5451–5640 m (~190 m)**.
  - The observed depth of the labelled cells spans 0–5900 m because of the margin.
  - (An earlier version said "46–194 Ma → 5501–5640 m"; that mixed the two ranges. Corrected after review.)
- **Why it was rejected:** validation RMSE (below). The small GDH1 range on labelled cells is a likely
  physical reason, not a proof.
- On train cells:
  - corr(depth, age) = **+0.58**, opposite to cooling physics (older should be deeper);
  - corr(age, distance to coast) = −0.38;
  - corr(depth, distance to coast) = −0.56.
- The fitted age-depth model came out with the wrong sign. Validation RMSE (seed 0): physical 711 m vs
  sounding trend 666 m, so it was rejected.
- **48%** of LightGBM's total split-gain importance (seed 0) is assigned to age. This is a share of the
  training-loss reduction from tree splits, not of the RMSE improvement. With age, LightGBM loses to ridge (+30 m, 4/5 seeds). Without
  age (sets A–D), LightGBM beats ridge.
- Interpretation: tree models use age to memorise regions, which does not transfer to new tiles; ridge
  can only use it as a smooth trend. Possibly note in the proposal that age is optional (it was optional
  in docs/TODO.md).

### 7.3 Most skill comes from large-scale covariates, not short-wavelength gravity
- LightGBM split-gain importance shares (seed 0; shares of training-loss reduction, not of RMSE):

  | feature | share |
  |---|---|
  | age | 48% |
  | grav_s20 | 13% |
  | dist_coast | 11% |
  | sed | 10% |
  | grav_s50 | 7% |
  | grav | 6% |
  | grav_bp + VGG + gradients | ≈ 2% together |

- Gravity alone (set A) is worse than Baseline 1 (936–1062 vs 653 m): the models have no access to
  long-wavelength depth.
- So **H1 holds only with geological covariates**, and the report must say so.
- VGG adds a small but consistent gain for LightGBM (−32 m, 5/5 seeds). This is the only evidence on H3
  so far.

### 7.4 Sediment thickness: biggest gain; leakage checked against the GlobSed paper
- Adding sediment lowers RMSE in every seed, on average by 408 m (ridge) and 328 m (LightGBM); corr(depth, sediment) = +0.69 on labelled cells.
- Plausible physics: thick sediment on the margin, shallower seafloor.
- Feared leak: if GlobSed thickness = basement depth − a bathymetry grid, then sediment encodes depth.
- **What the paper says** (Straume et al. 2019, G-cubed 20, doi:10.1029/2018GC008115; full text read
  21 Nov 2026):
  - GlobSed is a **merge of existing sediment-thickness grids**:
    - new NE Atlantic (≥ 50°N), Arctic, Southern Ocean and Mediterranean compilations;
    - elsewhere, the NCEI grids (Divins 2003; Whittaker et al. 2013);
    - remaining gaps filled with the 1° Laske et al. (2013) grid.
  - **For our region (9–34°N, 30–9°W) the source is Divins (2003)** (orange in their Fig. 2a).
    - EPcrust covers North Africa but was used only in the Mediterranean.
    - No Laske fill is marked near NW Africa.
    - Whittaker et al. (2013) only updated the Australia–Antarctica region.
  - Divins (2003) was compiled from "published isopach maps", DSDP/ODP drilling and seismic reflection
    profiles. Thickness from seismic is the travel time between the seafloor and basement reflectors in
    the same record, so it needs no bathymetry grid.
  - Bathymetry (GEBCO_2014) appears in the paper **only for its residual-bathymetry analysis** (§3.2,
    sediment-unloaded basement depth), *after* the grid was built. It is not used to make the thickness
    grid.
  - The NE Atlantic part used "gravity guided kriging" to fill gaps, but that is north of 50°N, outside
    our area.
- **Conclusion:** the paper describes no step that derives sediment thickness in our region from a
  bathymetry grid. The direct leak is therefore **unlikely**.
- **What remains unverifiable from this paper:** how the older hand-drawn isopach maps behind Divins (2003)
  were contoured in data gaps. Contouring guided by physiography would add a weak, indirect link to
  bathymetry.
- **Reporting:**
  - Present the sediment results as valid, noting that GlobSed is an independent seismic/drilling
    compilation in this region.
  - Keep the sediment-free pipeline (§7.8, 396 m) as a robustness check. All conclusions hold without
    sediment.
  - The sediment gain is consistent with margin geology: thick sediment on the continental rise.

### 7.5 Random split behaviour
- Under the random split, LightGBM never early-stops: it hits the 3000-tree cap, because validation
  neighbours are in train.
- Under the block split, it stops after 7–398 trees. One case (seed 2, gravity only) stopped after
  **7 trees**: the validation tiles gave almost no transferable signal.
- Random split results barely vary across seeds (std < 2 m), against 33–172 m for the block split.
  The random split gives **false precision** as well as optimism.
- Ridge is a natural control: it cannot memorise neighbours, so its score does not change (1.0×). The gap
  of the other models is spatial memorisation.

### 7.6 CNN results (`results/cnn.json`)

| model | test RMSE | paired vs reference (per seed) |
|---|---|---|
| U-Net direct (grav + VGG) | 887 ± 121 | vs LightGBM with the same inputs: −18 (+12 −9 +11 −50 −51) |
| U-Net residual on ridge | 340 ± 57 | vs ridge: **+9** (−9 +66 −15 −25 +28) |

- **Spatial context alone does not solve the problem.** With gravity + VGG only, the U-Net is about as
  good as LightGBM on the same inputs (904 m). Both are far worse than Baseline 1, which has soundings.
  A 31 km patch cannot see the 100–200 km margin structure.
- **The residual U-Net gives no reliable gain over ridge.** It is better in 3 of 5 seeds (by 9–25 m) and
  worse in 2 (by 28 and 66 m). By our criterion this is no improvement.
- **Learning curves** (`figures/results_cnn_learning_curves.png`, stored in `results/cnn.json`):
  - **Direct:** training RMSE falls steadily (seed 0: 942 → 632 m).
    - Validation improves meaningfully only for seeds 0 and 4 (best epochs 31 and 33).
    - Seeds 1–3 peak at epoch 1–2. Seed 3 is classic overfitting: training error falls while validation
      rises from 578 to ~720 m.
  - **Residual:** *not* classic overfitting. Training RMSE barely falls (e.g. 322 → 305 m), and validation
    stays close to the "ridge alone" reference on the same patches:

    | seed | ridge alone | best U-Net |
    |---|---|---|
    | 0 | 367 | 328 |
    | 1 | 422 | 416 |
    | 2 | 551 | 506 |
    | 3 | 260 | 260 |
    | 4 | 269 | 263 |

    After ridge there is little left that gravity + VGG patches can explain.
  - A retrain with logging reproduced every test number of the first CNN run exactly.
- (An earlier note said "overfitting" for both variants. The curves show it only for some direct runs,
  so that statement was corrected.)

### 7.7 Residual U-Net + geology channels (`python -m src.cnn --geology`, `results/cnn_geology.json`)

**Design:**
- 7 input channels: gravity, VGG, distance to coast, sediment, age, plus 0/1 "missing" channels for sediment
  and age. Gaps are filled with the train mean after normalisation.
- Everything else is as for the residual U-Net.
- **[DISCLOSE]** This variant was chosen *after* the plain residual U-Net's test results were seen. It was
  fixed before its own test results and not tuned afterwards. It carries the GlobSed caveat (§7.4).

**Test RMSE:** 285 ± 25 m. Lowest mean so far, with the smallest seed spread. MAE 223 m, bias −39 m, 27.8%
within ±100 m.

Paired per seed (0 / 1 / 2 / 3 / 4):

| comparison | mean | per seed | seeds better |
|---|---|---|---|
| vs Ridge (all) | −46 | −68 / +8 / +6 / −139 / −38 | 3/5; the 2 losses are small |
| vs plain residual U-Net | −55 | −59 / −58 / +21 / −114 / −66 | 4/5 |
| vs LightGBM (all) | −78 | −91 / −29 / −93 / −52 / −124 | **5/5** |
| vs Baseline 1 | −368 | — | 5/5 |

**Validation agrees:** on the same validation patches it beats "ridge alone" in 4/5 seeds.

| seed | ridge alone | best U-Net |
|---|---|---|
| 0 | 367 | 278 |
| 1 | 422 | 457 (worse) |
| 2 | 551 | 482 |
| 3 | 260 | 245 |
| 4 | 269 | 235 |

**Learning curves:**
- Training RMSE now falls from ~270 to ~165 m (plain residual: ~320 → ~300 m).
- Validation is best at epochs 2–8 and then flattens or rises. The network has much more to learn once it
  sees the geology maps around each cell, and part of it is memorisation.

**Reading:**
- Spatial context helps *when combined with* the large-scale covariates: the U-Net can use the *shape* of
  the distance-to-coast / sediment / age fields around a cell, not just their value at the cell.
- By the strict criterion (better in every seed) it beats LightGBM but not ridge.
- Treat it as the most promising model, not a confirmed winner, because:
  - it was chosen after test results were seen (forking paths);
  - the sediment leak question is still open.
- A clean confirmation would re-run it without sediment, or on a fresh split assignment (seeds 5–9).

### 7.8 Sediment-free check (`python -m src.cnn --geology --no-sediment`, `results/cnn_geology_nosed.json`)

**Setup:**
- GlobSed is removed from **both** the ridge base and the U-Net channels. Ridge uses 11 features: gravity,
  VGG, age, distance to coast. U-Net uses 5 channels: gravity, VGG, distance to coast, age, age-missing.
- No test result of this variant was seen before it was fixed.

| model | test RMSE | MAE | bias |
|---|---|---|---|
| Ridge, no sediment | 462 ± 131 | 338 | −66 |
| U-Net residual + geology, no sediment | **396 ± 46** | 303 | −107 |

Paired per seed (0 / 1 / 2 / 3 / 4):

| comparison | mean | per seed | seeds better |
|---|---|---|---|
| U-Net − Ridge (both without sediment) | **−66** | −152 / +97 / −33 / −201 / −38 | **4/5** |
| U-Net without − with sediment | +111 | +121 / +159 / +56 / +129 / +89 | 0/5 |
| Ridge without − with sediment | +130 | +205 / +70 / +95 / +191 / +90 | 0/5 |
| U-Net (no sediment) − Baseline 1 | **−257** | −518 / −221 / −79 / −152 / −317 | **5/5** |
| U-Net (no sediment) − LightGBM (all, *with* sediment) | +33 | — | 2/5 |

**Reading:**
1. **Sediment helps both models in every seed, on average by 130 m (ridge) and 111 m (U-Net) RMSE.** That makes the GlobSed question
   important for the size of the headline numbers.
2. **The ML conclusions do not depend on sediment:**
   - H1 still holds without it: the U-Net beats Baseline 1 in all 5 seeds by 257 m on average.
   - The spatial-context gain of the U-Net over ridge is at least as large without sediment (−66 m, 4/5)
     as with it (−46 m, 3/5).
3. **Validation does not always agree with test** for single seeds.
   - Seed 3: validation says the U-Net is worse than ridge alone (466 vs 327 m), test says it is much
     better (449 vs 649 m).
   - Seed 1: worse on both.
   - With only ~10 validation/test tiles per seed, single-seed verdicts are noisy, so report the 5-seed
     paired view.
4. **Headline for the report:**
   - with GlobSed: 285 ± 25 m;
   - without sediment: 396 ± 46 m;
   - classical method: 653 ± 171 m on unsurveyed tiles.

   The GlobSed paper shows no bathymetry-derived step in our region (§7.4). Give the sediment-free number
   as a robustness check, not as the main result.
- **Implication for H3:** the CNN does not (yet) show that local gravity shape helps on new regions.
  Possible next steps:
  - record learning curves;
  - stronger regularisation (dropout, smaller network, more augmentation);
  - larger patches or a multi-scale input;
  - add the covariates as channels (the proposal's "later also the covariates").

### 7.9 Confirmation on fresh splits: PLAN (written and committed before any run on seeds 5–9)

**Why:** several model choices (residual U-Net, geology channels, no-sediment check) were made after seeing
test results on seeds 0–4. Seeds 5–9 are new tile assignments built with the same rules
(`splits/tiles_confirm.csv`, `python -m src.split --confirm`). No model was looked at on them.

**Models:** each is trained and tested on every seed 5–9 with exactly the settings used on seeds 0–4. Nothing
is tuned on these seeds.
1. Baseline 1 (sounding trend + k·g_bp)
2. Ridge (all features)
3. LightGBM (all features)
4. U-Net residual + geology channels (with sediment)
5. Ridge (no sediment)
6. U-Net residual + geology channels, no sediment (ridge base without sediment)

**Claims to check (paired per seed, test RMSE):**

| # | claim |
|---|---|
| C1 | Ridge (all) < Baseline 1 |
| C2 | U-Net residual + geology < Ridge (all) |
| C3 | U-Net residual + geology < LightGBM (all) |
| C4 | U-Net residual + geology (no sediment) < Ridge (no sediment) |
| C5 | U-Net residual + geology (no sediment) < Baseline 1 |
| C6 | Ridge (all) < LightGBM (all), i.e. no gain from trees with all inputs |

**Verdicts, fixed in advance:**
- **confirmed:** better in all 5 seeds;
- **supported:** better in 4/5 seeds AND mean paired improvement > std of the paired differences;
- **not confirmed:** anything else.

The verdicts are reported as they come out, including failures.

### 7.10 Confirmation RESULTS (seeds 5–9, `results/confirm.json`)

| model | test RMSE, seeds 5–9 | all 10 seeds |
|---|---|---|
| Baseline 1 | 695 ± 117 | 674 ± 140 |
| Ridge (all) | 325 ± 57 | 328 ± 63 |
| LightGBM (all) | 377 ± 50 | 370 ± 41 |
| U-Net residual + geology | **311 ± 32** | **298 ± 30** |
| Ridge (no sediment) | 477 ± 30 | 469 ± 90 |
| U-Net residual + geology (no sediment) | 439 ± 107 | 418 ± 81 |

Pre-registered verdicts on seeds 5–9 (paired; negative = first model better). The last column pools all
10 seeds and is descriptive only, not part of the plan.

| claim | mean | per seed 5–9 | verdict | all 10 seeds |
|---|---|---|---|---|
| C1 Ridge (all) < Baseline 1 | −370 | −540 −257 −476 −151 −426 | **CONFIRMED** | better in 10/10, −346 |
| C2 U-Net + geology < Ridge (all) | −14 | +41 −39 −59 −39 +25 | **NOT CONFIRMED** | 6/10, −30 |
| C3 U-Net + geology < LightGBM (all) | −66 | −75 +4 −114 −103 −42 | **SUPPORTED** | 9/10, −72 |
| C4 U-Net (no sed.) < Ridge (no sed.) | −37 | −90 −22 −153 +49 +29 | **NOT CONFIRMED** | 7/10, −52 |
| C5 U-Net (no sed.) < Baseline 1 | −256 | −430 −168 −495 +27 −211 | **SUPPORTED** | 9/10, −257 |
| C6 Ridge (all) < LightGBM (all) | −52 | −116 +43 −55 −64 −67 | **NOT CONFIRMED** (4/5, but mean < std) | 8/10, −42 |

**What this changes:**
- **Robust (replicated on fresh splits):**
  - ML with geological covariates beats the classical method (C1, and C5 without sediment).
  - The geology U-Net beats LightGBM (C3).
- **Not robust: the U-Net's gain over ridge** (C2, C4).
  - It looked like −46 m on seeds 0–4. On fresh splits it shrinks to −14 m with 3/5 wins; pooled it is
    6/10.
  - The U-Net has the lowest mean RMSE and the smallest seed spread, but **we cannot claim it is better
    than ridge**. Report the advantage as not confirmed (not as "comparable": that is an equivalence
    claim we did not test). Note it was also only 3/5 on the development seeds 0–4.
  - This is the forking-paths effect the confirmation was meant to catch.
- **Sediment-free U-Net is less stable on fresh splits** (439 ± 107). In seed 8 it is even worse than
  Baseline 1 (560 vs 533 m).
- Ridge vs LightGBM with all inputs (H2): ridge is better on average (8/10 seeds pooled), but the
  pre-registered rule is not met on seeds 5–9.

### 7.11 H3 by terrain class: PLAN (written and committed before any model error by class was computed)

**Terrain classes** (`src/terrain.py`, from the TRUE depth; analysis only, never an input):
- **Features:**
  - slope (central differences);
  - roughness = std of depth in a 5×5-cell (~2.4 km) window;
  - TPI = depth − mean depth in a 21×21-cell (~10 km) window. Positive = the cell stands above its
    surroundings.
- **Feature distributions** on labelled cells:

  | feature | median | 95th pct | 99th pct |
  |---|---|---|---|
  | slope | 0.7° | 7.8° | 17° |
  | roughness | 8 m | 86 m | — |
  | TPI | 0 | 66 m | 220 m |

- **Classes:** thresholds set from physical meaning and these distributions only:

  | class | rule | share of labelled cells |
  |---|---|---|
  | seamount/ridge | TPI ≥ 100 m | 2.7% |
  | slope/canyon | slope ≥ 2°, not seamount/ridge | 17.1% |
  | abyssal plain | slope < 0.5°, roughness < 15 m, \|TPI\| < 30 m | 34.1% |
  | other | everything else | 46.1% |

- **Test cells per seed** (0–9): seamount/ridge 8,285–17,905; slope/canyon 60,922–89,380; plain
  124,455–178,562. (The plan commit said 124,019, a typo corrected afterwards; it does not affect the test.)

**Comparison:**
- Gravity-only inputs (ablation set A) vs the same + VGG (set B: + `vgg`, `vgg_s20`).
- Same protocol as `src/ablation.py`.
- Seeds 0–9: seeds 5–9 were never used for the ablation.
- For each seed and class c, the relative gain from VGG: G_c = (RMSE_A,c − RMSE_B,c) / RMSE_A,c.
- **H3 statistic per seed:** D = G_seamount/ridge − G_plain. H3 predicts D > 0.

**Primary model: LightGBM.** Ridge and the slope/canyon class are reported as secondary results.

**Verdicts (10 seeds), fixed in advance:**
- **confirmed:** D > 0 in all 10 seeds;
- **supported:** D > 0 in ≥ 8/10 AND mean(D) > std(D);
- **not confirmed:** anything else.

### 7.12 H3 RESULTS (`python -m src.h3`, `results/h3.json`, seeds 0–9)

Relative RMSE gain from adding VGG to gravity-only inputs (mean over 10 seeds):

| class | LightGBM (primary) | ridge (secondary) |
|---|---|---|
| all test cells | +2.7% | +2.6% |
| seamount/ridge | **+3.8%** | **+9.2%** |
| slope/canyon | +2.5% | +5.9% |
| abyssal plain | +2.7% | −3.6% |

H3 statistic D = G_seamount − G_plain:

| model | mean D | std D | D > 0 in | verdict |
|---|---|---|---|---|
| LightGBM (primary) | +0.010 | 0.058 | 8/10 | **NOT CONFIRMED** (mean < std) |
| ridge (secondary) | +0.127 | 0.193 | 7/10 | not confirmed |

**Reading:**
- The direction matches H3 for both models: the VGG gain is largest on the seamount/ridge class and
  smallest on the plain. The class is TPI ≥ 100 m, i.e. locally elevated cells, not verified seamounts.
- The effect is small and noisy. One seed (8) reverses it strongly: −13% on seamounts for LightGBM.
- The likely reason is that all gravity-only models are poor here (RMSE ~900–1,000 m). Their error is
  dominated by the long-wavelength margin structure, which buries the local signal VGG carries.
- An optional follow-up for the final report, which would need its own plan before running: test H3 where
  the large-scale part is already handled, e.g. VGG added on top of the geology inputs, or in the residual
  U-Net.
- **Report wording:** "H3 is not confirmed. The VGG gain is larger on seamounts/ridges than on the abyssal
  plain on average and in 8/10 seeds, but the difference is smaller than its seed-to-seed spread."

### 7.13 Patch size 64 vs 128: PLAN (written and committed before any 128-patch run)

**Why:** a 64×64 patch (~31 km) cannot see the 100–200 km margin structure. A 128×128 patch (~61 km) sees
twice as far.

**Model:** U-Net residual + geology channels (the best mean model), identical settings except the patch:
- **patch 128:** batch 16 instead of 64, so every step sees the same number of cells (16 × 128² =
  64 × 64²); 32-cell → 64-cell input margin at test time;
- everything else unchanged: early stopping on validation, max 40 epochs, seeds 0–9.

**Comparison:**
- Paired per seed against the existing patch-64 results:
  - seeds 0–4 from `results/cnn_geology.json`;
  - seeds 5–9 from `results/confirm.json`, which used the same settings.
- Command: `python -m src.cnn --geology --patch 128` → `results/cnn_geology_patch128.json`.

**Claim P1:** patch 128 has lower test RMSE than patch 64.

**Verdicts (10 seeds), fixed in advance:**
- **confirmed:** better in all 10;
- **supported:** better in ≥ 8/10 AND mean improvement > std of the paired differences;
- **not confirmed:** anything else.

### 7.13b Patch size RESULTS (`results/cnn_geology_patch128.json`)

U-Net residual + geology channels, test RMSE per seed 0–9:

| patch | per seed (m) | mean ± std |
|---|---|---|
| 64 | 274 277 300 320 254 274 319 280 344 336 | 297.8 ± 30.2 |
| 128 | 306 304 267 374 276 244 300 256 334 352 | 301.4 ± 42.3 |
| 128 − 64 | +32 +27 −34 +55 +22 −30 −18 −24 −10 +16 | mean +3.6, std 30.6 |

- **P1 NOT CONFIRMED:** patch 128 is better in only 5/10 seeds, and the mean is slightly worse.
- Seeing twice as far does not help. The large-scale part is already carried by the ridge base and the
  geology channels, and the extra context adds no transferable signal.
- Training on 128 patches stopped after 7–20 epochs (64: 2–18), with a similar validation-train gap.
- Ridge on the same seeds: 328 ± 63. Patch-128 U-Net vs ridge: −27 m, better in 7/10. This matches the
  patch-64 picture: slightly ahead of ridge on average, not reliably better.

### 7.14 Where the models fail: error by depth, sediment and gravity error (descriptive)
Source: `python -m src.error_analysis`, `results/error_analysis.json`, `figures/results_error_by_bins.png`.
Models: Baseline 1, ridge and LightGBM on seed 0; ridge on seeds 0–9 (mean ± std) as a robustness check.

**Test RMSE by water depth:**

| depth | Baseline 1 (s0) | Ridge (s0) | LightGBM (s0) | Ridge, seeds 0–9 |
|---|---|---|---|---|
| < 1 km | 2596 | 561 | 331 | 693 ± 213 |
| 1–2 km | 1623 | 584 | 360 | 558 ± 168 |
| 2–3 km | 796 | 501 | 431 | 387 ± 112 |
| 3–4 km | 203 | 276 | 384 | 251 ± 69 |
| 4–5 km | 765 | 252 | 307 | 297 ± 60 |
| > 5 km | 1655 | 210 | 325 | 317 ± 218 |

- **The continental slope (< 2 km) is the hardest part** for the ML models: ridge ~560–690 m vs ~250–320 m
  in the deep basin.
- Baseline 1 fails at both ends (shallow and > 5 km). Its trend from distant soundings pulls predictions
  towards mid depths.
- LightGBM is flatter across depths, and better than ridge on the slope in seed 0.

**By sediment thickness** (ridge, seeds 0–9): < 0.5 km: 267, 0.5–1 km: 313, 1–2 km: 278, 2–4 km: 350,
> 4 km: 398 m.
- Thick sediment (the continental rise) is harder.

**By Sandwell & Smith gravity error** (ridge, seeds 0–9): < 1 mGal: 311, 1–2: 403, 2–4: 441, > 4 mGal: 483 m.
- The error rises steadily with the satellite gravity error. Baseline 1 shows the same pattern
  (874 → 1577 m).
- Where the input data are worse, the predictions are worse.
- **Caveat:** gravity error is higher near coasts and steep terrain, so this is partly the same "slope"
  effect. The three breakdowns are not independent.

**Message for the report:** the remaining error is concentrated on the continental slope and rise, where
depth changes fast, sediment is thick and satellite gravity is least accurate.

### 7.15 Resolution floor (descriptive; `python -m src.resolution`, `figures/results_resolution_floor.png`)

**A. Floor from the data:** RMS of the true depth minus its own low-pass (detail shorter than L), i.e. the
error of a perfect predictor that only resolves features longer than L:

| L | 2 km | 5 km | 10 km | 15 km | 20 km | 30 km |
|---|---|---|---|---|---|---|
| floor (m) | 13 | 28 | 45 | **60** | 73 | 97 |

**B. Models, RMSE of block means** (truth and prediction both averaged over k×k cells):

| scale | 480 m | 1 km | 2 km | 5 km | 10 km | 15 km |
|---|---|---|---|---|---|---|
| Ridge, seeds 0–9 | 328 | 334 | 334 | 327 | 321 | 307 |
| LightGBM, seed 0 | 365 | 364 | 362 | 354 | 345 | 344 |
| Baseline 1, seed 0 | 913 | 934 | 931 | 906 | 901 | 852 |

**Reading:**
- **Coarse-scale error is substantial.** With truth and prediction both averaged over 15 km blocks,
  ridge's error is still 307 m (328 m on 480 m cells). This is the direct evidence.
- **Method caveat for B:** a block counts only if ≥ 25% of it is test cells, and each block has equal
  weight. The cell set and the weighting therefore change with block size; the 480 m RMSE weights cells.
- **Detail shorter than 15 km in the truth** has an RMS of ~60 m (A). This is a property of the data, not
  a component of the model error: we did not show that it is independent of the 328 m error, so 60²/328²
  ≈ 3% must not be read as an "explained" or "unavoidable" share. (An earlier version of these notes did.)
- **Correction of an earlier remark:** in discussion we had suggested that the resolution limit of gravity
  sets a floor near ~300 m. The coarse-block result (307 m at 15 km) contradicts that: most of the error
  is still there at scales gravity resolves. Consistent with §7.14 (the slope is hardest) and §7.1.
- Implication: improvements should target the long wavelengths (regional depth on the margin), not finer
  detail. This also explains why a bigger U-Net patch and VGG (local detail) changed little.

### 7.16 Leave a latitude band out (descriptive; `experiments/leave_region_out.py`)
The whole south (8–16N), middle (16–24N) or north (24–34N) band is held out; the model trains on the rest.
Mean test RMSE over the 3 bands, compared with the main block split:

| model | mean RMSE | main split | ratio |
|---|---|---|---|
| Baseline 1 | 1278 | 653 | 1.96 |
| ridge | **427** | 331 | 1.29 |
| LightGBM | 501 | 363 | 1.38 |
| U-Net residual + geology | 428 | 285 | 1.50 |

- Per band (one run each):

  | model | south 8–16N | middle 16–24N | north 24–34N |
  |---|---|---|---|
  | Baseline 1 | 1457 | 991 | 1386 |
  | ridge | 419 | **338** | 522 |
  | LightGBM | 500 | 485 | 518 |
  | U-Net residual + geology | 422 | 425 | **436** |

- Ridge and U-Net have almost the same 3-band mean (427 vs 428 m), but the better model changes by band:
  ridge in the middle (by 87 m), U-Net in the north (by 86 m), about equal in the south. **Use this
  per-band table in the main text**; the mean hides the reversal.
- Ridge has the smallest degradation ratio (1.29×).
- Strong band-wide biases appear, e.g. the middle band is predicted too deep by every model.
- Details and interpretation: `docs/experiment_log.md` E18.

### 7.17 Location features, location effect vs memorisation: PLAN (committed before running)

**Why not SatCLIP:** its spherical-harmonic location encoders (L = 10 / 40) resolve only ~500 km and
coarser, which is far too coarse for a 2,500 km region. The model card also rules out small-area,
fine-grained use. Its weights would also need an untrusted pickle download. We therefore build location
features at controlled scales.

**Location features** (`experiments/location_features.py`): sin/cos of local km coordinates (east, north)
at these wavelengths:

| set | wavelengths | extra |
|---|---|---|
| coarse | 2000, 1000 km | + raw lat/lon |
| medium | 400, 200 km | |
| fine | 50, 20 km | |

Each set is **added** to the 12 standard features.

**Protocol:**
- ridge and LightGBM, as in `src/tabular_models.py`;
- block split on seeds 0–9;
- random cell split on seeds 0–4.

**Pre-registered claims** (paired vs the same model without location features):

| # | claim | verdict rules |
|---|---|---|
| L1 | random split: fine location lowers LightGBM RMSE ("memorisation is visible") | confirmed = all seeds; supported = all but 1 of 5 AND mean > std |
| L2 | block split: fine location does NOT lower LightGBM RMSE ("memorisation does not transfer") | RMSE change ≥ 0; confirmed = 10/10; supported = ≥ 8/10 AND mean > std |
| L3 | block split: coarse location lowers RMSE, for ridge and for LightGBM ("a transferable location effect") | open expectation; same rules as L1 on 10 seeds |

**RESULTS:**

| claim | verdict | detail |
|---|---|---|
| L1 | **confirmed** | random split, fine location helps LightGBM, but only −3 m: it already reaches 56 m without location |
| L2 | **not confirmed** | block split, fine location helped LightGBM slightly: −7 m, 8/10, std 10 |
| L3 ridge | **not confirmed** | block split, coarse: +5.5 m |
| L3 LightGBM | **not confirmed** | block split, coarse: −57 m mean, but std 87, range −181 … +120 |

Key contrast:
- Ridge + coarse location: **−64 m on the random split (5/5), +5.5 m on the block split.**
- Location helps only by interpolating from neighbours, and makes tree models unstable on unsurveyed
  tiles.
- Full interpretation in `docs/experiment_log.md` E19.

### 7.18 Transfer to the Aegean Sea: PLAN (committed before any Aegean result)

**Data** (`experiments/aegean_prepare.py`):
- **Region:** 23.25–29 E × 34–41 N (EMODnet tile F7; the thin strip west of 23.25 E would need the 680 MB tile
  F6).
- **Labels:** EMODnet DTM 2024 F7 *no-GEBCO* cells that are survey-based (interpolation flag 0, n
  soundings > 0, CDI survey id present), averaged to 1/231° cells, labelled when ≥ 50% covered. Same rule
  as NW Africa.
- **Inputs:** the same global grids cropped with a 2° margin, the same features, land mask and distance to
  coast from a GEBCO_2026 subset (N 43, S 32, W 21.25, E 31).

**Design** (`experiments/aegean_transfer.py`):
- **Aegean split:** 1° tiles, 70/15/15 of labelled cells (±2%), 16 km buffer, seeds 0–4.
- **Transfer models:** trained once on NW Africa seed 0; never see Aegean labels.
  - ridge (all), LightGBM (all);
  - ridge / LightGBM on gravity + VGG + distance to coast only;
  - U-Net residual + geology (applied with the NW Africa normalisation);
  - constant = NW Africa mean depth.
- **In-region references:** Baseline 1, ridge (all), LightGBM (all), U-Net residual + geology, constant =
  Aegean train mean.
- All scored on the same Aegean test cells per seed.

**Pre-registered claims** (paired over Aegean seeds 0–4; confirmed = 5/5, supported = 4/5 AND mean > std,
otherwise not confirmed):

| # | claim |
|---|---|
| A1 | in-region ridge < transfer ridge |
| A2 | transfer ridge < constant NW Africa mean (some skill transfers) |
| A3 | transfer ridge < constant Aegean train mean (open; we expect NOT) |
| A4 | transfer U-Net < transfer ridge (open) |
| A5 | transfer ridge on gravity + VGG + coast < transfer ridge with all features (expected yes: age and sediment shift) |

**RESULTS** (seeds 0–4, Aegean test cells):

| model | RMSE |
|---|---|
| **Transfer** | |
| ridge | 1913 |
| ridge (grav + VGG + coast) | 1905 |
| U-Net | 2067 |
| LightGBM (grav + VGG + coast) | 1377 |
| **LightGBM (all)** | **731** |
| NW Africa mean | 2174 |
| **In-region** | |
| **LightGBM** | **440** |
| U-Net | 468 |
| ridge | 520 |
| Baseline 1 | 618 |
| Aegean mean | 1026 |

- **Verdicts:** A1 confirmed; A2–A5 not confirmed.
- **Transfer ridge and U-Net keep NW Africa's depth level** (bias ≈ −1.4 to −1.8 km).
- **Transfer ridge and U-Net are weak, not useless:** on average better than the uninformed NW Africa
  constant (3/5 and 2/5 seeds), never better than the Aegean-mean constant (0/5).
- **Transfer LightGBM (all): the missing-age pattern explains most, not all, of its skill** (E26, §7.22):
  no age 1396 m, flag only 940 m, age + flag 731 m. The gravity + VGG + coast LightGBM beats the
  uninformed constant in 5/5, so a zero gravity contribution is not shown either.
- **Details needed to read the transfer numbers:**
  - transfer and in-region models are scored on the same Aegean test cells of each seed; transfer models
    are fixed (trained once on NW Africa seed 0), so their ± only reflects which cells are tested;
  - labels are EMODnet survey cells only (interpolated cells excluded);
  - missing inputs on labelled cells: age 93.5% (NW Africa 5.4%), sediment 3.4% (0.2%); ridge fills them
    with the training median + a missing flag (NW Africa median for transfer), LightGBM uses NaN natively,
    the U-Net gets missing-mask channels.
- Full reading: `docs/experiment_log.md` E20.

### 7.19 Four further checks from an external review: PLAN (committed before any of them ran)

**Common setup:**
- block split seeds 0–9;
- same protocol as `src/tabular_models.py`;
- paired per-seed differences;
- verdicts: confirmed = 10/10; supported = ≥ 8/10 AND mean > std; otherwise not confirmed.

**E21. Geology only** (`experiments/geology_only.py`):
- Ridge and LightGBM on {distance to coast, sediment, age} vs all 12 features.
- Gravity's added value = RMSE(geology only) − RMSE(all).
- Claims:
  - **G-ridge:** gravity + VGG lower ridge RMSE.
  - **G-lgbm:** same for LightGBM.
- Expectation: yes, but by less than the 330–410 m that sediment added on top of gravity (E6).

**E22. Buffer 16 vs 32 km** (`experiments/buffer_sensitivity.py`):
- Ridge and LightGBM (all features); the test tiles and test cells are identical by construction.
- Descriptive, with a stated expectation:
  - RMSE changes by less than ±5% on average;
  - the model ranking (ridge < LightGBM on average) stays the same.

**E23. VGG and seamount heights** (`experiments/vgg_relief.py`): H3 re-tested with a feature-scale
metric.
- Relief = value − mean over a 21×21-cell (~10 km) window, on test cells only, for both truth and
  predictions.
- On seamount/ridge test cells (`src/terrain.py` class 1):
  - relief RMSE;
  - amplitude = slope of predicted relief on true relief (1 = right height, < 1 = flattened).
- Models: all features vs all minus {vgg, vgg_s20}. LightGBM primary, ridge secondary.
- **Claim V1:** with VGG, the seamount relief RMSE is lower. Amplitude is reported alongside.
- Profile figure across a seamount in a seed-0 test tile.

**E24. Spline Baseline 1** (`experiments/spline_baseline.py`), H2 in a controlled form:
- Same sounding trend and band-pass gravity; the linear k is replaced by a cubic spline (10 quantile
  knots).
- **Claim S1:** the spline has lower RMSE than the linear version.
- Expectation: a small gain at most, since Baseline 1's error is mostly trend error (E2, E17).

### 7.20 Four further checks: RESULTS (follow-ups on already examined seeds 0–9, not a fresh confirmation; `results/geology_only.json`, `buffer_sensitivity.json`, `vgg_relief.json`, `spline_baseline.json`)

**E21 geology only:**
- Ridge: geology only 634.9 ± 115.6 m vs all 328.0 ± 63.4 m → gravity + VGG add **306.9 m**, 10/10 →
  G-ridge **confirmed**.
- LightGBM: 612.8 ± 66.4 vs 369.8 ± 40.5 → **243.0 m**, 10/10 → G-lgbm **confirmed**.
- As expected, smaller than the 330–410 m that sediment added on top of gravity (E6).
- **Report wording:** "Satellite gravity is not redundant with the geological layers: removing it roughly
  doubles the error."

**E22 buffer 32 vs 16 km (identical test cells):**
- Ridge 336.1 vs 328.0 m: +8.0 m (+2.4%), inside the ±5% expectation.
- LightGBM 400.8 vs 369.8 m: +31.0 m (+8.4%), worse in 9/10: **outside** the expectation.
- Ranking unchanged (ridge < LightGBM with both buffers).
- Reading: LightGBM benefits more from train cells 16–32 km away, so its 16 km number is slightly
  optimistic. The 16 km buffer stays (frozen), and the report mentions this sensitivity.

**E23 VGG and seamount heights (relief metric):**
- LightGBM (primary): relief RMSE 202 → 197 m with VGG (−5.3 m, 9/10) → V1 **supported**. Amplitude
  0.34 → 0.36 (higher in 9/10).
- Ridge (secondary): 187 → 198 m (VGG worse in all 10) → **not confirmed**. Amplitude 0.40 → 0.35.
- All models flatten seamounts: amplitude 0.24–0.62 per seed, i.e. a third to a half of the true relief.
- Profile (`figures/results_vgg_profile.png`, seed 0, one row through a test-tile seamount):
  - a ~1 km high, <1 km wide pinnacle is missed by every model;
  - a broad hill (~5 km wide, ~700 m high) is followed only as a gentle bump;
  - LightGBM with VGG is ~500 m too shallow along the whole profile, without VGG it is closer;
  - ridge has a smooth, roughly right shape but is ~800 m too deep (large-scale offset, as in E17).
  - One profile is an illustration, not evidence; the 10-seed numbers above are the result.
- Reading: a feature-scale metric shows the VGG effect for LightGBM more clearly than RMSE did (§7.12), but
  the effect is small. A seamount ~8 km across is near the ~15 km shortest wavelength that satellite
  gravity resolves (our band-pass lower limit; Smith & Sandwell 1994), so its height is poorly constrained.

**E24 spline Baseline 1:**
- Designed 22 Nov, after seeds 0–9 had been examined (H2 itself dates from the revised proposal). All
  spline settings (10 quantile knots, cubic, linear extrapolation, ridge penalty 1e-3) were in the plan
  commit `f8efd8a` and not changed; same trend, cells and band-pass input as the linear version.
- 639.6 ± 139.5 vs linear 674.2 ± 140.3 m → **−34.5 m**, 10/10 → S1 **confirmed**.
- A small gain (5%), as expected: Baseline 1's error is mostly trend error, not the shape of the
  gravity–depth relation.
- This is the cleanest H2 test we have: same inputs, same trend, same train cells; only the relation
  changes.

### 7.21 E25 spatial context vs a pointwise correction: PLAN (committed before running)
**Why:** the proposal promised "tabular models vs. CNN, to test whether spatial context is worth the extra
complexity". Ridge → residual U-Net changes two things at once (a nonlinear correction, and the correction
sees neighbouring cells); E15 only varied the size of the context. Suggested by a fourth external review.

**Design** (`experiments/context_vs_pointwise.py`, `src/cnn.py` `arch="pointwise"`):
- Both corrections are trained on top of the same ridge prediction (all 12 features), with the same 7 input
  channels (gravity, VGG, distance to coast, sediment, age, missing masks for sediment and age), residual
  target, train cells, sampled patches, masked loss, optimiser, schedule and early-stopping rule.
- **Pointwise:** three 1×1-convolution layers (width 128) + 1×1 output, 34,945 parameters. A cell's output
  depends only on the channels at that cell (unit test `test_pointwise_sees_only_its_own_cell`).
- **U-Net:** the existing residual U-Net with geology channels, 1,929,569 parameters, retrained in the same
  script (its earlier per-seed numbers are compared descriptively).
- Ridge itself uses smoothed gravity (σ 5/20/50 km), so "pointwise" means: the *correction* has no spatial
  context.
- Block split seeds 0–9: a follow-up on seeds already examined, not a fresh confirmation.

**Claims** (verdicts: confirmed = 10/10; supported = ≥ 8/10 AND mean > std; otherwise not confirmed):
- **K1 (primary):** U-Net < pointwise; d = RMSE(pointwise) − RMSE(U-Net) per seed, d > 0 = U-Net better.
- **K2:** pointwise < ridge.
- **K3 (secondary):** the context gain is larger on seamount/ridge than on abyssal-plain test cells (E14
  classes): G_c = (RMSE_pointwise,c − RMSE_U-Net,c) / RMSE_pointwise,c, D = G_seamount − G_plain > 0.
- Descriptive: share of the U-Net's mean gain over ridge that the pointwise model already gets.

**Expectation (written before running):** the pointwise model gets a large part (at least half) of the
U-Net's gain over ridge, and K1 is not confirmed: E15 found no gain from more context and E17 found the error
to be large-scale. K3 open.

**Interpretation fixed in advance:**
- K1 confirmed or supported → evidence that spatial context adds to a nonlinear per-cell correction.
- K1 not confirmed and the pointwise share ≥ 0.5 → most of the U-Net's (unconfirmed) gain over ridge is
  available without spatial context.
- Otherwise → inconclusive; reported as such.


### 7.21 RESULTS (`results/context_vs_pointwise.json`, seeds 0–9, follow-up on examined seeds)
| model | parameters | RMSE | MAE | bias | ±100 m |
|---|---|---|---|---|---|
| ridge | — | 328.0 ± 63.4 | 248 | −4 | 27% |
| ridge + pointwise MLP (1×1) | 34,945 | **286.3 ± 50.1** | 217 | −19 | 31% |
| ridge + residual U-Net | 1,929,569 | 297.8 ± 30.2 | 228 | −27 | 29% |

| class (test cells, 10 seeds) | ridge | pointwise | U-Net |
|---|---|---|---|
| seamount/ridge (133,597) | 539 | 399 | 399 |
| abyssal plain (1,467,007) | 245 | 227 | 243 |

- **K1** U-Net < pointwise: **not confirmed** (U-Net better in 2/10; mean RMSE(pointwise) − RMSE(U-Net)
  = −11.5 m).
- **K2** pointwise < ridge: **not confirmed** (+41.8 m, 7/10).
- **K3** context gain seamount > plain: **not confirmed** (D > 0 in 6/10, mean 0.09 < std 0.25).
- Pointwise share of the U-Net's gain over ridge: 41.8 / 30.2 = 1.38.
- The U-Net rerun reproduced the earlier per-seed numbers exactly.
- **Reading by the rule fixed in advance:** the U-Net's (unconfirmed) gain over ridge is available without
  spatial context. This answers the proposal's "is spatial context worth the extra complexity" question
  for this setup: a 55× smaller per-cell correction does as well or better on average. Neither correction
  beats ridge consistently (U-Net 6/10 in E13; pointwise 7/10 here).
- Scope: one pointwise architecture (3 × 128) and one U-Net, seeds 0–9 already examined.

### 7.22 E26 Aegean: is the transfer LightGBM's skill the missing-age pattern? PLAN (committed before running)
**Why:** in E20 the 731 m and 1377 m transfer LightGBM runs differ in both age and sediment, so the
missing-age explanation was a candidate only.

**Design** (`experiments/aegean_age.py`): LightGBM trained once on NW Africa seed 0 (same samples as E20),
scored on the same Aegean test cells (Aegean seeds 0–4). Only the age information changes:
- **no age:** all features except age;
- **flag only:** all features except age + a 0/1 "age missing" column;
- **age + flag:** all features, age as is (NaN where missing). This is E20's model; it should reproduce
  731 m (a check of the setup).

**Claim A6:** flag only < no age (paired over 5 seeds; confirmed = 5/5, supported = 4/5 AND mean > std).

**Rule fixed in advance:** the missing-age explanation is **supported** if A6 is confirmed or supported AND
the age values add at most 100 m beyond the flag (|mean of RMSE(flag only) − RMSE(age + flag)| ≤ 100 m).
Otherwise it is not supported. Also reported: NW Africa seed-0 test RMSE of each variant, and the mean
prediction on Aegean cells with and without age.

**Expectation (written before running):** flag only ≈ age + flag, both clearly better than no age, i.e.
the explanation is supported.


### 7.22 RESULTS (`results/aegean_age.json`)
| age information | NW Africa test (seed 0) | Aegean RMSE (seeds 0–4) | bias |
|---|---|---|---|
| no age | 413 | 1396 ± 507 | −961 |
| flag only | 414 | 940 ± 104 | −584 |
| age + flag (= E20, reproduced) | 365 | 731 ± 137 | −335 |

- **A6** flag only < no age: +455 m, 4/5 → **supported**.
- Age values add 210 m beyond the flag (> 100 m) → by the rule fixed in advance the missing-age
  explanation is **not supported** in its strict form. The flag covers 68% of the gap between "no age"
  and "age + flag".
- **Wording for the report:** "The 'age missing' pattern explains most, but not all, of the transfer
  LightGBM's skill in the Aegean (940 m with the flag only vs 731 m with age, 1396 m without age)."
- Candidate reading (not tested): the remaining 210 m comes from how the NW Africa model is built with age
  values (NW Africa test 365 vs 414 m), since 93.5% of Aegean cells have no age.

### 7.23 Shape census for an H3 follow-up (descriptive; `experiments/feature_census.py`)
True depth only; no model trained, no model error looked at. Rules and full numbers: experiment log E27.
- 365 seamounts/ridges have both flanks measured (of 2,981 TPI ≥ 100 m regions), in 39 of 70 tiles.
- Median width 3.4 km, median steepness 9.0°, median height 291 m.

| group (median split) | features | tiles | test features per seed 0–9 (test tiles) |
|---|---|---|---|
| narrow-steep | 122 | 32 | 26(8) 23(4) 22(6) 30(7) 23(7) 35(6) 10(3) 25(5) 14(5) 23(4) |
| wide-steep | 60 | 20 | 12(3) 16(4) 16(5) 13(3) 10(2) 16(5) 1(1) 7(3) 3(2) 22(5) |
| narrow-less steep | 77 | 22 | 12(5) 16(3) 11(5) 11(4) 17(3) 11(4) 4(3) 11(4) 8(2) 20(3) |
| wide-less steep | 106 | 25 | 22(5) 19(3) 18(6) 20(4) 12(3) 16(5) 9(3) 9(5) 6(3) 22(5) |

- Decision input for the suggested experiment: the wide-steep group is thin (60 features, 20 tiles; 1–5
  test tiles per seed), and all "narrow" features are below the resolution of satellite gravity.
- **Decision (22 Nov): the full follow-up is not run.** H3 is reported with E14 (not confirmed) and E23
  (relief metric, supported for LightGBM). Report wording: "Ship coverage allows 365 features to be
  measured, but the group sizes per seed and the fact that the narrow features lie below the resolution of
  satellite gravity do not allow the VGG contribution to be separated reliably by width and steepness."


### 7.24 Seed 8 VGG inspection (exploratory; `experiments/seed8_vgg.py`)
Seed 8 was chosen after its result was seen; this inspects one anomaly and does not test H3.

| tile | seamount/ridge cells | RMSE without VGG | with VGG | bias without | bias with | share of the increase |
|---|---|---|---|---|---|---|
| −24E10N | 2,578 | 978 | 1,140 | +837 | +963 | 44% |
| −20E8N | 1,120 | 723 | 957 | +446 | +674 | 22% |
| −18E28N | 2,513 | 758 | 856 | −472 | −556 | 20% |
| −18E20N | 418 | 2,211 | 2,302 | −2,202 | −2,293 | 9% |
| 5 other tiles | 1,656 | | | | | 5% |

- Spread over tiles (top tile 44%, top three 86%); in 7/9 tiles VGG enlarges the existing bias in the same
  direction. Profile in −24E10N: a ~2 km high predicted feature where the multibeam has ~200 m bumps.
- Report wording: "In the one seed where VGG clearly hurt (seed 8), it mainly amplified existing large-scale
  offsets of the gravity-only model across several tiles."

### 7.25 Tile-level comparison (descriptive; `experiments/tile_level.py`)
59 distinct test tiles over seeds 0–9, repeats pooled per tile; difference = RMSE(a) − RMSE(b).

| pair (a vs b) | a better in (all 59 tiles) | median per-tile diff | tile-equal mean | a better in (55 tiles ≥ 2,000 cells) | cell-weighted diff |
|---|---|---|---|---|---|
| 1×1 vs ridge | 40/59 | −36.6 | −52.8 | 38/55 | −42.1 |
| U-Net vs ridge | 36/59 | −18.4 | −31.4 | 34/55 | −33.4 |
| U-Net vs 1×1 | 27/59 | +7.6 | +21.5 | 26/55 | +8.7 |

- The 1×1 model's advantage over ridge spreads over most tiles (40/59; median −36.6 m).
- U-Net vs 1×1: the U-Net is better in 27/59 tiles, median per-tile difference +7.6 m.
- **Planned use:** the table the review recommends for the final report ("which method can be trusted in a
  new tile"). It is also added to the holdout protocol as a descriptive output, without changing the
  primary claims.

### 7.26 Robustness and remaining analyses E30–E36: PLAN (committed before any of them ran)
All on seeds already examined (0–9 or 0–4): follow-ups, not fresh confirmations. Holdout seeds untouched.

**E30 training randomness** (`experiments/init_seeds.py`): splits 0–4; ridge + 1×1 MLP and ridge + U-Net, each
with training seeds = split seed (reproduces E25), +100, +200. Reported: training-seed std per split vs the
std of split means; pointwise − U-Net per split (mean over training seeds).
- **Rule:** E25's conclusion ("the U-Net does not beat the per-cell MLP") is robust to training randomness if
  the 1×1 MLP is better (mean over training seeds) in ≥ 4/5 splits.
- **Expectation:** training-seed std of 5–20 m per model; the conclusion robust.

**E31 tile bootstrap** (`experiments/main_preds.py`, `experiments/bootstrap_tiles.py`): pooled test RMSE
differences over seeds 0–9 for ridge–classical, spline–linear, ridge–ridge(geology), LightGBM–ridge, 1×1–ridge,
U-Net–ridge, U-Net–1×1; 2,000 resamples of the distinct test tiles; 95% percentile interval.
- **Reading fixed in advance:** a difference is "clear at tile level" if its interval excludes 0.
- **Expectation:** ridge–classical, spline–linear and ridge–ridge(geology) exclude 0; U-Net–1×1 and
  U-Net–ridge include 0.

**E32 label noise** (`experiments/label_noise.py`): the gridded compilation has no cruise/year/system per cell,
so only validfrac (covered share of the cell) is available. (a) test RMSE by validfrac bin; (b) ridge and
LightGBM trained with weight = validfrac vs unweighted, seeds 0–9; claims W1 (ridge), W2 (LightGBM):
weighted < unweighted (confirmed 10/10; supported ≥ 8/10 and mean > std).
- **Expectation:** error slightly higher at low validfrac; weighting changes RMSE by < 1%; W1, W2 not confirmed.

**E33 tuning sensitivity** (`experiments/tuning.py`): one factor at a time around the defaults, selection by
mean VALIDATION RMSE on seeds 0–4 (U-Net: base width 16/64, lr 3e-4/3e-3; 1×1 MLP: width 64/256, 2/4 layers,
lr 3e-4/3e-3). If a non-default setting is selected, its test RMSE on seeds 0–9 is reported next to the
default, and the E25 comparison is repeated with the selected settings.
- **Expectation:** small changes (< 15 m); the E25 conclusion unchanged.
- The holdout protocol keeps the default settings unless M and S decide otherwise before freezing.

**E34 error vs distance to training data** (`experiments/distance_error.py`): all main models, seeds 0–9
pooled, bins 16–30, 30–50, 50–100, ≥ 100 km. Descriptive. Expectation: error rises with distance for every
model, fastest for the classical method.

**E35 input importance** (`experiments/importance.py`): ridge standardised coefficients and grouped permutation
importance on validation cells (gravity, VGG, distance to coast, sediment, age), ridge and LightGBM, seeds 0–9.
Descriptive. Expectation: sediment and distance to coast largest for ridge; age large for LightGBM.

**E36 prediction map** (`experiments/prediction_map.py`): ridge trained on all labelled cells, applied to every
4th ocean cell, next to GEBCO; for the presentation. Agreement with GEBCO is not accuracy.

### 7.27 E37 receptive-field sweep: PLAN (committed before running)
**Why:** E25/E30 found the per-cell (1×1) correction at least as good as the U-Net. Where between one cell and a
31 km patch does extra context stop helping?
**Design** (`experiments/receptive_field.py`, `src/cnn.py` `ConvStack`): the E25 residual setup with only the
window changed: 1×1 (E25), 3×3 (1 conv layer, ~1.4 km), 7×7 (3 layers, ~3.4 km), 15×15 (7 layers, ~7.2 km),
U-Net (E25). Width 128; 42k / 338k / 929k parameters. Seeds 0–9, training seed = split seed (single training
run per split; E30 shows ~12–21 m training-seed spread).
**Claim R1:** the 15×15 model is worse than the 1×1 model (confirmed 10/10; supported ≥ 8/10 and mean > std).
**Expectation:** 3×3 within ~10 m of 1×1 (the gravity grid is coarser than the cells); RMSE rises with the
window; R1 supported.

### 7.28 RESULTS E30–E36 (full tables: experiment log E30–E36)
- **E30:** the per-cell (1×1) MLP beats the U-Net in 5/5 splits on average over three training seeds (rule
  ≥ 4/5: robust); U-Net training-seed std 20.9 m vs 11.6 m. Single-run U-Net comparisons (E13) were
  therefore never reliable.
- **E31:** tile-cluster bootstrap intervals exclude 0 for ridge − classical (−352 m), spline − linear
  (−34 m), gravity's value on top of geology (−309 m) and 1×1 − ridge (−42 m); U-Net − ridge (−33 m,
  [−70, −2]) is borderline; U-Net − 1×1 and LightGBM − ridge include 0.
- **E32:** low-validfrac cells have ~100 m higher error (5% of test cells, confounded with location);
  weighting by validfrac changes nothing reliable.
- **E33:** validation-only tuning selects the default settings for both networks.
- **E35:** LightGBM relies most on age, then gravity and sediment; ridge permutation numbers are inflated by
  collinearity and are not a contribution measure.
- **E36:** product map next to GEBCO; agreement with GEBCO is not accuracy (measured error: E36b).
- **Wording rule for the report:** the gain over the classical method is described with the two controlled
  comparisons (E21: 635 → 328 m by adding gravity to geology; E24: 674 → 640 m by a spline), plus the
  sediment pairs (131 / 152 m); they are not added up or used to apportion the total gain.

### 7.29 E38 local-only ridge base: PLAN (committed before running)
**Question:** does the 1×1 correction do well because its inputs already carry neighbourhood information?
In E25 the ridge base uses band-passed and smoothed gravity, gradients and smoothed VGG.
**Design** (`experiments/local_base.py`): ridge base on per-cell values only (raw gravity, raw VGG, sediment,
age, distance to coast + missing flags); the 1×1 MLP and the U-Net unchanged (same 7 raw channels, training as
E25, training seed = split seed); seeds 0–9 (follow-up on examined seeds). Satellite gravity is physically
smooth and the geology grids are coarse, so only the pre-computed context is removed.
**Claims** (confirmed 10/10; supported ≥ 8/10 and mean > std):
- **C1:** with the local base, the U-Net is better than the 1×1 MLP.
- **C2:** removing the pre-computed context costs the 1×1 MLP more than the U-Net (compared with E25).
**Rule:** the explanation "the 1×1 MLP does well because its inputs carry pre-computed context" is supported
if C1 and C2 are both confirmed or supported; otherwise not supported.
**Expectation:** the local ridge base is much worse; the U-Net recovers more of it than the 1×1 MLP (C1 and C2
supported). Single training seed per split (E30: 12–21 m training-seed spread).

### 7.30 E39–E41 more modern uncertainty analyses: PLAN (committed before running)
Follow-ups on seeds 0–9; no new model choice depends on them; holdout untouched.

**E39 Bayesian comparison with a ROPE** (`experiments/bayes_rope.py`): Bayesian correlated t-test (Corani &
Benavoli) on per-seed RMSE differences, seeds 0–9; correlation rho = 0.15 (test share; Nadeau–Bengio
heuristic); ROPE ±10 m (sensitivity ±5, ±20 m). Decision: a posterior probability > 0.95 for "a better",
"equivalent" or "b better"; otherwise undecided. Pairs as E31 plus the E37 windows vs 1×1; U-Net vs 1×1
repeated on the 15 E30 runs (training randomness included).
- **Expectation:** ridge vs classical, spline vs linear, gravity's value: "a better"; U-Net vs 1×1:
  undecided (neither better nor equivalent within ±10 m).

**E40 area of applicability** (`experiments/aoa.py`; Meyer & Pebesma 2021): dissimilarity index in the
standardised input space (12 features, median fill + 2 missing flags, equal weights), threshold from
training-point DI against other 2° tiles (largest value ≤ Q3 + 1.5 IQR). (a) Map of the AOA for the E36 area.
(b) Check on test tiles (seeds 0–9): ridge and 1×1 RMSE inside vs outside the AOA. **Claim AOA1:** ridge RMSE
is higher outside (confirmed 10/10; supported ≥ 8/10 and mean > std; seeds with ≥ 200 outside cells).
- **Expectation:** a small share of test cells outside the AOA (< 10%), AOA1 supported; the north-west corner
  of the map outside.

**E41 conformal intervals** (`experiments/conformal.py`): split conformal for ridge, alpha = 0.10, calibrated on
the validation tiles, coverage measured on the test tiles; global and Mondrian (by the E34 distance bands).
**CF1 / CF2:** test coverage within 85–95% in ≥ 8/10 seeds. Width map by distance to surveys.
- **Expectation:** average coverage near 90% but seed-to-seed variation (tiles differ); CF1 not met, CF2
  met or close.

### 7.31 E42 check against soundings outside our compilation: PLAN (committed before running)
**Why:** all accuracy numbers so far use our own multibeam compilation; away from it (e.g. the north-west
corner of the E36 map) we only know the difference to GEBCO's own estimate.
**Design** (`experiments/independent_soundings.py`): reference cells = GEBCO type-identifier share ≥ 0.5
("direct measurement") AND no multibeam pixel of ours (validfrac = 0); 400,000 sampled; reference depth = GEBCO's
gridded value. Models trained on all our labelled cells (product versions): classical method and ridge (as E36).
Reported: RMSE, MAE, bias, within ±100 m, for cells deeper than 200 m (primary) and the shelf separately; by
distance to our nearest labelled cell (0–16, 16–50, 50–100, ≥ 100 km); inside vs outside the area of
applicability (E40 rule). Descriptive; no claim depends on it.
**Caveats:** the reference is GEBCO's grid value, not raw soundings; TID gives the source type, not the cruise.
**Expectation:** ridge RMSE of the same order as on our test tiles (~300–400 m), higher outside the AOA and on
the shelf; the classical method worse with distance.

### 7.32b Note from the ninth review (22 Nov)
- The 1×1 MLP's gain over ridge shrinks from seeds 0–4 to 5–9 like the U-Net's: −65 m (5/5) vs −19 m (2/5).
  The 1×1 MLP was run on all ten seeds at once (E25), after both groups had been examined, so this is not a
  development/confirmation pair; the holdout will test it once.
- Report changes: 1×1 MLP added to the main table (seeds 0–4: 266 ± 34 m, MAE 204; 5–9: 306 ± 59 m, MAE
  230); training-settings table (ridge λ = 0.01 chosen on seed-0 validation, smallest grid value, i.e.
  practically unregularised; standardisation after median imputation; 600,000 uniformly sampled training
  cells); "independent soundings" replaced by the external-reference wording; "within the noise" replaced by
  the Bayesian result (neither better nor equivalent within ±10 m).

### 7.31b E42 amendment (22 Nov, written after the first E42 results, before this rerun)
- A reviewer noted that outside the area of applicability the classical method beat ridge on the external
  reference (1,093 vs 1,361 m). The product **ridge + 1×1 MLP** is added: trained on all labelled cells on top of
  the same product ridge, early stopping on the seed-0 validation tiles, applied cell by cell. All three models
  are scored on the same reference cells. Expectation: the 1×1 MLP is better than ridge outside the AOA (as on
  our test tiles, E40); whether it beats the classical method there is open.
- **Naming of the reference:** "GEBCO grid values at cells GEBCO marks as directly measured that contain no
  multibeam pixel of our compilation" (not raw soundings; possibly partly interpolated; source cruises unknown).

### 7.32 RESULTS E37–E42 (full tables: experiment log)
- **E37:** no window larger than 1×1 is better (3×3 296.6, 7×7 292.9, 15×15 304.6, U-Net 297.8 vs 286.3 m);
  R1 not confirmed (9/10 but mean < std). Window and parameter count change together.
- **E38:** without the pre-computed context all models lose 40–75 m; with it removed the U-Net and the 1×1 MLP
  are level (338 vs 343 m). The pre-computed-context explanation is not supported by the rule.
- **E39:** "better" for ridge vs classical, spline vs linear and gravity's value; every comparison among the
  better models (1×1, U-Net, ridge, windows) is undecided with a ±10 m ROPE, neither better nor equivalent.
- **E40:** test cells outside the AOA have higher error in 10/10 seeds (+213 m; AOA1 confirmed); 14% of the
  map is outside (north-west corner, around the islands).
- **E41:** 90% conformal intervals are calibrated on average (90–92%) but not per split (78–99%); half-width
  ~0.57 km everywhere.
- **E42** (external reference = GEBCO grid values at GEBCO-measured cells without any multibeam pixel of
  ours; 353,000 deep cells): product ridge 328 m inside the AOA, 1,361 m outside (bias −1,050 m), where the
  classical method is better than ridge (1,093 m). The product **1×1 MLP** is best in every group: 248 m
  inside, 859 m outside, 665 m beyond 100 km, 570 m on the shelf (classical 2,310 m).
- **Report wording:** "Against an external reference (GEBCO grid values at GEBCO-measured cells outside our
  compilation), ridge + 1×1 MLP reaches about 250 m RMSE inside the area of applicability; outside it all
  models degrade (1×1 859 m, classical 1,093 m, ridge 1,361 m), and ridge alone falls behind the classical
  method there."

### 7.33 Holdout RESULTS, seeds 10–14 (`results/holdout.json`)

Protocol `docs/holdout_protocol.md`, frozen at `c7344bc` (23 Nov, agreed by M and S) and run **once** at that commit on
M's machine (RTX 3060); result committed in `ced465e`. This is validation on pre-assigned splits of the same 70
tiles, not a new geographic holdout (37 of its 45 test tiles had been test tiles before).

| model | seeds 0–9 RMSE | holdout RMSE (mean ± std) | per seed 10–14 | MAE | bias | ±100 m |
|---|---|---|---|---|---|---|
| classical linear | 674 | 748 ± 46 | 761 692 750 815 723 | 536 | +95 | 15.4% |
| classical spline | 640 | 732 ± 42 | 756 676 719 788 720 | 522 | +94 | 17.0% |
| ridge | 328 | 380 ± 21 | 375 417 368 366 373 | 288 | −11 | 24.7% |
| ridge, geology only | 635 | 574 ± 97 | 622 461 627 481 678 | 444 | +70 | 12.8% |
| LightGBM | 370 | 390 ± 133 | 298 324 271 580 478 | 288 | +38 | 25.0% |
| LightGBM, geology only | 613 | 678 ± 137 | 574 609 614 913 680 | 533 | +101 | 13.3% |
| ridge + 1×1 MLP | 286 | 333 ± 52 | 290 319 337 298 420 | 248 | +18 | 27.3% |
| ridge + U-Net | 298 | 352 ± 49 | 320 324 337 341 437 | 260 | +14 | 26.1% |

Test cells per seed 10–14: 427593, 432905, 448757, 453232, 462157.

Claims (d = RMSE of the second model − RMSE of the first; positive = the claim holds):

| claim | role | mean d | per seed 10–14 | seeds | verdict | tile bootstrap, a − b [95%] |
|---|---|---|---|---|---|---|
| P1 ridge < classical | primary | +368 | +386 +275 +382 +449 +350 | 5/5 | **confirmed** | −370 [−504, −250] |
| P8 1×1 MLP < ridge | secondary | +47 | +84 +98 +32 +68 −46 | 4/5 | **not confirmed** (mean < std 58) | −43 [−88, −1] |
| P7a U-Net < 1×1 MLP | always reported | −19 | −30 −5 −1 −43 −17 | 0/5 | not confirmed | +19 [+2, +38] |
| P7b 1×1 MLP < U-Net | always reported | +19 | +30 +5 +1 +43 +17 | 5/5 | **confirmed** | −19 [−38, −2] |
| P5 spline < linear | additional | +16 | +4 +15 +31 +27 +4 | 5/5 | confirmed | −16 [−27, −6] |
| P6 ridge < ridge geology only | additional | +194 | +247 +43 +259 +115 +304 | 5/5 | confirmed | −201 [−289, −116] |
| P2 U-Net < ridge | additional | +28 | +55 +93 +31 +25 −64 | 4/5 | not confirmed | −24 [−65, +19] |
| P3 U-Net < LightGBM | additional | +38 | −22 −0 −66 +239 +41 | 2/5 | not confirmed | −55 [−116, +9] |
| P4 ridge < LightGBM | additional | +10 | −76 −93 −97 +214 +105 | 2/5 | not confirmed | −30 [−102, +47] |

- **Tile level** (45 distinct test tiles): the 1×1 MLP beats ridge on 26 tiles (median difference −12 m,
  cell-weighted −43 m); the U-Net beats ridge on 23 (−3 m, −24 m); the U-Net beats the 1×1 MLP on 16 (+10 m,
  +19 m).
- **8 tiles never tested in seeds 0–9** (descriptive, small n; pooled over cells): classical 728, spline 722,
  ridge 468, ridge geology 669, LightGBM 460, 1×1 MLP 438, U-Net 455 m.

**Reading.**
- The primary claim holds: ridge on gravity and geology beats the classical method in every assignment.
- All models except the geology-only ridge score worse than on seeds 0–9.
- The 1×1 MLP's gain over ridge is not confirmed. The bootstrap interval barely excludes 0, which does not change
  the verdict.
- Spatial context did not help: the 1×1 MLP beat the U-Net in 5/5. The per-seed gaps (1–43 m) are of the size of
  the training-seed spread (5–20 m, E30), and each network was trained once per seed.
- U-Net < LightGBM, supported on seeds 5–9, is not confirmed; LightGBM's spread is large (271–580 m).

### 7.34 E43 Error by water depth and terrain class, all five models (descriptive; 17 Dec)
Asked for in the progress-report feedback (§17). `python -m experiments.depth_terrain_breakdown` →
`results/depth_terrain_breakdown.json`; figure `figures/depth_terrain_column.png` (single column, report style).
- **No retraining:** predictions from `results/main_preds.npz` (classical linear, ridge, LightGBM) and
  `results/context_vs_pointwise_preds.npz` (ridge + 1×1 MLP, ridge + U-Net); the script checks that both files
  hold the same test cells per seed. Overall means reproduce the published numbers: 674.2 / 328.0 / 369.8 /
  286.3 / 297.8 m.
- Depth bins use the true multibeam depth; terrain classes are those of `src/terrain.py` (§7.11). A bin is
  scored in a seed only if it has ≥ 500 test cells.
- Values: test RMSE in m, **mean over seeds 0–9** (pooled-cell RMSE in the JSON as well).

| water depth | share of test cells | classical | ridge | LightGBM | ridge + MLP | ridge + U-Net |
|---|---|---|---|---|---|---|
| < 1 km | 2.7% | 1841 | 693 | 724 | **574** | 628 |
| 1–2 km | 6.1% | 1198 | 558 | 474 | **407** | 434 |
| 2–3 km | 12.6% | 725 | 387 | 391 | 377 | **357** |
| 3–4 km | 39.9% | 405 | 251 | 360 | **243** | 244 |
| 4–5 km | 27.7% | 510 | 297 | 288 | **234** | 252 |
| > 5 km | 11.0% | 820 | 317 | 377 | **239** | 266 |

| terrain class | share | classical | ridge | LightGBM | ridge + MLP | ridge + U-Net |
|---|---|---|---|---|---|---|
| seamount/ridge | 3.0% | 1148 | 539 | 520 | **399** | **399** |
| slope/canyon | 17.7% | 863 | 394 | 395 | **336** | 341 |
| abyssal plain (flat) | 32.8% | 477 | 245 | 336 | **227** | 243 |
| other | 46.5% | 661 | 329 | 367 | **293** | 305 |

**Reading:**
- The shallow margin (< 2 km) is the hardest part for every model: 2–3 times the error of the deep basin.
- The classical method fails at both ends (< 1 km and > 5 km), as in §7.14 for seed 0.
- LightGBM is better than ridge on the 1–2 km slope (474 vs 558 m) but clearly worse on the flat deep floor
  (336 vs 245 m).
- Ridge + MLP has the lowest mean RMSE in almost every bin, but it is the best model in every seed in no bin
  (at most 7/10), so by the project rule it is not "better" in any bin.
- **Table 1 of the progress report:** its Seamounts / Flat columns (539 / 399 / 399 and 245 / 227 / 243) are
  means over seeds, but the caption says "RMSE over all test cells of the ten seeds". Pooled values are
  573 / 403 / 401 and 250 / 234 / 248. Fix the caption (or the numbers) in the final report.

### 7.35 E44–E45 Remaining gaps from the feedback: PLAN (written 17 Dec, before any of them ran)
Both are **descriptive**: no claim gets a verdict, nothing here chooses a model, and the holdout seeds 10–14
are not opened. They close the two gaps left in §17.

**E44 ridge + 1×1 MLP in the far-region tests** (`experiments/far_region_mlp.py`):
- (a) **Latitude bands** (§7.16): same bands, roles and validation tiles as `experiments/leave_region_out.py`
  (seed = band index). Ridge + 1×1 MLP with the settings of E25, trained three times per band (training seeds
  k, k+100, k+200, as in E30), so the band numbers are no longer single runs. Ridge is recomputed and must
  reproduce the saved 419 / 338 / 522 m.
- (b) **Aegean transfer** (§7.18): transfer models trained on NW Africa seeds **0–4** (before: seed 0 only):
  ridge (all), LightGBM (all) and ridge + 1×1 MLP (the U-Net channel stack of the transfer experiment, so the
  network can be applied to the Aegean grid); in-region ridge + 1×1 MLP on Aegean seeds 0–4. Transfer from
  NW Africa seed 0 must reproduce the saved transfer ridge and LightGBM numbers.
- **Expectation:** the MLP keeps its gain over ridge on the bands (≈ 40 m); transfer stays poor for every
  model (the depth-level bias of §7.18 is in the ridge base, and the MLP corrects a residual learned in
  NW Africa); in-region MLP ≤ in-region ridge.

**E45 how small a seamount can the models see** (`experiments/seamount_width.py`):
- Features: the 365 seamounts/ridges of the shape census (E27, §7.23) with both flanks measured.
- For every feature whose peak lies in a test tile of seeds 0–9: true height = peak − shallower of the two
  flank bases (E27 rule); predicted height = prediction at the peak − the shallower prediction at the same two
  base positions. Height recovery = predicted / true height. Saved predictions only (no retraining): classical,
  ridge, LightGBM, ridge + MLP, ridge + U-Net. A feature–seed pair counts only if all three positions have a
  prediction.
- Width bins (half-height width): < 2, 2–4, 4–8, ≥ 8 km. Median recovery per bin and model, with the number of
  feature–seed pairs and distinct features.
- **Expectation:** recovery rises with width and stays low below ~5 km, since satellite gravity resolves about
  15 km wavelengths (half a wavelength ≈ 7 km); E23 found a third to a half of the relief on average.

### 7.36 E45 RESULTS: how small a seamount can the models see (`results/seamount_width.json`)
`python -m experiments.seamount_width`; saved predictions, seeds 0–9; no retraining.
- 369 census features (E27 had 365: the steepness rule, ≥ 3 slope values, is not needed here and is skipped).
  536 feature–seed pairs have a prediction at the peak and at both bases for every model.
- **Two metrics.** The planned one (height above the shallower base) turned out to be biased on a sloping
  margin: the up-slope base is shallow even without a seamount, so a model that follows only the regional
  slope gets a negative "recovery". After seeing this we added (post hoc) a detrended metric: height of the
  peak above the straight line between the two bases, for truth and predictions alike. The detrended one is
  the one to report; both are in the JSON.

Height recovery (predicted / true height), **detrended**, median [interquartile range] over feature–seed pairs:

| half-height width | pairs (features) | true height | classical | ridge | LightGBM | ridge + MLP | ridge + U-Net |
|---|---|---|---|---|---|---|---|
| < 2 km | 194 (95) | 268 m | 0.00 [−0.03, 0.04] | 0.00 [−0.05, 0.09] | 0.03 [−0.06, 0.10] | −0.01 [−0.08, 0.08] | −0.02 [−0.10, 0.07] |
| 2–4 km | 159 (94) | 365 m | 0.02 [−0.01, 0.09] | 0.03 [−0.03, 0.13] | 0.02 [−0.03, 0.12] | 0.04 [−0.06, 0.18] | 0.02 [−0.07, 0.18] |
| 4–8 km | 120 (68) | 389 m | 0.04 [−0.02, 0.11] | 0.09 [−0.01, 0.20] | 0.10 [0.00, 0.27] | 0.12 [−0.06, 0.35] | 0.14 [−0.04, 0.35] |
| ≥ 8 km | 63 (38) | 564 m | 0.21 [0.04, 0.41] | 0.33 [0.11, 0.58] | 0.41 [0.15, 0.73] | 0.45 [0.10, 0.80] | 0.50 [0.16, 0.82] |

(Planned metric, for the record: medians −0.18 to +0.03 below 8 km and 0.09–0.30 at ≥ 8 km; same ordering.)

**Reading (revised 17 Dec after the checks below; the first reading overstated a width effect):**
- **Width and height go together:** median true height 268 m below 2 km width, 564 m at ≥ 8 km. Feature–seed
  pairs also count some features more often than others. An external review pointed this out; we added two
  post-hoc checks (each feature counted once; matched heights), saved in the JSON.

Each feature once (median over its seeds, then over features), detrended recovery:

| group | features | classical | ridge | LightGBM | ridge + MLP | ridge + U-Net |
|---|---|---|---|---|---|---|
| width < 2 km | 95 | 0.00 | 0.00 | 0.03 | −0.01 | −0.02 |
| width 2–4 km | 94 | 0.02 | 0.02 | 0.02 | 0.02 | 0.02 |
| width 4–8 km | 68 | 0.04 | 0.10 | 0.09 | 0.09 | 0.15 |
| width ≥ 8 km | 38 | 0.12 | 0.22 | 0.32 | 0.41 | 0.35 |
| **height 150–450 m only:** width ≥ 8 km | 9 | 0.05 | 0.06 | 0.15 | 0.07 | 0.06 |
| height < 300 m (median width 1.9 km) | 106 | 0.00 | 0.00 | 0.02 | −0.02 | −0.05 |
| height 300–600 m (median width 3.8 km) | 137 | 0.02 | 0.02 | 0.04 | 0.01 | 0.02 |
| height ≥ 600 m (median width 5.3 km) | 52 | 0.06 | 0.19 | 0.18 | 0.31 | 0.31 |

- **At matched height (150–450 m) even the widest features are barely recovered** (0.05–0.15, only 9
  features). The higher recovery of wide features comes largely from their being taller. With these features
  the effects of width and height **cannot be separated**.
- **Safe statement:** every model recovers almost none of the height of surveyed features lower than about
  600 m or narrower than about 4 km (most of the 295 features); only the few tall and wide ones (≥ 600 m)
  are recovered in part, at most about a third of their height.
- Do **not** write "satellite gravity cannot see features narrower than 4 km": the result mixes the gravity
  resolution with the gridding, the models, the feature selection and the height of the features.
- Consistent with S3 (coherence near zero below about 12 km) and §7.15 (most RMSE sits at long wavelengths):
  small features are lost, but they carry little of the RMSE.

### 7.37 E44 RESULTS: ridge + 1×1 MLP in the far-region tests (`results/far_region_mlp.json`)
`python -m experiments.far_region_mlp` (run log `results/far_region_mlp.log`, not committed). Reproduction checks all passed:
band ridge 419 / 338 / 522 m, Aegean transfer ridge and LightGBM from NW Africa seed 0, and in-region ridge.

**(a) Latitude bands** (test RMSE, m; MLP = mean of three training seeds, range in brackets):

| model | south 8–16N | middle 16–24N | north 24–34N | 3-band mean |
|---|---|---|---|---|
| ridge | 419 | **338** | 522 | **427** |
| ridge + MLP (new) | 429 [418–435] | 436 [425–451] | 450 [429–479] | 438 |
| ridge + U-Net (§7.16, one run) | 422 | 425 | **436** | 428 |
| LightGBM (§7.16) | 500 | 485 | 518 | 501 |

- **The MLP's gain over ridge (−42 m on the main split) does not survive band extrapolation**: worse than
  ridge in the south (+10 m) and the middle (+98 m), better in the north (−72 m). The expectation (gain kept)
  was wrong.
- It behaves like the U-Net: both corrections help in the north and hurt in the middle band, where every
  correction adds a deep bias (MLP bias about −300 m there).
- Training-seed spread is 17–50 m per band, so the earlier single-run band numbers (§7.16) were not
  precise to better than a few tens of metres.

**(b) Aegean** (mean over the test cells of Aegean seeds 0–4; transfer models now from NW Africa seeds 0–4):

| model | NW seed 0 | 1 | 2 | 3 | 4 | mean | bias |
|---|---|---|---|---|---|---|---|
| transfer ridge | 1913 | 1676 | 1926 | 1494 | 1838 | 1769 | −1477 |
| transfer ridge + MLP | 2075 | 1780 | 1858 | 1595 | 2084 | 1879 | −1288 |
| transfer LightGBM | 731 | 742 | 801 | 831 | 712 | 763 | −339 |
| in-region ridge | | | | | | 520 | |
| in-region ridge + MLP | | | | | | 472 | |

- **Transfer stays poor for every model and every NW Africa seed**: the seed-0 numbers of §7.18 were not a
  lucky or unlucky draw (ridge 1494–1926 m, LightGBM 712–831 m over five training splits).
- The transferred MLP does not fix the depth-level bias of the ridge base; it is worse than transferred ridge
  in 4 of 5 NW seeds. LightGBM's better transfer is mostly the missing-age pattern (§7.22).
- **In the Aegean itself the MLP lowers ridge's error** (520 → 472 m, better in 4 of 5 Aegean seeds:
  332→363, 519→476, 562→543, 716→554, 470→423). The correction helps where it is trained, not elsewhere.
- Aegean seed 3: the age channel has no value on any training cell (as in the earlier in-region runs); ridge
  drops it and the network sees a constant channel.

**Message for the report:** the per-cell correction is a local improvement. Under true extrapolation
(a held-out latitude band or another sea) it does not beat ridge, and nothing we trained transfers well to
the Aegean without Aegean soundings.

### 7.38 E46–E47 Two promises from the progress report: PLAN (written 17 Dec, before either ran)
The progress report's conclusion promised to "measure the effect of each geological input separately" and to
"check whether the correction models depend on the same inputs". Block split seeds 0–9 (already examined:
follow-ups, not fresh confirmations); holdout seeds 10–14 not opened.

**E46 leave one geological input out** (`experiments/geology_loo.py`):
- Ridge and LightGBM with all 12 inputs vs the same without distance to coast, without sediment, and without
  age (one at a time). Same protocol as `src/tabular_models.py` (train/validation sampling, alpha 0.01,
  LGB_PARAMS, early stopping). The all-input runs must reproduce the saved per-seed numbers.
- Value of input X for model M = RMSE(without X) − RMSE(all), paired per seed.
- **Rule (project rule):** "X helps M" is confirmed if the value is > 0 in 10/10 seeds, supported if in
  ≥ 8/10 and mean > std, otherwise not confirmed. Six claims (3 inputs × 2 models).
- Why leave-one-out: the earlier ablation (§6.2, seeds 0–4) added the groups in a fixed order, so each gain
  depends on what was already in; here every input is removed from the full model.
- **Expectation:** sediment helps both models (confirmed); distance to coast helps both, less than sediment;
  age open (it is a location proxy for LightGBM, §7.2: removing it may even help LightGBM on held-out tiles).

**E47 which inputs the per-cell correction uses** (`experiments/correction_importance.py`):
- Ridge + 1×1 MLP retrained per seed with the E25 settings and training seed = split seed (must reproduce the
  saved test RMSE of `context_vs_pointwise.json` within a few metres; cuDNN is not bit-exact).
- Grouped permutation importance on 200,000 sampled validation cells (as E35): shuffle one input channel of
  the MLP (with its missing-value mask, if any) across the sampled cells, keep the ridge prediction fixed, and
  record the increase in RMSE of ridge + MLP. Groups: gravity, VGG, distance to coast, sediment, age.
- Compared with E35 (ridge and LightGBM importance), reading only the ranking: ridge's permutation numbers
  are inflated by collinearity (§7.28).
- The U-Net is not included: shuffling single cells breaks the spatial patterns it reads, so cell
  permutation does not measure the same thing for it.
- **Expectation (open):** the correction relies mostly on sediment and distance to coast, i.e. it refines the
  regional depth that ridge already takes from these inputs, more than on gravity.

### 7.39 E46 RESULTS: leave one geological input out (`results/geology_loo.json`, seeds 0–9)
`python -m experiments.geology_loo`. The all-input runs reproduce the saved per-seed numbers exactly
(max difference < 0.001 m).

| input removed | ridge RMSE | value for ridge | seeds | verdict | LightGBM RMSE | value for LightGBM | seeds | verdict |
|---|---|---|---|---|---|---|---|---|
| none (all 12 inputs) | 328.0 | | | | 369.8 | | | |
| distance to coast | 333.5 | +5.4 ± 15.0 | 8/10 | not confirmed | 399.7 | +29.9 ± 21.9 | 10/10 | **confirmed** |
| sediment | 469.2 | **+141.1 ± 50.6** | 10/10 | **confirmed** | 422.8 | +53.0 ± 52.7 | 9/10 | supported |
| age | 432.7 | +104.7 ± 71.1 | 8/10 | supported | 401.4 | +31.6 ± 38.0 | 7/10 | not confirmed |

(value = RMSE without the input − RMSE with all inputs; positive = the input helps.)

**Reading:**
- **Sediment thickness is the input that matters most** for ridge (+141 m, every seed) and helps LightGBM in
  9/10 seeds. This answers the progress report's open point "we cannot yet say which of them is responsible
  for the gain".
- **Distance to coast is almost redundant for ridge once sediment and age are in** (+5 m), although adding
  it first gave −150 m in §6.2: sediment and age carry most of the same regional information. LightGBM still
  uses it (+30 m, confirmed).
- **Age helps ridge** (+105 m, supported) but not reliably LightGBM (7/10), in line with §7.2: for the tree
  model age is partly a location proxy that does not always transfer to new tiles.
- The three values do not add up to the geology-only gap (E21) because the inputs overlap; they are not a
  decomposition of the gain (§7.28 wording rule).
- Expectations: sediment confirmed for ridge as expected but only supported for LightGBM; distance to coast
  was expected to help both and does not for ridge.

### 7.40 E47 RESULTS: which inputs the per-cell correction uses (`results/correction_importance.json`)
`python -m experiments.correction_importance`; seeds 0–9. The retrained ridge + 1×1 MLP reproduces the saved
E25 test RMSE exactly in every seed. Check of the per-cell evaluation: it agrees with the tiled prediction of
training to within 1.5–3.6 m per cell (mixed-precision rounding in the tiled pass), far below the effects
measured.

Permutation importance: increase in RMSE (m) on 200,000 validation cells when one input is shuffled, mean ±
std over seeds 0–9. For the MLP the ridge prediction is kept fixed, so this is what the **correction** uses.

| input | ridge + MLP (correction) | rank | LightGBM (E35) | rank | ridge (E35, inflated by collinearity) |
|---|---|---|---|---|---|
| sediment | **+157 ± 157** | 1 | +231 | 3 | +545 |
| age | +119 ± 76 | 2 | **+527** | 1 | +267 |
| distance to coast | +73 ± 51 | 3 | +110 | 4 | +35 |
| gravity | +59 ± 42 | 4 | +374 | 2 | +3260 |
| VGG | +34 ± 28 | 5 | +21 | 5 | +2722 |

**Reading:**
- **The correction relies mostly on the geological inputs** (sediment, then age and distance to coast), and
  less on gravity and VGG. It refines the regional depth that ridge takes from the same inputs, rather than
  adding local detail from gravity. This fits E45 (seamounts below ~4 km stay invisible after the correction)
  and E44 (the correction does not transfer: the geology–depth relation it learns is regional).
- Expectation (sediment and distance to coast ahead of gravity) mostly held: sediment first, but age second
  and distance to coast third.
- The spread between seeds is large (sediment +157 ± 157; seed 8 shows almost no importance for any input,
  and there the correction makes ridge slightly worse, 394 vs 382 m). The ranking is stable on average, not in every seed.
- Different from LightGBM, which leans most on age (a location proxy, §7.2) and on gravity.

### 7.41 E48, E49, E51, E53 Suggestions from an external review (17 Dec): PLAN (written before any of them ran)
An external review (ChatGPT, given `docs/project_overview_for_review.md`) proposed seven experiments, numbered
E48–E54 there. We keep its numbers. E50 (shared regional trend for all models), E52 (unconstrained split) and
E54 (spatially shifted sediment map) are **not run**: E50 needs cross-fitting and gives every model the weak
extrapolated trend inside held-out tiles (the oracle diagnostic of §7.1 already isolates the trend); E52 would
need ten new splits and is a defensible design choice; E54's question is answered more directly by E49.
All four below use seeds already examined (follow-ups, not fresh confirmations); holdout seeds 10–14 are not
opened. Project rule for claims: confirmed = every seed; supported = all but at most 2 of 10 (1 of 5) and
mean gain > std; otherwise not confirmed.

**E49 coordinates baseline: is geology just location?** (`experiments/coords_baseline.py`)
- Coordinates = raw lat, lon + sin/cos of local km coordinates at 2000, 1000, 400 and 200 km (the coarse and
  medium sets of E19; 18 columns (2 raw + 4 wavelengths × 2 axes × sin/cos; first written here as 10, corrected 17 Dec); the fine 50/20 km set is left out because it only memorises).
- Input sets: coordinates only; gravity + VGG (9); gravity + VGG + coordinates; gravity + VGG + geology (= all
  12); all 12 + coordinates; geology only. Ridge and LightGBM, protocol of `src/tabular_models.py`.
- Splits: block seeds 0–9, random seeds 0–4, the three latitude bands of §7.16.
- **C1 (block, seeds 0–9):** gravity + VGG + geology < gravity + VGG + coordinates, for ridge and for
  LightGBM separately ("geology carries information that location alone does not").
- **C2 (random, seeds 0–4):** coordinates-only LightGBM < coordinates-only LightGBM on the block split, by more
  than 2× (descriptive check of leakage; not a paired claim since the test cells differ).
- Expectation: C1 confirmed for ridge (coordinates cannot model a margin a linear model can use); for
  LightGBM open. Coordinates only: good on the random split, poor on blocks.

**E53 at which spatial scale does the MLP's gain over ridge sit?** (`experiments/gain_by_scale.py`)
- Saved test predictions of seeds 0–9 (ridge, ridge + MLP, ridge + U-Net, classical, LightGBM); no retraining.
- Block RMSE (truth and prediction both averaged over k × k cells, ≥ 25% covered, as §7.15) at about 0.5, 1,
  2, 5, 10, 15, 30 and 60 km; and the error split into a between-block part (block means) and a within-block
  part at 15 km. (Block means are not a sharp wavelength filter; first written as "long / short wavelengths".)
- **Question:** is the MLP's 42 m gain still there when everything shorter than 15–30 km is averaged out?
- Expectation (from E47): yes, most of the gain is in the block means (regional depth), not in the
  within-block detail.

**E51 few-shot adaptation in the Aegean** (`experiments/aegean_fewshot.py`)
- Aegean seeds 0–4 (test cells fixed per seed). n local soundings drawn at random from that seed's Aegean
  **training** cells: n = 10, 100, 1,000, 10,000, all; three draws per n (fewer if n = all).
- Methods: transfer ridge and transfer LightGBM from NW Africa seed 0 unchanged; transfer + bias correction
  (mean residual on the n cells); transfer + affine correction (least-squares a·pred + b on the n cells,
  n ≥ 100); transfer ridge + local ridge on its residual (n ≥ 100); ridge from scratch on the n cells
  (n ≥ 100); LightGBM from scratch (n ≥ 1,000, early stopping on Aegean validation cells).
- **Caveat stated in advance:** random cells are an optimistic, scattered sample (S4 showed that scattered
  soundings are worth far more than a track).
- **A1 (n = 100):** transfer ridge + bias correction < transfer ridge (expected confirmed, 5/5).
- **A2 (n = 100):** transfer ridge + bias correction < ridge from scratch on the same 100 cells (open).
- Descriptive: the n at which each method reaches the in-region ridge (520 m).

**E48 controlled spatial leakage** (`experiments/controlled_leakage.py`)
- Fixed test cells: five draws of isolated single labelled cells, chosen greedily at random with at least
  100 km between any two test cells (a few hundred cells per draw). For distance d in {0, 0.5, 1, 2, 4, 8, 16,
  32, 64} km, training = every other labelled cell at least d km from every test cell; validation = a random
  15% of those (for early stopping); training sampled to 600,000 cells as everywhere, so the training size is
  the same at every d.
- Models: classical (trend + k·g from the training cells), ridge, LightGBM (all 12 inputs). The MLP is left
  out (its patch training needs the grid split machinery; cost).
- Same test cells at every d, so the RMSE curves are paired. Reported: RMSE per d, mean ± std over draws.
- **Question:** at what distance does LightGBM's advantage over ridge disappear?
- Expectation: LightGBM best at d ≤ 1 km, crossing ridge somewhere between 2 and 16 km; the classical method
  rises steadily with d; ridge nearly flat.

### 7.42 E53 RESULTS: the MLP's gain is in the between-block (regional) error (`results/gain_by_scale.json`)
`python -m experiments.gain_by_scale`; saved predictions, seeds 0–9.

(a) Block RMSE (m; truth and prediction both averaged over the block; equal weight per block, so the 0.5 km
row is close to but not the same as the cell RMSE):

| block | classical | ridge | LightGBM | ridge + MLP | ridge + U-Net | ridge − MLP (seeds MLP better) |
|---|---|---|---|---|---|---|
| 1 km | 694 | 334 | 375 | 291 | 303 | +42.9 (8/10) |
| 5 km | 687 | 327 | 368 | 285 | 297 | +42.3 (8/10) |
| 15 km | 656 | 307 | 347 | 269 | 279 | +38.1 (8/10) |
| 30 km | 618 | 291 | 338 | 253 | 264 | +37.9 (7/10) |
| 60 km | 610 | 275 | 341 | 237 | 245 | +38.3 (7/10) |

(b) Error split at 15 km into the between-block error (block means) and the within-block rest, over the 92% of
test cells in covered blocks (total² = long² + short²):

| model | total | between-block | within-block |
|---|---|---|---|
| classical | 641 | 631 | 111 |
| ridge | 316 | 301 | 93 |
| LightGBM | 360 | 345 | 100 |
| ridge + MLP | 279 | 262 | 93 |
| ridge + U-Net | 289 | 273 | 93 |

At 30 km: ridge between 288 / within 115, MLP between 247 / within 114. Means over seeds of RMSE parts, so
total² = between² + within² holds per seed, not exactly for the means.

**Reading:**
- **All of the MLP's gain over ridge is in the between-block error**: −39 m in the block means at 15 km and
  −40 m at 30 km, **0 m** within blocks. The gain is the same size (38–43 m) whether we look at 1 km or 60 km
  blocks. The expectation held.
- Every model's error is dominated by the between-block part (ridge 301 of 316 m at 15 km). The within-block
  part is about 93 m for every learned model and 111 m for the classical method: no model improves detail
  inside 15 km blocks over another. (Block averaging is not a clean wavelength cut; read "regional" vs
  "local", not exact wavelengths.) Consistent with §7.15, S3, E45 and E47: the correction refines the regional
  depth, not seamounts.

### 7.43 E51 RESULTS: few-shot adaptation in the Aegean (`results/aegean_fewshot.json`)
`python -m experiments.aegean_fewshot`; Aegean seeds 0–4; n = local soundings drawn at random from the Aegean
training cells (3 draws; 1 for "all"). **Revised run (17 Dec), after an external review:** (i) LightGBM from
scratch now stops early on 20% of its own n cells, so every method uses exactly n Aegean labels (the first run
used extra Aegean validation cells); (ii) transfer models come from NW Africa seeds 0–4 and are averaged (first
run: seed 0 only, which turned out to be a favourable split for LightGBM + affine). First-run files are kept as
`results/aegean_fewshot_firstrun.*`. Test RMSE (m), mean over Aegean seeds:

| method | n = 0 | 10 | 100 | 1,000 | 10,000 | all |
|---|---|---|---|---|---|---|
| transfer ridge (5 NW splits; NW seed 0 alone: 1913) | 1769 | | | | | |
| transfer LightGBM | 763 | | | | | |
| transfer ridge + bias | | 1094 | 1129 | 1109 | 1104 | 1104 |
| transfer LightGBM + bias | | 694 | 684 | 674 | 674 | 674 |
| transfer ridge + affine | | | 563 | 546 | 545 | 545 |
| transfer LightGBM + affine | | | 587 | 579 | 578 | 577 |
| **transfer ridge + local residual ridge** | | | **542** | 508 | **495** | 498 |
| ridge from scratch | | | 562 | 524 | 519 | 520 |
| LightGBM from scratch | | | | 496 | 446 | **435** |

| claim (n = 100) | result | verdict |
|---|---|---|
| A1 transfer ridge + bias < transfer ridge | −640 m, 5/5 | **confirmed** |
| A2 transfer ridge + bias < ridge from scratch | +567 m **worse**, 0/5 | **not confirmed** |

Descriptive (not claims): transfer ridge + local residual ridge vs ridge from scratch, better in 4/5 seeds at
n = 100 (by 20 m on average), 3/5 at 1,000 and 10,000, 5/5 with all cells (mostly through one seed).
Transfer LightGBM + affine vs ridge from scratch at n = 100: better in 3/5 (seed 0 only: 506 m in the first run,
now 587 m over five NW splits), worse on average.

**Reading:**
- A constant shift removes only part of the transfer error (ridge 1769 → about 1110 m), and more soundings do
  not help it: **the transferred relation is wrong in scale too, not just in level.** An affine correction
  (scale + shift) brings ridge to about 550 m and LightGBM to about 580 m.
- **The best use of the NW Africa model is as a starting point for a local correction:** transfer ridge + a ridge
  fitted on its residual with 100 local soundings reaches 542 m, slightly better than ridge from scratch on
  the same 100 cells (562 m, 4/5 seeds) and close to ridge with all Aegean data (520 m). The gain is small
  (about 20 m), so the NW Africa model adds a little, not much.
- **About 100 local soundings make ridge usable** (542–562 m vs 520 m with all data). LightGBM needs more
  local data (496 m at 1,000, 435 m with all).
- The first run's reading "the NW Africa model adds nothing" was too strong, and its "LightGBM + affine ~500 m"
  depended on one NW split and on extra validation labels.
- **Random scattered cells are optimistic** (S4: one ship track is worth far less than the same number of
  scattered soundings).

### 7.44 E49 RESULTS: geology is not just location (`results/coords_baseline.json`)
`python -m experiments.coords_baseline`. Mean test RMSE (m), ridge / LightGBM; block = seeds 0–9, random =
seeds 0–4, band = the three latitude bands of §7.16 (one run each). The all-12 rows reproduce the saved numbers.

| inputs | block | random | band |
|---|---|---|---|
| coordinates only | 932 / 763 | 734 / **61** | 2511 / 1326 |
| gravity + VGG | 1030 / 912 | 984 / 341 | 1264 / 1142 |
| gravity + VGG + coordinates | 687 / 556 | 510 / 49 | 2115 / 1051 |
| **gravity + VGG + geology (all 12)** | **328 / 370** | 340 / 56 | **427 / 501** |
| all 12 + coordinates | 338 / 331 | 270 / 48 | 749 / 589 |
| geology only | 635 / 613 | 621 / 265 | 710 / 761 |

| claim | result | verdict |
|---|---|---|
| C1 ridge: geology beats coordinates (block) | +359 ± 143 m, 10/10 | **confirmed** |
| C1 LightGBM: geology beats coordinates (block) | +187 ± 158 m, 10/10 | **confirmed** |
| C2 coordinates-only LightGBM, block / random | 763 / 61 m = 12.6× | holds |

**Reading:**
- **Leakage made visible:** LightGBM with **nothing but coordinates** reaches 61 m on the random split, about
  as good as with all 12 physical inputs (56 m). On held-out tiles the same model has 763 m. A random split
  rewards knowing *where* a cell is, not *what* the seafloor is like.
- **Geology is not just location:** with gravity + VGG, adding the three geological inputs beats adding eighteen
  coordinate features in every seed, for both models (by 359 m for ridge and 187 m for LightGBM). On the bands
  the gap is even larger (ridge 427 vs 2115 m).
- **Coordinates on top of everything** help LightGBM on held-out tiles on average (370 → 331 m, but only 8/10
  and std 79 m, as the unstable coarse result of E19) and **hurt badly under band extrapolation** (ridge
  427 → 749 m, LightGBM 501 → 589 m; north band ridge 1315 m). Location features do not extrapolate.
- Ridge with coordinates only explodes on the bands (2511 m): a linear trend in latitude is extrapolated into
  an unseen band.

### 7.45 Holdout tiles never tested before (descriptive, 17 Dec; found by an external review)
Of the 45 holdout test tiles (seeds 10–14), 37 had been test tiles in seeds 0–9 and **8 had never been test
tiles** (W24N8, W24N12, W20N10, W20N20, W20N26, W18N14, W18N26, W12N32; all had been training tiles before).
Pooled RMSE over the holdout test cells (m), from `results/holdout_preds.npz`:

| model | 37 previously tested tiles (1.63 M cells) | **8 never-tested tiles (0.60 M cells)** |
|---|---|---|
| classical linear | 758 | 728 |
| ridge | 342 | **468** |
| LightGBM | 391 | **460** |
| ridge + MLP | 291 | **438** |
| ridge + U-Net | 311 | **455** |

- **Every learned model is clearly worse on the 8 never-tested tiles** (ridge +126 m, MLP +147 m); the
  classical method is not.
- The new tiles are not harder by depth: fewer shallow cells (6.1% vs 13.8% shallower than 2 km), same median
  depth (3650 vs 3680 m); slightly thicker sediment (median 1994 vs 1652 m).
- Possible reasons, not separated: (i) our design choices (features, models, settings) were tuned, implicitly,
  on the tiles we kept looking at; (ii) these 8 tiles differ in ways the depth rule does not catch. With only 8
  tiles this is a warning, not a result. The ordering of the learned models is the same (MLP best, then U-Net,
  LightGBM, ridge — here ridge is last).
- **For the report:** state that the holdout is not a new geographic test (37 of 45 tiles seen as test before),
  and report the 8 never-tested tiles separately. Errors of about 440–470 m are a fairer expectation for truly
  new tiles in this region than 286–328 m.

### 7.46 E55 VGG gain by seamount shape (hypothesis 2 of the proposal): PLAN (written 17 Dec, before running)
The proposal's second hypothesis: "adding the vertical gravity gradient will help most over small, steep
features like seamounts and ridges". E14 and E23 tested VGG on all elevated cells; E27 measured shapes but the
full follow-up was not run (§7.23, 22 Nov: groups too thin). An external review (17 Dec) asked for the direct
test. It is run now as an **exploratory** follow-up on examined seeds 0–9; the thin-group problem remains.

- **Features:** the E27 census (365 seamounts/ridges with both flanks surveyed, same rules), with E27's groups:
  narrow / wide and steep / less steep split at E27's medians (3.35 km width, 9.03° steepness).
- **Models, with and without VGG** (`vgg`, `vgg_s20` removed; for the MLP the VGG channel removed and the
  ridge base without VGG): LightGBM (primary, as in H3), ridge, ridge + 1×1 MLP. With-VGG predictions are the
  saved ones (`main_preds.npz`, `context_vs_pointwise_preds.npz`); without-VGG models are trained with the same
  protocol and seeds.
- **Metric:** the E45 detrended height recovery per feature–seed pair (peak and both bases must be test cells
  with predictions). VGG gain of a pair = recovery with VGG − recovery without VGG.
- **V1 (LightGBM, primary):** per seed, the mean VGG gain over narrow–steep features is larger than over
  wide–less-steep features. Only seeds with ≥ 3 features in both groups count; confirmed if it holds in all of
  them, supported if in all but at most 2 and the mean difference > its std; otherwise not confirmed.
  The same comparison for ridge and the MLP is secondary.
- **Descriptive:** median VGG gain per group and model; share of pairs where VGG helps; the same at matched
  height (detrended true height 150–450 m), because width and height go together (§7.36).
- **Expectation:** V1 not confirmed, and if anything the opposite: E45 showed that features lower than about
  600 m or narrower than about 4 km are not recovered at all, and VGG comes from the same altimetry, so it
  should not help them; any VGG gain should appear on the larger, taller features.

### 7.47 E55 RESULTS: VGG does not help small, steep features (`results/vgg_by_shape.json`)
`python -m experiments.vgg_by_shape`; census reproduces E27 exactly (365 features); 526 feature–seed pairs
with predictions for all six models (seed 8 only 24 pairs). Median VGG gain in detrended height recovery
(recovery with VGG − without; 0.01 = 1% of the feature's height), share of pairs where VGG helps:

| group (E27) | pairs (features) | median height | LightGBM | ridge | ridge + MLP |
|---|---|---|---|---|---|
| narrow–steep | 201 (100) | 366 m | +0.015 (60%) | −0.019 (38%) | −0.009 (43%) |
| wide–steep | 92 (45) | 655 m | +0.022 (59%) | −0.038 (30%) | +0.035 (57%) |
| narrow–less steep | 106 (61) | 218 m | −0.021 (44%) | −0.019 (44%) | −0.037 (40%) |
| wide–less steep | 127 (85) | 357 m | +0.012 (56%) | −0.041 (24%) | −0.009 (46%) |

| claim | seeds used | mean difference | holds in | verdict |
|---|---|---|---|---|
| V1 LightGBM (primary): gain narrow–steep > wide–less steep | 10 | +0.006 | 5/10 | **not confirmed** |
| V1 ridge | 10 | +0.036 | 8/10 | not confirmed (mean < std) |
| V1 ridge + MLP | 10 | +0.010 | 5/10 | not confirmed |

Matched height (150–450 m), median gain: narrow LightGBM +0.006 / ridge −0.023 / MLP −0.020; wide +0.004 /
−0.042 / −0.016.

**Reading:**
- **Hypothesis 2 is not supported:** VGG does not help small, steep features more than others. For the primary
  model the narrow–steep advantage holds in only 5 of 10 seeds.
- **VGG's effect on feature heights is tiny everywhere** (a few per cent of the height, ±0.04 at most), small
  next to how little height is recovered at all (E45). For LightGBM it helps slightly in three groups (56–60%
  of pairs), as in E23; for ridge it slightly hurts in every group, as in E23 (ridge 187 → 198 m relief RMSE).
- The expectation held: VGG, derived from the same altimetry as gravity, cannot restore features that the
  models do not resolve, and no shape group stands out.
- Exploratory, on examined seeds; groups are thin in some seeds (seed 8: 24 pairs).
- **Report wording:** "We tested whether the vertical gravity gradient helps most over small, steep features.
  It does not: its effect on the recovered height of seamounts is small for every shape and model, and it does
  not depend on width or steepness."

### 7.48 E48 RESULTS: controlled spatial leakage (`results/controlled_leakage.json`)
`python -m experiments.controlled_leakage`. Deviations from the plan (§7.41), decided before any result: 8 draws
(not 5) and a training sample equal to the smallest pool over d within each draw (382,631–508,074 cells, not
600,000), so only the distance changes. 156–166 isolated test cells per draw (1,273 in total), at least 100 km
apart. **Distances are great-circle (chord on a sphere).** A first run used lon·cos(lat) of each point as x,
which adds a spurious east–west distance of up to ~15% between points at different latitudes (pointed out by an
external review); it was discarded (kept as `results/controlled_leakage_firstrun_flatxy.*`; its numbers differ
by at most 6 m). Test RMSE (m), mean ± std over the 8 draws; same test cells at every d:

| training cells removed within d of each test cell | classical | ridge | LightGBM | LightGBM − ridge (draws) |
|---|---|---|---|---|
| 0 km | 1206 | 386 | **80** | −306 (8/8) |
| 1 km | 1205 | 386 | 86 | −300 (8/8) |
| 4 km | 1207 | 386 | 115 | −271 (8/8) |
| 8 km | 1213 | 387 | 143 | −244 (8/8) |
| 16 km | 1233 | 388 | 189 | −199 (8/8) |
| 32 km | 1261 | 389 | 243 | −146 (8/8) |
| 64 km | 1303 | 399 | 353 | −46 (8/8) |

**Reading:**
- **LightGBM's error grows steadily as nearby training data are removed** (80 → 353 m); ridge hardly changes
  (386 → 399 m). This is the leakage mechanism measured directly, with the same test cells and the same
  training size at every distance.
- **The expectation was wrong:** LightGBM stays better than ridge up to 64 km (by 46 m there; the gap shrinks
  faster at larger distances, 100 m between 32 and 64 km, and would likely close beyond 64 km). On the block split ridge is better
  (328 vs 370 m). The difference: here every test cell is still **surrounded** by training data beyond d
  (interpolation), while a held-out 220 km tile removes everything on one or more sides (extrapolation). So it
  is not only the distance to the nearest training cell that matters, but also whether the test area is
  enclosed by training data.
- Absolute values are not comparable with the main tables: test cells are spread evenly over the surveyed
  area, which over-represents shallow water (10% of cells shallower than 1 km vs 3% of all labelled cells);
  the classical method's 1,200 m comes from these margin cells (its trend is smoothed at 160 km).
- The MLP was not run (as planned).

### 7.49 E56 LightGBM tuning on validation: PLAN (written 18 Dec, before running)
**Why:** an external review of the final report: the networks (E33) and the ridge penalty were checked on
validation data, LightGBM never was, so the ridge vs LightGBM comparison may be unfair to LightGBM.
**Design** (`experiments/lgbm_tuning.py`): the E5 setup (600k training cells, early stopping on the same 200k
validation sample, at most 3,000 trees; 6,000 for the lower learning rate). One factor at a time around the
defaults: num_leaves 31 / 127; min_child_samples 50 / 1000; learning_rate 0.02 / 0.1; colsample_bytree
0.5 / 1.0. Selection by mean RMSE on ALL validation cells of seeds 0-4 (no test cells). If any value beats the
default, one extra run combines the best value of each improving factor.
**Then:** the selected setting (if not the default) is run on the TEST cells of seeds 0-9 and compared with
ridge per seed (rule of §3.2). The holdout seeds 10-14 are not used again (they were evaluated once).
**Expectation:** validation changes of a few percent; LightGBM still not better than ridge on held-out tiles
in every seed; the random-split result is not rerun (the 56 m already uses the defaults).

### 7.50 E57 Aegean few-shot with clustered, track-like samples: PLAN (written 18 Dec, before running)
**Why:** the same review: E51 draws the n local measurements at random over the whole sea, a survey would
collect them along a few ship tracks.
**Design** (`experiments/aegean_fewshot_tracks.py`): E51 unchanged except the sampling. The n cells come in
segments of 50 neighbouring labelled training cells: a random training cell starts each segment and its 49
nearest training cells (grid distance) join it, so n = 100 is two short surveys, 1,000 twenty, 10,000 two
hundred. Aegean seeds 0-4, three draws per n, transfer models from NW Africa seeds 0-4 as in E51. Methods as
in E51: transfer ridge + bias / + affine / + local residual ridge (alpha 1), ridge from scratch (alpha 0.01),
LightGBM from scratch (n >= 1000).
**Expectation:** clustered samples are worse than scattered ones at the same n, most for ridge from scratch
(it can extrapolate badly from two patches); transfer + local correction degrades less, because the
transferred model already covers the whole sea.

### 7.51 E56 RESULTS: tuned LightGBM is still not better than ridge (`results/lgbm_tuning.json`)
- Validation RMSE, mean of seeds 0-4: default 418.5 m; colsample 0.5 400.7; min_child 1000 414.4;
  learning rate 0.02 415.3; num_leaves 31 417.6; learning rate 0.1 418.5; min_child 50 420.3; num_leaves 127
  421.9; colsample 1.0 422.2. The four improving values combined: 396.4 m (selected; -5% vs default).
- Test RMSE, seeds 0-9 (np.std, ddof 0): default 369.8 +/- 38.4, tuned 347.5 +/- 44.5, ridge 328.0 +/- 60.2 m.
  Tuned beats default in 10/10 seeds; tuned beats ridge in 2/10 seeds (seeds 3 and 6), mean -19.5 m.
- **Meaning:** tuning lowers the LightGBM error by about 22 m, but the ridge vs LightGBM conclusion is
  unchanged (not better by the rule of §3.2). As expected in the plan. The holdout seeds were not used.

### 7.52 E57 RESULTS: clustered local samples need about ten times more (`results/aegean_fewshot_tracks.json`)
Test RMSE (m), mean of Aegean seeds 0-4 (three draws each); segments of 50 neighbouring cells; scattered E51 in
brackets:

| method | n = 100 (2 surveys) | 1,000 (20) | 10,000 (200) |
|---|---|---|---|
| transfer ridge + bias | 1296 (1129) | 1133 (1109) | 1122 (1104) |
| transfer ridge + affine | 1217 (563) | 576 (546) | 552 (545) |
| transfer ridge + local residual ridge | 2718 (542) | 752 (508) | 503 (495) |
| ridge from scratch | 11756 (562) | 851 (524) | 527 (519) |
| LightGBM from scratch | - | 571 (496) | 524 (446) |

- n = 100 from two patches fails for every method (best 1,217 m). Ridge from scratch extrapolates wildly in
  some seeds (39,862 m in seed 2); per-seed values are in the json.
- n = 1,000 from 20 patches: transfer + affine 576 m and LightGBM 571 m, against 851 m for ridge from scratch
  and 752 m for transfer + local residual. The transferred model helps most when local data are clustered.
- n = 10,000: all methods close to their scattered values and to the 520 m of ridge on all Aegean data.
- **Meaning:** the E51 statement "about 100 local measurements are enough" holds only for scattered samples.
  Report: about ten times as many are needed from a few short surveys. Expectation of the plan (clustered is
  worse, transfer degrades less) holds, but the size of the effect at n = 100 is larger than expected.

### 7.53 E58 Training size of ridge and LightGBM: PLAN (written 18 Dec, before running)
- **Why:** a reviewer noted that ridge and LightGBM are trained on a 600,000-cell sample, while the MLP and
  U-Net draw patches from all training cells. Part of the network gain could come from seeing more labels.
- **Design** (`experiments/full_train_size.py`): seeds 0-9, test cells only (holdout seeds 10-14 not used).
  Ridge (lambda 0.01) and LightGBM (default LGB_PARAMS, early stopping on the usual 200k validation sample)
  trained once on the usual 600k sample (same draw as src.tabular_models) and once on ALL training cells.
- **Reading:** per-seed difference (all minus 600k), mean +/- std, number of seeds with lower RMSE. If ridge on
  all cells moves by less than about 10 m, the 600k cap does not explain the MLP gain over ridge (42 m). For
  LightGBM, any change is reported as it is; no model choice in the report depends on it.
- **Expectation:** ridge practically unchanged (13 coefficients, almost no penalty); LightGBM a few tens of
  metres either way.

### 7.54 E58 RESULTS: the 600k sample does not explain the network gain (`results/full_train_size.json`)
Test RMSE (m), seeds 0-9, 1.88-1.96 M training cells per seed:

| model | 600k sample | all training cells | all - 600k | lower with all |
|---|---|---|---|---|
| ridge | 328.0 +/- 60.2 | 328.0 +/- 60.2 | +0.0 +/- 0.4 | 6/10 |
| LightGBM | 369.8 +/- 38.4 | 365.4 +/- 39.8 | -4.4 +/- 8.1 | 8/10 |

- The 600k values reproduce the main table exactly. Ridge does not change; LightGBM gains 4 m on average
  (not supported: mean < std). The MLP gain over ridge (42 m) is not explained by the training size.
- Report: one sentence in 4.2 next to the correction models.

### 7.55 E59 Is sediment a proxy for regional depth? PLAN (written 18 Dec, before running)
- **Why:** a reviewer noted that the location control uses wavelengths >= 200 km, so it cannot tell whether
  sediment carries physical information or only a smooth regional depth map. Suggested ablation: give the
  regional depth map T of the classical method as an input.
- **T as an input** (`experiments/regional_trend_input.py`): T is the sounding trend of src.linear_baseline,
  built from training cells only. For validation and test cells it is exactly the T of the classical method.
  For training cells it is cross-fitted: for each training tile, T is rebuilt without the training cells of that
  tile and within 16 km of it, so training cells see an extrapolated T as test cells do (an in-sample T would
  be far more accurate on training cells than on test cells).
- **Input sets** (ridge lambda 0.01 and default LightGBM, 600k sample, seeds 0-9, test cells):
  all 12 inputs; all without sediment; all + T; all without sediment + T; gravity and gradient (9) + T.
  Also a constant baseline: the mean training depth.
- **Reading:** if adding T removes most of the sediment gain (all - sed + T close to all + T), sediment acts
  mainly as a regional depth proxy and the report should say "regional depth information" rather than
  "geological information". If sediment still helps by much with T present, it carries more than T.
  "gravity + T" against "all inputs" shows whether T can replace the three geological inputs.
- **Expectation:** T helps a little (it extrapolates over 220 km, the classical method reaches only 674 m);
  sediment still helps with T present.

### 7.56 E59 RESULTS: sediment is not just a regional depth map (`results/regional_trend_input.json`)
Test RMSE (m), seeds 0-9, mean +/- std:

| inputs | ridge | LightGBM |
|---|---|---|
| all 12 | 328.0 +/- 60.2 | 369.8 +/- 38.4 |
| all without sediment | 469.2 +/- 85.5 | 422.8 +/- 53.0 |
| all + T | 320.2 +/- 53.4 | 342.6 +/- 33.7 |
| all without sediment + T | 454.3 +/- 82.2 | 389.8 +/- 35.5 |
| gravity and gradient + T | 649.7 +/- 131.5 | 642.9 +/- 84.3 |

Constant mean training depth: 1096.6 +/- 94.8 m. T alone (classical trend without gravity): 708.7 m.
- Sediment gain without T: ridge +141 m (10/10), LightGBM +53 m (9/10). With T: ridge +134 m (10/10),
  LightGBM +47 m (9/10). T removes almost none of the sediment gain.
- T adds little to all inputs: ridge 8 m (7/10, mean < std), LightGBM 27 m (8/10, mean < std).
- Gravity + T (650 m) is far worse than all inputs (328 m) in 10/10 seeds: T cannot replace geology.
- **Meaning:** as expected, sediment carries more than the regional depth map available in held-out tiles.
  The claim "geological inputs carry information beyond location" stands and now also holds against T.
- Report: one sentence in 4.2 after the sediment paragraph, plus the mean-depth baseline.

### 7.57 E48b Classical method in the controlled distance test without subsampling: PLAN (18 Dec, before running)
- **Why:** a reviewer noticed that the classical method in Figure 4 (1,206 m at d = 0) is worse than predicting
  the mean depth. Diagnosis (18 Dec, draw 0, d = 0, 166 test cells): with all other labelled cells as training
  data the classical method reaches 589 m (the random-split model on the same cells 606 m); with the E48
  training sample of 382,631 cells (13% of the labelled cells) it reaches 1,351 m. The sounding trend needs a
  smoothed count of at least 5 training cells (MIN_WEIGHT) before it uses the 30 km filter; along thin tracks
  the 13% sample falls below it and the trend falls back to 60-240 km filters, which fail on the margin. Ridge and
  LightGBM have no such threshold, so their E48 curves stand.
- **Design** (`experiments/controlled_leakage_classical.py`): the same 8 draws, test cells, d values and
  validation draws as E48; the classical method uses ALL training cells of the pool at each d (no subsample,
  as in every other experiment of the classical method). The equal-size rule of E48 is dropped for this model
  only; the pool shrinks with d by at most a few percent.
- **Use:** replaces the classical curve of Figure 4; ridge and LightGBM curves unchanged.

### 7.58 E60 Ridge + LightGBM on the ridge residual: PLAN (18 Dec, before running)
- **Why:** a reviewer noted that the networks learn the ridge residual while LightGBM predicts depth directly.
- **Design** (`experiments/ridge_lgbm_residual.py`): seeds 0-9, test cells, the usual 600k sample. Ridge
  (lambda 0.01) as in the main table; LightGBM (default LGB_PARAMS) fitted to depth minus ridge prediction on the
  training sample, early stopping on the residual of the 200k validation sample; prediction = ridge + LightGBM.
- **Reading:** paired difference to ridge and to ridge + MLP (per-seed values from
  results/context_vs_pointwise.json), with the usual rules. If ridge + LightGBM matches ridge + MLP, the gain
  comes from the residual setup, not from the network.

### 7.59 E48b RESULTS: the classical curve of Figure 4 was a sampling artefact (`results/controlled_leakage_classical.json`)
Classical method with all training cells of the pool, mean +/- std over 8 draws (same test cells as E48):

| d (km) | 0 | 0.5 | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|---|---|
| RMSE (m) | 530 | 530 | 530 | 533 | 538 | 550 | 574 | 661 | 1303 |
| training cells (M) | 2.53 | 2.53 | 2.53 | 2.53 | 2.51 | 2.45 | 2.29 | 1.82 | 0.43 |

- E48 (13% sample) gave 1,206 m at d = 0; with all cells the classical method reaches 530 m, close to the
  random-split model on such isolated cells (606 m in the draw-0 check). The remaining gap to Figure 3 (about
  240 m) is the over-representation of shallow margin cells (11% shallower than 1 km vs 3%).
- **Deviation from the plan:** the plan said the pool shrinks by "at most a few percent"; this is wrong at 64 km,
  where only 0.43 M cells (17%) remain and the trend again falls back to wide filters (1,303 m). The 64 km point
  is therefore not shown for the classical method; 0-32 km is shown, where at least 1.8 M cells remain.
- The classical error grows with d (530 -> 661 m by 32 km): it also uses nearby measurements, as stated in 4.1.
- Figure 4: classical curve replaced (0-32 km), ridge and LightGBM unchanged; caption states the difference.

### 7.60 E60 RESULTS: ridge + LightGBM on the ridge residual (`results/ridge_lgbm_residual.json`)
Test RMSE (m), seeds 0-9: ridge 328.0 +/- 60.2; ridge + LightGBM 312.0 +/- 62.7; ridge + MLP 286.3 +/- 47.5.
- Ridge + LightGBM better than ridge in 9/10 seeds, mean 16 m (mean < std 24: not supported).
- Ridge + MLP better than ridge + LightGBM in 7/10 seeds, mean 26 m (mean < std 37: not supported).
- **Meaning:** the two-stage setup gives part of the gain (16 of 42 m); the MLP adds more on average, but not
  reliably by our rules. Report: one sentence in 4.2.

### 7.61 E61 Published map on our test cells: PLAN (18 Dec, before running)
- **Why:** a reviewer asked for a comparison with a published depth map, noting that such maps include the
  same ship data.
- **Design** (`experiments/published_map.py`): GEBCO_2026 (already resampled to our grid, never an input) on
  the test cells of seeds 0-9: RMSE on all test cells, and on the test cells that GEBCO's type grid marks as
  not directly measured (measured fraction 0). On the same subset, ridge regression (600k sample, as in the
  main table) for reference. Descriptive only; no model choice depends on it.
- **Expectation:** GEBCO about 60 m on all test cells (it contains these surveys, section 3 of these notes) and
  about 100 m on the unmeasured subset; ridge far above both.

### 7.62 E61 RESULTS: GEBCO on our test cells (`results/published_map.json`)
Seeds 0-9, mean +/- std: GEBCO 61.2 +/- 13.5 m on all test cells; 79.8 +/- 22.4 m on the 29% of test cells that
GEBCO marks as not directly measured. Ridge on the same cells: 328.0 and 307.0 m.
- As expected: GEBCO is far better because it is built from these and nearby surveys (even its "unmeasured"
  cells lie next to our tracks). Not a fair comparison; reported for scale only, with that caveat.

### 7.63 E62 Extended error analysis: PLAN (18 Dec, descriptive, no retraining)
- **Why:** the user asked for a more detailed error analysis in the final report; a reviewer asked for MAE,
  bias and errors beyond RMSE.
- **Design** (`experiments/error_breakdown_extended.py`): saved test predictions of the five main models,
  seeds 0-9 (the files behind Table 1). Per model, mean over seeds: RMSE, MAE, bias (prediction minus
  measurement; negative = too deep), share within +/-100 m, 90th and 99th percentile of the absolute error.
  Bias by water depth bin. RMSE by sediment thickness and by gravity error (all five models; so far ridge only).
  Per tile (pooled over the seeds in which the tile is a test tile): spread of the tile RMSE and the share of
  the squared error held by the worst 10% of tiles. Distance to training data: from E34 (no new computation).
- **Expectation:** bias positive (too shallow) in deep water and negative (too deep) in shallow water for all
  models, i.e. predictions pulled towards the mean depth; a few margin tiles hold a large share of the error.

### 7.64 E62 RESULTS: extended error analysis (`results/error_breakdown_extended.json`)
Overall, mean over seeds 0-9 (bias = prediction - measurement; negative = too deep):

| model | RMSE | MAE | bias | within +/-100 m | P90 abs | P99 abs |
|---|---|---|---|---|---|---|
| classical | 674 | 482 | +8 | 20.9% | 1121 | 2073 |
| ridge | 328 | 248 | -4 | 27.2% | 528 | 1018 |
| LightGBM | 370 | 286 | -65 | 23.1% | 582 | 1056 |
| ridge + MLP | 286 | 217 | -19 | 31.3% | 458 | 865 |
| ridge + U-Net | 298 | 228 | -27 | 29.0% | 469 | 899 |

Bias by water depth (m): ridge -450 (<1 km), -164, -98, -25, +98, +209 (>5 km); MLP -354 ... +165;
LightGBM -574 ... +338; classical -1740 ... +703. Every model pulls depths towards the mean: shallow cells
too deep, deep cells too shallow. The MLP reduces the bias at both ends.
RMSE by sediment (<0.5, 0.5-1, 1-2, 2-4, >4 km; shares 4/24/31/17/24%): ridge 267/313/278/350/398,
MLP 171/250/234/284/381. RMSE by gravity error (<1, 1-2, 2-4, >4 mGal; 88/10/1/1%): ridge 311/403/441/483,
MLP 280/317/342/361.
Per tile (59 tiles, pooled over their test seeds): ridge median 296 m, P10-P90 159-629 m, max 1,243 m; the worst
10% of tiles hold 29% of its squared error (MLP: median 265, P10-P90 152-497, max 896, 20%).
- **Expectation held:** regression towards the mean at both ends; the error is concentrated in a few tiles.
- Report: replace Figure 5 by a six-panel figure (RMSE and bias by depth, terrain, sediment, gravity error,
  distance to training data from E34) and add a table of overall error measures.

## 8. Hypotheses: status for the report

| # | hypothesis | status | evidence |
|---|---|---|---|
| H1 | ML beats the classical method | **Yes, with covariates (also without sediment); no with gravity only** | Ridge −322, LightGBM −290 (5/5 seeds); sediment-free U-Net pipeline −257 (5/5); models with only gravity (± VGG) 887–1062 vs 653 |
| H2 | nonlinearity helps (same inputs) | **Depends on inputs** | LightGBM better with gravity-only inputs (A: −126, 5/5); worse with age (E: +30, 1/5). A CNN on top of ridge helps more than a tree model: −46 (with sediment, 3/5) and −66 (without sediment, 4/5). Controlled test (E24): a spline instead of the linear k in Baseline 1 lowers RMSE by 34.5 m, 10/10 (**confirmed**) |
| H3 | VGG gain is larger on seamounts/ridges (TPI ≥ 100 m) | **Not confirmed** (pre-registered, 10 seeds): right direction (LightGBM seamount +3.8% vs plain +2.7%, D > 0 in 8/10) but within the noise, §7.12. | VGG −32 m for LightGBM (5/5). The CNN with gravity + VGG alone adds nothing over ridge (+9, 3/5); with geology channels it does. Feature-scale metric (E23, §7.20): VGG lowers LightGBM's seamount relief RMSE by 5 m (9/10, **supported**) but raises ridge's; all models flatten seamounts (amplitude 0.24–0.62) |
| H4 | random split overestimates | **Depends on the model:** yes for models that can use neighbouring cells, no for ridge; the protocol changes the ranking | geographic RMSE was 2.3–6.5× the random-split RMSE for all models except ridge (340 vs 331 m) |

**Holdout (seeds 10–14, §7.33):** ridge beats the classical method in 5/5 (+368 m, confirmed); the 1×1 MLP beats
the U-Net in 5/5; neither network's gain over ridge is confirmed (4/5 each).

**CNN (proposal's "tabular vs CNN" ablation):**
- **E25 (§7.21): spatial context is not what makes the difference.** A per-cell (1×1) correction on top of
  ridge, with the same channels and training, reaches 286 m vs the U-Net's 298 m (U-Net better in 2/10;
  K1 not confirmed); neither beats ridge consistently.
- Spatial context alone (gravity + VGG patches) is not enough: U-Net direct 887 m ≈ LightGBM 904 m with
  the same inputs.
- Spatial context *plus* geology on top of ridge gives the lowest mean error:
  - with sediment: 285 m on seeds 0–4, 298 ± 30 m over all 10 seeds;
  - it beats LightGBM (confirmed-level: 9/10 seeds);
  - its gain over ridge did **not** replicate on fresh seeds 5–9 (C2 not confirmed; 6/10 pooled), with or
    without sediment.
- **[DISCLOSE]** The geology U-Net was designed after earlier test results; the sediment-free version was
  fixed before its own results.

## 9. Limitations and next steps (status 22 Nov; earlier "to do" items are done and moved to §7)
- **Done since this list was first written:** terrain classes fixed before results (§7.11–7.12); residual
  U-Net with geology channels (§7.6–7.8); error analysis by depth, sediment, distance and gravity error
  (§7.14); error maps (seed 0); resolution floor (§7.15).
- **Label noise:** 6 echosounder systems over 35 years. Weighting by validfrac (E32) gave no confirmed
  change; the effect of cruise or system is not quantified.
- **Error maps** exist for seed 0 only (one window; all test tiles in E36b).
- **Scope of the scores:** the main evaluation measures depth-balanced geographic assignments within NW
  Africa (mean within 150 m, shallow share within 2 points). Wider spatial separation is evaluated
  separately in E18 (latitude bands) and transfer between regions in E20 (Aegean).
- **Holdout used:** seeds 10–14 were run once on 23 Nov (§7.33). No unused assignment remains, so any model
  changed from now on has no untouched test.

## 10. Figures (seeds shown in each caption)
- [x] `figures/split_seed0.png`: frozen split with buffer (seed 0).
- [x] `figures/data_and_split_overview.png`: labelled cells + frozen tile split, seed 0 (`plot_explainers.py`).
- [x] `figures/buffer_16km_vs_32km.png`: the same zoom with both buffers, seed 0 (`plot_explainers.py`).
- [x] `figures/results_main_models.png`: Baseline 1 vs ridge vs LightGBM, seeds 0–4, paired.
- [x] `figures/results_error_vs_distance.png`: RMSE by distance to the nearest train cell, 3 models, seed 0.
- [x] `figures/results_ablation.png`: input ablation, seeds 0–4, with a footnote on the sediment caveat.
- [x] `figures/results_random_vs_block.png`: key figure for H4, seeds 0–4.
- [x] `figures/results_gebco_tid.png`: GEBCO error split by TID, seed-0 test cells.
- [x] `figures/results_error_maps.png`: true depth + error maps on seed-0 test tiles.
- [x] `figures/results_cnn_learning_curves.png`: U-Net train/validation RMSE per epoch, seeds 0–4, best
  epochs, no-skill reference lines.
- [x] `figures/results_error_by_bins.png`, `figures/results_resolution_floor.png`: see §7.14–7.15 for seeds.
- [x] `figures/results_vgg_profile.png`: one profile on a seed-0 test tile (illustration only, E23).

All result figures come from `plot_results.py`. It reads `results/*.json` and
`results/predictions_seed0_test.npz`, which are written by the experiment scripts. A rerun of all three
experiments reproduced every per-seed number exactly.

## 11. Reproduce
See the end of `results/checkpoint_2026-11-21.md`. Scripts:
- `download_external.py`
- `src/features.py`, `src/dataset.py`, `src/evaluate.py`
- `src/linear_baseline.py`, `src/tabular_models.py`, `src/ablation.py`, `src/split_comparison.py`

The tile-size experiment script was local only (not in the repo).

## 12. Literature facts checked against the papers (22 Nov 2026)
Each item was read in the paper itself, not taken from a summary. Safe to cite as stated.

- **Harper & Sandwell (2024), Earth and Space Science, doi:10.1029/2023EA003199.**
  - Random train/test partitions at data resolution make the sets dependent, so "model misfit results will
    be too optimistic". This supports our H4 framing.
  - They partition with geographic bins of **30 arc-min (~50 km at the equator)**, chosen at random for
    training/validation/test.
  - They add that "it is important not to tune the bin size by model loss performance", which supports our
    frozen-split rule. Our 2° tiles + 16 km buffer are our own choice for a regional study.
  - Their RMSE improved **from 165 to 138 m** (16%), confirming the number quoted in the proposal.
  - Adding **crustal age, paleo-spreading rate and sediment thickness** (Seton et al. 2020; Whittaker et al.
    grid) did **not** improve their global model; loss was worse.
    - Our NW Africa result is the opposite: sediment gives a large gain (E6, E12).
    - Possible reasons: a regional passive margin vs a global model, and our block evaluation far from
      soundings.
- **Smith & Sandwell (1994), JGR Solid Earth, doi:10.1029/94JB00988.**
  - Bathymetry and gravity "may show linear correlation in a band of wavelengths 15–160 km, **if sediment
    cover is thin and seafloor relief is moderate**".
  - This is the basis of our band-pass choice, and a physical reason why errors are largest on the
    thick-sediment continental slope and rise (E16).
- **Zhou et al. (2026), JGR Machine Learning and Computation, doi:10.1029/2026JH001392.**
  - Transformer U-Net on SWOT-derived gravity products.
  - Independent ship-cell test cells are held **≥ 4 km from any training cell, with 10 and 20 km
    distance-split checks**. This supports reporting a buffer sensitivity check (E22).
- **Gevorgian et al., "Global Distribution and Morphology of Small Seamounts"** (Zenodo record 7718512).
  - The VGG was used to update the global seamount catalogue: 19,325 new seamounts.
  - 739 well-surveyed seamounts (heights 421–2500 m) were used to estimate their typical morphology.
  - This supports E23 (VGG and seamount heights).

## 13. External review of the progress-report drafts (22 Nov): what we changed
Each point was checked against the result files and code before anything was changed. This is a revision
record, not evidence for the scientific results.
- **GDH1 arithmetic.** "46–194 Ma → 5501–5640 m" mixed two populations. Whole area 46–194 Ma (GDH1
  4963–5640 m); labelled cells 90–194 Ma (5451–5640 m). The rejection rests on validation RMSE (711 vs
  666 m); flatness is a likely reason, not a proof. Fixed in §7.2, E3, `src/linear_baseline.py`, related
  work.
- **Headline table** now separates seeds 0–4 (development) from 5–9 (after the design was fixed). The
  U-Net's advantage over ridge is "not confirmed" (3/5 in both groups; −46 → −14 m), not "comparable".
- **Hypothesis numbering** mapped to the submitted proposal (its H1 was split into H1 + H2 in the revised
  proposal, `3d513e1`, before the split was frozen and before any model ran).
- **H3 wording:** "the VGG gain is larger on the seamount/ridge class" with numbers; the class is TPI ≥
  100 m (locally elevated cells), not verified seamounts.
- **GEBCO:** TID gives the source type, not the cruise, so overlap is likely, not proven. Populations
  for each number made explicit (60.3 m all labelled; 76.5 / 58.6 / 101.7 m seed-0 test all / direct /
  other). GEBCO depths are never inputs, but its land mask gives distance to coast.
- **Random vs block** is a difference between two protocols (blocks and buffer change together).
- **Verdict rules** unified (confirmed / supported / not confirmed) in the report drafts; the proposal's
  "every seed and > spread" is the strictest form.
- **Disclosure** of post-hoc choices moved from these notes into the data/split section of the report.
- **Citations checked in the source:** Harper & Sandwell 2024 (ESS 11(3), e2023EA003199; 50 million
  soundings; 165 → 138 m), Annan & Wan 2022 (Surv. Geophys. 43, 1541–1561; error SD 123.93 m CNN vs
  151.60 m conventionally derived models), Stein & Stein 1992 (Nature 359, 123–129). Divins (2003) full
  citation still to check.

### Second review (22 Nov): what we changed
Each point was checked against the code and result files before changing anything.
- **E17 wording:** 60²/328² ≈ 3% is no longer read as a share of the error; the direct evidence is ridge's
  307 m on 15 km block means. Block coverage (≥ 25%) and equal block weights stated (§7.15).
- **E18:** per-band table added; the equal means (427 vs 428 m) hide a reversal between bands (§7.16).
- **E20:** same test cells, survey-only labels, missing-value rates and handling stated (§7.18).
- **E14 classes:** the reported numbers come from the rule in §7.11 (plain = slope < 0.5°, roughness <
  15 m, |TPI| < 30 m; "other" excluded). A chat summary that said "the rest is plain" was wrong; the
  documents were right. Rule copied into the experiment log.
- **E23 amplitude:** formula and meaning stated (least-squares slope of predicted on true relief; 1 = right
  height).
- **Stages:** E14, E15, E21–E24 marked as follow-ups on seeds 0–9; a dated holdout protocol drafted
  (`docs/holdout_protocol.md`), to be frozen before seeds 10–14 are used.
- **E5 "48%":** now "48% of split-gain importance", not a share of the RMSE gain. E5/E6 LightGBM gap
  (363 vs 361 m) explained: column order + column subsampling.
- **Decision rules** labelled as the project's own rules; 10 assignments of the same 70 tiles are not 10
  independent validations.
- **MAE, bias, ±100 m** added for the main models (introduction).

## 14. Planned structure of the results section (suggested by the second review)
1. Same inputs, nonlinear vs linear: E24 (spline classical method), then E5 / H2.
2. Which information lowers the error: E6 (ablation) and E21 (geology only).
3. Is the model ranking robust to the evaluation design: E7 (random vs block) and E22 (32 km buffer).
4. Does the gain hold on unseen assignments and larger gaps: E13 (seeds 5–9) and E18 (per-band table).
5. VGG (H3): E14 and E23 together.
6. Transfer to the Aegean (E20) as a separate result.
7. Main table with RMSE, MAE, bias and ±100 m for the main models; seeds 0–4, 5–9 and (once) 10–14 in
   separate columns.

### Third review (22 Nov): which claim changed after which check
- "Transfer of ridge/U-Net fails completely" → "weak": per seed they beat the uninformed NW Africa
  constant in 3/5 and 2/5 seeds and the Aegean-mean constant in 0/5 (E20 per-seed table).
- "Transfer LightGBM works only via the missing-age proxy / not physics" → "strong candidate explanation":
  age and sediment change together between the 731 m and 1377 m runs; no age-only run exists; the
  gravity + VGG + coast LightGBM beats the uninformed constant in 5/5.
- "6.5× better" → "LightGBM's geographic RMSE was 6.5× its random-split RMSE" (README, TODO, notes,
  introduction).
- Scope sentence: the main evaluation is within NW Africa; E18 and E20 measure wider separation and
  transfer.
- E24: the experiment was designed after seeds 0–9 were examined; all spline settings were in the plan
  commit `f8efd8a` and not changed (H2 itself dates from the revised proposal, `3d513e1`).
- E15: only one 128×128 setting was tried.
- Example of a claim withdrawn by a check, for the report: "the U-Net beats ridge" (seeds 0–4, −46 m)
  was withdrawn after seeds 5–9 gave 3/5 wins and −14 m.
- Holdout protocol: sign convention added; choice of primary claims left to M and S (the review suggests
  ridge–classical, all inputs–geology only, spline–linear, U-Net–ridge).

## 15. The three original hypotheses: verdicts for the report (after the seventh review)
Numbering of the submitted proposal; the report's H1–H4 map is in the introduction.

1. **A nonlinear model beats linear regression on band-pass gravity (report H1 + H2).**
   - As a system comparison, yes: with geological inputs every ML model beats the classical method; ridge
     does so in 10/10 seeds (674 → 328 m).
   - Two separate, controlled comparisons (they do not apportion the total gain between algorithm and
     inputs, since they start from different models): adding gravity to the geology inputs lowers ridge from
     635 to 328 m (E21); replacing the linear relation of the classical method with a spline lowers it from
     674 to 640 m (E24). Removing sediment from the full model costs 131 m (seeds 0–4) and 152 m (5–9).
   - With the same 12 inputs, the linear ridge (328 m) is better than LightGBM (370 m).
   - In controlled settings nonlinearity adds a little: spline vs linear in the classical method −34.5 m
     (10/10, confirmed); a per-cell MLP on top of ridge −42 m (7/10, not confirmed; follow-up).
2. **VGG helps most over small, steep features (report H3): not confirmed.**
   - Locally elevated cells (TPI ≥ 100 m) gain on average (LightGBM 3.8% vs 2.7% on the plain, 8/10
     seeds, within the noise; E14) and the relief metric shows a small gain for LightGBM (E23).
   - "Small and steep" was not tested: E27 measured the shape of 365 features but not the VGG gain per
     shape, and the groups were too thin to do so.
3. **Random splits give clearly lower errors (report H4): depends on the model.**
   - LightGBM 56 vs 363 m (geographic RMSE 6.5× the random-split RMSE), classical method 2.8×, ridge 340
     vs 331 m (no effect).
   - The point for the report: the evaluation protocol can change the model ranking. Writing that the
     hypothesis holds for all models would be wrong.

**Where the gain over the classical method comes from** (seeds 0–9 means; for each row, the step from the
row above is what changes):

| model | inputs | RMSE, seeds 0–9 | what the step from the row above isolates |
|---|---|---|---|
| classical linear (trend + k · g_bp) | sounding trend, band-pass gravity | 674 | — (baseline) |
| classical spline (E24) | the same | 640 (−34.5, 10/10) | nonlinear gravity–depth relation, same inputs and trend |
| ridge | 12 features (gravity, VGG, geology) | 328 | more inputs, linear model |
| LightGBM | the same 12 features | 370 | tree nonlinearity on the same inputs (worse) |
| ridge + 1×1 MLP (E25, follow-up) | ridge + 7 channels at the cell | 286 | nonlinear per-cell correction on top of ridge |
| ridge + residual U-Net | ridge + the same 7 channels, 31 km patch | 298 | the same correction plus spatial context |

**Abstract sentence (defensible with these data):** "Off Northwest Africa, ridge regression combining
gravity and geological inputs lowered the mean RMSE of a simplified classical method from 674 m to 328 m on
geographic block tests. The additional gain from more complex models on the same inputs depended on the
architecture and on the test region."

## 17. Progress-report feedback (grades received 17 Dec) and what answers it
**Grade P09:** 101/100 (Format 14/15, Problem 10/10, Related work 19/20, Method 27/30, Implementation +
evaluation 23/25, preliminary-results bonus 8/10). Highest in the class.
- **Comment:** one of the most convincing reports; meaningful physical baselines, careful spatial evaluation
  and substantial error analysis. Remaining weakness: the limits of satellite-gravity resolution and transfer
  to more distant regions are not yet tested as thoroughly as they could be.
- **First priority for the final report:** break down errors by depth and terrain, and test a region that is
  geographically farther from the training data.
- **Possible format point (our guess, not stated):** the author line shows affiliation "1" without the
  affiliation text, because `\printAffiliationsAndNotice` is commented out.

**What already answers it (all on seeds 0–9 unless stated):**

| feedback item | analysis | key number |
|---|---|---|
| errors by depth and terrain | E43, §7.34 (all five models) | < 1 km: ridge 693, MLP 574 m; 3–4 km: 251 / 243 m |
| limits of satellite-gravity resolution | §7.15 resolution floor | ridge 328 m on cells, still 307 m on 15 km blocks |
| | §7.14 gravity error | ridge 311 m (< 1 mGal) → 483 m (> 4 mGal) |
| distance from training data | E34 `results/distance_error.json` | 16–30 km → ≥ 100 km: classical 429 → 845, ridge 338 → 328, LightGBM 320 → 394, MLP 261 → 315 m |
| farther region inside NW Africa | §7.16 leave a latitude band out | ridge 427 m (1.29× the main split), LightGBM 501, classical 1278 m |
| a different region | §7.18 / §7.22 Aegean transfer | transfer ridge 1913 m vs in-region ridge 520 m (bias −1.0 to −2.2 km); transfer LightGBM 731 m, mostly from the missing-age pattern |

- Gaps closed on 17 Dec (§7.35–7.37):
  - **E44:** ridge + 1×1 MLP added to the latitude bands (3 training seeds) and the Aegean (transfer from
    NW Africa seeds 0–4, in-region on Aegean seeds 0–4). The MLP's gain does not survive extrapolation
    (bands 438 vs ridge 427 m; Aegean transfer 1879 vs 1769 m); in the Aegean itself it helps (520 → 472 m).
  - **E45:** feature-scale resolution test. Seamounts narrower than ~4 km are invisible to every model
    (median height recovery 0.00–0.04); 4–8 km about 0.1; ≥ 8 km 0.21 (classical) to 0.50 (U-Net).
- Promises from the progress report's conclusion, kept on 17 Dec (§7.38–7.40):
  - **E46:** each geological input removed on its own (10 seeds). Sediment matters most (ridge +141 m,
    confirmed); distance to coast is nearly redundant for ridge (+5 m) but helps LightGBM (+30 m, confirmed);
    age helps ridge (+105 m, supported).
  - **E47:** the per-cell MLP correction relies mostly on sediment, age and distance to coast, less on
    gravity and VGG.
- The final report has not been started (17 Dec); these notes are for when it is.

### 7.65 Reviewer checks, 19 Dec 2026 (no new training)

- **Coherence on all ten seeds** (`experiments/s3_coherence_all.py`, `results/s3_coherence_all.json`): same method as
  S3, but all five models on seeds 0-9 from the saved test predictions (`main_preds.npz`,
  `context_vs_pointwise_preds.npz`). 128-cell windows: mean coherence below 12 km is at most 0.093 for every model
  and seed (EW128 0.004-0.019 on average, NS128 0.005-0.009); 15-60 km averages 0.21-0.50. EW256: below 12 km at
  most 0.13 per seed. Report text now says "all ten seeds", "at most 0.1", "0.2 to 0.5".
- **Ridge penalty below 0.01** (scratch script, read-only): 1e-6, 1e-4, 1e-3 and 0.01 give identical seed-0
  validation RMSE (390.188 m) and identical test RMSE on seeds 0-4 (max difference 0.0 m to 3 decimals).
- **Sample SDs** (ddof=1) recomputed for Tables 1-2 and written with one decimal; holdout MLP SD is 52.047 -> 52.0.
- ReduceLROnPlateau(patience=2) halves the LR on the third epoch without improvement; text corrected.

### 7.66 Third external review, 19 Dec 2026: E64-E67

- **E64 classical with an out-of-tile T for fitting a, k** (`experiments/review3_classical_cv.py`): a and k
  fitted on d - T_cv (T rebuilt per training tile without that tile and 16 km around it, as in E59); test cells
  keep the usual T. k rises (11.5-12.8 -> 11.2-16.0) but RMSE 683.1 +/- 139.9 m against 674.2 +/- 140.3 m;
  gain -9.0 +/- 20.0 m, positive in 3/10: not supported. The in-sample T does not make the baseline weaker.
- **E65 post hoc on holdout seeds 10-14 and latitude bands** (`experiments/review3_two_stage_posthoc.py`):
  ridge + LightGBM holdout 357.7 +/- 48.6 (gain over ridge 22.2 +/- 47.2, 4/5, not supported), bands 454.9
  (ridge 426.7; south 410.7/419.2, middle 480.7/338.5, north 473.3/522.4). Tuned LightGBM holdout 379.9 +/- 120.2
  (= ridge on average, 3/5), bands 481.9. Ridge reproduces results/holdout.json exactly. Run after the frozen
  holdout, reported as post hoc (dagger in Table 1).
- **E66 age value vs missing flag, seeds 0-9** (`experiments/review3_age_flag.py`): ridge no age 432.7, flag
  only 395.7, age + flag 328.0 (values beyond the flag +67.7 m, 10/10; flag alone +37.0, 8/10). LightGBM 401.4 /
  384.5 / 369.8 (flag +17.0, values +14.7, both noisy).
- **E67 gap distances** (`experiments/review3_gap_distance.py`): unsurveyed ocean cells, distance to the nearest
  labelled cell: median 59 km, 49% beyond 64 km, 30% beyond 200 km. Test cells to nearest training cell (seeds
  0-9): median 68 km, 54% beyond 64 km, 2% beyond 200 km.
- Already available and now in the report: ridge + LightGBM on seeds 0-9 gain 16.0 +/- 25.3 m (9/10, not
  supported); physical regional map (GDH1 age-depth + sediment) 696.9 vs 653.4 m (seeds 0-4,
  linear_baseline.json); local-slope / continued classical variants 676-685 m (s6_sandwell.json); ridge VGG gains
  9.2% seamount vs -3.6% plain (h3.json).
- New references verified on Crossref: Wadoux et al. 2021 (10.1016/j.ecolmodel.2021.109692), Mila et al. 2022
  (10.1111/2041-210X.13851); Tang & Krastel DOI 10.1594/PANGAEA.994084 resolves.

### 7.67 Fourth external review, 19 Dec 2026: E68 surrogate geology

- **E68** (`experiments/review4_surrogate_geology.py`, `results/review4_surrogate_geology.json`): each geological
  grid replaced by an amplitude-adjusted phase-randomised surrogate (same power spectrum, rank-mapped to the
  original values, NaN filled with the mean first), three realisations, nine gravity inputs + three surrogates,
  seeds 0-9. Ridge 934.5 +/- 90.4 m, LightGBM 879.3 +/- 90.7 m, against gravity only 1030.5 / 911.6 m and the real
  geology 328.0 / 369.8 m; real geology better in 10/10 for both. The surrogates recover about 96 m (ridge) and
  32 m (LightGBM) of the 700 / 540 m gain of the real inputs. Surrogate-to-real correlations at labelled cells are
  up to +/-0.6 for age (large-scale gradients), so some regional structure survives by chance.
- Report text: Table 2 discussion (LightGBM lower in 6/8 incomplete input sets), abstract claim narrowed, Harper &
  Sandwell comparison, location-input caveat, Aegean penalty note (11,756 m), Aegean follow-up in future work,
  contributions list in the introduction, fewer "therefore".
