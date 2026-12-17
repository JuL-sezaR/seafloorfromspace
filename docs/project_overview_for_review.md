# Seeing the Seafloor from Space: full project overview (for an external reviewer)

Course project P09, AID202. Authors: Yusuf Mert Yıldız (M) and Sezer Aptourachman (S).
Status: 17 December 2026. All experiments are done and in the repository; the final report is not written yet.
This document states everything we did, every main number, and every known weakness, so that a reviewer can
judge the work and suggest how to write the final report. Nothing here is hidden or rounded in our favour.

---

## 1. The problem

- Ships measure seafloor depth directly (multibeam echo sounders), but only along their tracks. Most of the ocean
  floor has never been measured by a ship.
- The rest of the map is predicted from **satellite altimetry**: rock is denser than water, so a seamount slightly
  increases gravity, which raises the sea surface above it. Satellites measure the sea surface, which gives the
  **free-air gravity anomaly** and its **vertical gravity gradient (VGG)**.
- The classical method (Smith & Sandwell 1994, 1997) uses a linear relation between band-pass gravity (15–160 km)
  and depth, calibrated with ship soundings. It works best where the seafloor is bare rock. Near continental
  margins thick sediment fills the rock relief, so gravity can mislead.
- Machine learning can learn the gravity–depth relation from soundings and add geological inputs (sediment
  thickness, crustal age, distance to coast). Global work (Harper & Sandwell 2024) found that sediment and age did
  not help a global network.
- **The key methodological issue:** nearby seafloor cells have similar depths. If training and test cells are
  chosen at random, a model can look much better than it is far from training data, which is exactly where
  predicted maps are used.

**Research question:** how well do models predict depth in areas they have never seen, and does the ranking of
models change between a random split and a split that holds out whole regions?

**Original hypotheses (proposal):**
1. A nonlinear model beats the linear gravity method.
2. The VGG helps most over seamounts (small, steep features).
3. A random split overestimates accuracy.

---

## 2. Data

- **Region:** Northwest African margin, 9–34°N, 30–9°W.
- **Labels:** multibeam compilation of 99 cruises, 1984–2019 (Tang & Krastel 2026, PANGAEA), provided on a 40 m
  grid. We average 12 × 12 blocks to a **480 m grid** and keep a cell only if at least 50% of the block is
  measured. Result: **2.98 million labelled cells, 10.6% of the grid**. Median absolute depth difference between
  neighbouring labelled cells: 3.8 m (so neighbours in different splits leak information).
- **Inputs (12 per cell):**
  - gravity (version 34 global marine gravity grid, Sandwell et al. 2021): raw, band-pass 15–160 km, smoothed at
    about 5 / 20 / 50 km, east and north gradients (7 features);
  - VGG: raw and smoothed at about 20 km (2 features);
  - sediment thickness (GlobSed, Straume et al. 2019), crustal age (Seton et al. 2020), distance to coast (from the
    GEBCO_2026 land mask) (3 features).
  - GEBCO depths are **never** an input (they may contain our ship surveys).
- **Leakage check on sediment:** GlobSed in our region comes from Divins (2003), compiled from isopach maps,
  drilling and seismic reflection; it does not use a bathymetry grid to compute thickness (checked against the
  GlobSed paper).
- **Crustal age caveat:** on labelled cells age correlates with depth with the **wrong physical sign** (+0.58; older
  should be deeper). Here age acts mainly as a location proxy, not as cooling physics. A physical age–depth model
  was tried and rejected on validation (711 vs 666 m).

---

## 3. Evaluation protocol

- **Spatial (block) split:** the area is cut into 2° × 2° tiles (about 220 km); 143 tiles, 70 contain labels. Each
  tile goes as a whole to train / validation / test with about 70 / 15 / 15% of labelled cells (balanced by cell
  count, not tile count).
- **Depth rule:** an assignment is accepted only if the validation and test sets have a mean depth within 150 m of
  the training set and their share of cells shallower than 1 km differs by at most 2 percentage points.
- **Buffer:** training cells within 16 km of a validation or test tile are removed (close to satellite-gravity
  resolution). A 32 km buffer was also tested.
- **Seeds:** 10 different tile assignments (seeds 0–9). Seeds 0–4 were looked at during development; seeds 5–9
  were run later as a confirmation with rules fixed in advance (their test tiles partly overlap with 0–4).
  **Holdout seeds 10–14** were built at the start, never opened during development, and run **once** at the end
  under a frozen protocol (but 37 of their 45 test tiles had been test tiles before, so it is not a new
  geographic holdout).
- **Random split** for comparison: seeds 0–4, single cells shuffled into the same shares, no buffer.
- **Metric:** RMSE in metres on test cells (MAE, bias and share within ±100 m also stored).
- **Decision rule ("verdict rule"):** model A is called *better* than B only if it has a lower RMSE in **every**
  seed (confirmed, 10/10). "Supported" = at least 8/10 seeds and mean gain larger than its standard deviation.
  Otherwise "not confirmed".
- **Pre-registration:** most experiments had a written plan (with expectations and claims) committed to the
  repository before they were run. Analyses added after seeing results are labelled "post hoc" in our notes.

---

## 4. Models

| model | what it does |
|---|---|
| **Simplified Smith & Sandwell ("classical")** | d̂ = T + a + k·g. T = smooth regional depth from training soundings (5 km blocks, Gaussian σ = 30 km, wider 60/120/240 km filters inside held-out tiles); g = band-pass gravity; a, k by least squares on d − T. Fitted k ≈ 12.8 m/mGal, close to the Bouguer slab value (~14). No further corrections of the original method. |
| **Ridge regression** | linear on all 12 inputs, standardised, median imputation + missing flag for age, λ = 0.01, 600,000 sampled training cells. |
| **LightGBM** | gradient-boosted trees on the same 12 inputs; lr 0.05, 63 leaves, ≥ 200 samples per leaf, up to 3,000 trees, early stopping on validation. |
| **Ridge + MLP** | a per-cell network (three hidden layers of 128, about 35 k parameters, implemented as 1×1 convolutions) predicts the error of ridge from raw gravity, VGG, sediment, age, distance to coast + 2 missing masks. Final = ridge + correction. |
| **Ridge + U-Net** | same target and inputs, but a 3-level U-Net (about 1.9 M parameters) on 64 × 64-cell patches (about 31 km), so it sees neighbouring cells. |

Networks: AdamW, lr 1e-3, weight decay 1e-4, batch 64, ≤ 40 epochs, early stopping on validation, loss only on
training cells (validation/test/buffer labels never enter training), test tiles predicted with a 32-cell margin.

Variants tried along the way: a spline version of the classical method (nonlinear gravity–depth relation, same
trend), a closer Smith & Sandwell version (downward continuation + local slope), a direct U-Net on gravity only,
a U-Net with patch 128, convolution stacks with 3×3 / 7×7 / 15×15 windows, a ridge with only local inputs,
gravity-error as input or weight, ensembles.

---

## 5. Main results

### 5.1 Model comparison on held-out tiles (seeds 0–9)

| model | mean test RMSE (m) | note |
|---|---|---|
| classical (linear) | 674 | |
| classical (spline) | 640 | −34.5 m vs linear, 10/10 (confirmed) |
| closer Smith & Sandwell (S6) | 684 | no gain over the simple version |
| LightGBM | 370 | |
| **ridge** | **328** | better than classical 10/10 (confirmed); lower than LightGBM in 8/10 (not "better" by the rule) |
| ridge + MLP | 286 | lower than ridge in 7/10 (not confirmed) |
| ridge + U-Net | 298 | lower than ridge in 6/10; MLP beats U-Net in 8/10, robust over 3 training initialisations |
| ensemble (equal weights, S7) | 277 | not a pre-registered claim; fitted weights 284 m |

Tile-level bootstrap (2,000 resamples of test tiles, 95% intervals): differences clearly non-zero for ridge vs
classical (−352 m), spline vs linear (−34 m), gravity's added value on top of geology (−309 m) and MLP vs ridge
(−42 m); U-Net vs ridge borderline; U-Net vs MLP and LightGBM vs ridge include 0.

### 5.2 Random split vs held-out tiles (seeds 0–4) — the central finding

| model | random split | held-out tiles | ratio |
|---|---|---|---|
| classical | 236 ± 0.8 | 653 ± 172 | 2.8× |
| ridge | 340 ± 0.4 | 331 ± 76 | 1.0× |
| LightGBM | **56 ± 0.2** | 363 ± 33 | **6.5×** |

- Under a random split LightGBM looks best by far; on held-out tiles ridge has the lowest mean error.
  **The evaluation protocol changes which model looks best.**
- Reason: under a random split every test cell has a training neighbour a few hundred metres away. LightGBM
  learns very fine input patterns; the classical method builds its trend from nearby soundings. A linear model
  cannot exploit neighbours much.
- With a 32 km buffer: ridge 336 m (+8), LightGBM 401 m (+31, worse in 9/10). Ranking unchanged; LightGBM's
  16 km number is slightly optimistic.
- Tile size (classical method only): 2° 651 m, 1° 493 m, 0.5° 492 m. Smaller tiles bring test cells closer to
  training data.

### 5.3 Where the gain comes from: inputs, not model complexity

Incremental ablation (seeds 0–4):

| inputs | ridge | LightGBM |
|---|---|---|
| gravity only | 1062 | 936 |
| + VGG | 1018 | 904 |
| + distance to coast | 867 | 732 |
| + sediment | 460 | 404 |
| + age (all 12) | 331 | 361 |

- With gravity (± VGG) only, **every model is worse than the classical method** (653 m on the same seeds). The
  classical method has the regional trend from soundings; the ML models do not use nearby soundings.
- Geology only (sediment, age, coast; seeds 0–9): ridge 635, LightGBM 613. Adding gravity + VGG lowers them to
  328 / 370 (10/10, confirmed). **Gravity and geology complement each other.**
- **Leave one geological input out (E46, seeds 0–9, increase in RMSE when removed):**

  | removed | ridge | LightGBM |
  |---|---|---|
  | sediment | **+141 (10/10, confirmed)** | +53 (9/10, supported) |
  | age | +105 (8/10, supported) | +32 (7/10, not confirmed) |
  | distance to coast | +5 (not confirmed) | +30 (10/10, confirmed) |

  Sediment is the key geological input. Distance to coast is almost redundant for ridge once sediment and age are
  in (it looked important in the incremental ablation only because it was added first).
- Sediment-free check: removing GlobSed from both ridge and U-Net costs 111–130 m, but the sediment-free U-Net
  still beats the classical method by 257 m (5/5). The gain does not depend only on GlobSed.
- Permutation importance (validation cells): LightGBM relies most on age (a location proxy), then gravity and
  sediment. Ridge's permutation numbers are inflated by collinearity between the gravity maps and are not a
  contribution measure.

### 5.4 Spatial context (U-Net) vs per-cell correction

- Direct U-Net on gravity + VGG only: 887 m, about as bad as LightGBM on the same inputs; a 31 km patch cannot see
  the 100–200 km margin structure.
- Residual U-Net on ridge without geology channels: no reliable gain (340 vs 331 m).
- With geology channels, the U-Net and the per-cell MLP both improve ridge, but the **MLP is as good or better**
  (286 vs 298 m; MLP better in 8/10 and in 5/5 splits averaged over 3 training seeds).
- Receptive-field sweep: no window larger than 1×1 helps (3×3 297, 7×7 293, 15×15 305 m vs 1×1 286 m).
- Patch 128 instead of 64: no gain.
- Our ridge already uses gravity smoothed over several distances, so this does not show that spatial information
  is useless in general.

### 5.5 Holdout (seeds 10–14, run once at the end)

| model | seeds 0–9 | holdout mean ± std |
|---|---|---|
| classical linear | 674 | 748 ± 46 |
| classical spline | 640 | 732 ± 42 |
| ridge | 328 | 380 ± 21 |
| LightGBM | 370 | 390 ± 133 (271–580 per seed) |
| ridge + MLP | 286 | 333 ± 52 |
| ridge + U-Net | 298 | 352 ± 49 |

All errors are higher than on seeds 0–9, but the ordering is unchanged. Ridge beats classical 5/5; ridge beats
LightGBM in only 2/5 holdout seeds (LightGBM is very variable).

### 5.6 Hypotheses: honest verdicts

1. **Nonlinear beats linear: partly.** Every ML model with geological inputs beats the classical method
   (ridge 674 → 328 m, 10/10). But with the same 12 inputs the **linear ridge beats LightGBM**. In controlled
   comparisons nonlinearity adds a little (spline vs linear −34.5 m, confirmed; MLP on ridge −42 m, not
   confirmed). The gain comes mainly from combining gravity with geology.
2. **VGG helps most over seamounts: not confirmed.** On locally elevated cells the VGG gain is slightly larger on
   average (LightGBM +3.8% vs +2.7% on flat floor, 8/10 seeds) but within the seed-to-seed noise. A feature-scale
   relief metric shows a small VGG gain for LightGBM (supported) and none for ridge. "Small and steep" could not be
   separated reliably by shape.
3. **Random split overestimates: depends on the model.** True for LightGBM (6.5×) and the classical method
   (2.8×), false for ridge (1.0×). The important point: the protocol changes the ranking.

---

## 6. Additional analyses (most added after the progress report)

### 6.1 Error by water depth and terrain (E43, seeds 0–9, mean RMSE in m)

| water depth | share of test cells | classical | ridge | LightGBM | ridge + MLP | ridge + U-Net |
|---|---|---|---|---|---|---|
| < 1 km | 2.7% | 1841 | 693 | 724 | 574 | 628 |
| 1–2 km | 6.1% | 1198 | 558 | 474 | 407 | 434 |
| 2–3 km | 12.6% | 725 | 387 | 391 | 377 | 357 |
| 3–4 km | 39.9% | 405 | 251 | 360 | 243 | 244 |
| 4–5 km | 27.7% | 510 | 297 | 288 | 234 | 252 |
| > 5 km | 11.0% | 820 | 317 | 377 | 239 | 266 |

| terrain (from true depth) | share | classical | ridge | LightGBM | ridge + MLP | ridge + U-Net |
|---|---|---|---|---|---|---|
| seamount/ridge (≥ 100 m above 10 km mean) | 3.0% | 1148 | 539 | 520 | 399 | 399 |
| slope/canyon (≥ 2°) | 17.7% | 863 | 394 | 395 | 336 | 341 |
| flat deep floor | 32.8% | 477 | 245 | 336 | 227 | 243 |

- The shallow continental slope (< 2 km) is hardest for every model: 2–3× the deep-basin error.
- Error also rises with sediment thickness (ridge 267 m below 0.5 km sediment, 398 m above 4 km) and with the
  satellite gravity error grid (315 → 508 m). These breakdowns overlap (all point to the margin).
- Ridge + MLP has the lowest mean in most bins but is not best in every seed in any bin.

### 6.2 Limits of satellite-gravity resolution

- **Resolution floor (block averaging):** if truth and prediction are both averaged over 15 km blocks, ridge's
  error is still 307 m (328 m on cells). **Most of the error is at scales gravity resolves**, i.e. wrong regional
  depth, not missing small detail. (Detail shorter than 15 km in the true depth has an RMS of only ~60 m.)
- **Coherence by wavelength (S3, along ship tracks):** every model's coherence with the truth is near zero below
  about 12 km and rises with wavelength; ridge is more coherent than the classical method at 20–60 km. Tracks
  cannot measure wavelengths above ~120 km.
- **How small a seamount can be seen (E45):** 369 seamounts/ridges with both flanks surveyed; for those in test
  tiles (536 feature–seed pairs, 295 features) we compared predicted and true height (height above the line
  between the two flank bases). Median height recovery:

  | half-height width | features | classical | ridge | LightGBM | ridge + MLP | ridge + U-Net |
  |---|---|---|---|---|---|---|
  | < 2 km | 95 | 0.00 | 0.00 | 0.03 | −0.01 | −0.02 |
  | 2–4 km | 94 | 0.02 | 0.03 | 0.02 | 0.04 | 0.02 |
  | 4–8 km | 68 | 0.04 | 0.09 | 0.10 | 0.12 | 0.14 |
  | ≥ 8 km | 38 | 0.21 | 0.33 | 0.41 | 0.45 | 0.50 |

  **Corrected after review:** width and height go together (median height 268 m below 2 km, 564 m at ≥ 8 km).
  Counting each feature once and matching heights (150–450 m), even features ≥ 8 km wide recover only
  0.05–0.15 (9 features). Safe statement: **every model recovers almost none of the height of surveyed features
  lower than ~600 m or narrower than ~4 km; only tall and wide features (≥ 600 m) are partly recovered (up to
  about a third).** Width and height effects cannot be separated with these features. The detrended metric was
  chosen after seeing that the planned one was biased on the sloping margin (post hoc).
- **Feature-scale VGG test (E23):** all models flatten seamounts to a third to a half of their true relief; a
  ~1 km-high, < 1 km-wide pinnacle is missed by every model.
- **Gravity error as input or weight (S1):** no useful gain; an information-free shuffled column gave LightGBM the
  same +8–10 m "gain", so LightGBM differences of ~10 m should not be over-read.

### 6.3 Distance from training data and far regions

- **Error vs distance to the nearest training cell (E34, seeds 0–9):**

  | model | 16–30 km | 30–50 km | 50–100 km | ≥ 100 km |
  |---|---|---|---|---|
  | classical | 429 | 552 | 702 | 845 |
  | ridge | 338 | 329 | 337 | 328 |
  | LightGBM | 320 | 363 | 380 | 394 |
  | ridge + MLP | 261 | 278 | 293 | 315 |
  | ridge + U-Net | 267 | 285 | 307 | 318 |

  The classical method depends on nearby soundings; ridge does not degrade with distance (its inputs exist
  everywhere).
- **Leave a latitude band out (E18 + E44):** the whole south (8–16°N), middle (16–24°N) or north (24–34°N) band
  is the test set.

  | model | south | middle | north | mean |
  |---|---|---|---|---|
  | classical | 1457 | 991 | 1386 | 1278 |
  | ridge | 419 | 338 | 522 | **427** |
  | LightGBM | 500 | 485 | 518 | 501 |
  | ridge + U-Net (one run) | 422 | 425 | 436 | 428 |
  | ridge + MLP (3 training seeds) | 429 | 436 | 450 | 438 |

  Ridge degrades least (1.29× its block-split error). The MLP's gain over ridge does **not** survive this
  extrapolation (worse in south and middle, better in north). Strong band-wide biases appear (the middle band
  is predicted too deep by every correction model, about −300 m).
- **Transfer to the Aegean Sea (E20 + E44):** labels from EMODnet survey cells (same 480 m rule), same inputs.
  Transfer models are trained on NW Africa only (now 5 different training splits) and tested on the Aegean test
  cells of 5 Aegean splits; in-region models are trained in the Aegean.

  | model | RMSE (m) | bias |
  |---|---|---|
  | transfer ridge | 1769 (1494–1926 over training splits) | −1477 |
  | transfer ridge + MLP | 1879 | −1288 |
  | transfer LightGBM | 763 (712–831) | −339 |
  | constant = NW Africa mean depth | 2174 | |
  | in-region classical | 618 | |
  | in-region ridge | 520 | |
  | in-region ridge + MLP | 472 | |
  | in-region LightGBM | 440 | |
  | constant = Aegean training mean | 1026 | |

  **Direct transfer is poor.** Transferred ridge and MLP keep NW Africa's depth level (about 1.5 km too deep) and
  are never better than simply predicting the Aegean mean. Transferred LightGBM is better, much of it through the
  missing-age pattern (age missing on 93.5% of Aegean labelled cells; without age 1396 m, with the missing flag
  only 940 m, with age 731 m: the pre-registered "explained by the pattern" criterion was not met). The MLP
  correction helps inside the Aegean but not when transferred. **Few-shot calibration (E51)** changes the picture:
  see section 6.7.
- **Area of applicability (E40, Meyer & Pebesma 2021):** test cells whose inputs are unlike the training data have
  higher error in 10/10 seeds (+213 m); about 14% of the map is outside (north-west corner, around islands).
- **External check (E42):** against GEBCO grid values at GEBCO-measured cells that contain none of our multibeam
  (353,000 deep cells), the product ridge + MLP reaches about 248 m inside the area of applicability and 859 m
  outside; ridge alone falls behind the classical method outside (1361 vs 1093 m).
- **Uncertainty (E41):** 90% conformal intervals are calibrated on average (90–92%) but not per split (78–99%).

### 6.4 What the MLP correction uses (E47)

Permutation importance of the correction (ridge kept fixed), increase in RMSE on validation cells:
sediment +157, age +119, distance to coast +73, gravity +59, VGG +34 m. **The correction mostly refines the
regional depth from the geological inputs, not gravity detail**, which is consistent with it not seeing small
seamounts (E45) and not transferring to other regions (E44). Seed spread is large (seed 8: almost no importance
for any input, and there the correction makes ridge slightly worse).

### 6.5 Sezer's experiments S1–S7 (seeds 0–9)

- **S1 gravity error:** no useful input or weight (see 6.2).
- **S2 label efficiency:** ridge with 25% of the training tiles (401 m) beats the classical method with all of
  them (674 m) in 10/10 seeds. With 10% of the tiles everything is unstable.
- **S3 coherence:** see 6.2.
- **S4 sparse soundings inside test tiles (a different task):** 100 scattered soundings per test tile cut ridge's
  error from 328 to 123 m (Gaussian-process residual correction); one straight track of up to 100 cells only gets
  to 286 m, because most cells are far from the track. Where soundings lie matters more than how many.
- **S5 survey planning:** choosing 4 ship legs per tile for coverage gives 205 m vs 233 m for random legs (10/10);
  choosing by MLP–ridge disagreement is worse than plain coverage.
- **S6 closer Smith & Sandwell:** downward continuation + local slope gives 684 m, no gain over 674 m.
- **S7 ensembles:** fitted weights 284 m, equal weights 277 m, two-MLP average 282 m; mixing model families does
  not beat plain averaging (claims not confirmed). Validation tiles are an unreliable guide to which model will be
  best on other tiles.

### 6.6 Other robustness checks

- Training randomness (E30): U-Net training-seed std 21 m, MLP 12 m; single-run U-Net comparisons were never
  reliable.
- Label noise (E32): cells with low measured coverage have ~100 m higher error (5% of cells); weighting by coverage
  changes nothing reliable.
- Tuning (E33): validation-only tuning selects the default network settings.
- Bayesian correlated t-test (E39, ROPE ±10 m): "better" is decided for ridge vs classical, spline vs linear and
  gravity's value; every comparison among the good models (MLP, U-Net, ridge, windows) is undecided. With a
  corrected correlation factor (0.18 instead of 0.15) spline vs linear becomes borderline (P = 0.944).

### 6.7 Follow-ups after the first external review (E48, E49, E51, E53, E55)

- **E49 coordinates baseline:** LightGBM given only 18 coordinate features (raw lat/lon + sin/cos at 2000–200 km)
  reaches **61 m on the random split** (all 12 physical inputs: 56 m) but 763 m on held-out tiles (12.6×).
  With gravity + VGG, adding geology beats adding coordinates in 10/10 seeds (ridge +359 m, LightGBM +187 m;
  confirmed). Coordinates on top of all inputs help LightGBM a little on tiles (8/10, unstable) and hurt both
  models badly on latitude bands. Geology is not just a location proxy.
- **E48 controlled leakage:** 1,273 isolated test cells (8 draws, ≥ 100 km apart), training cells within d km
  removed, equal training size at every d, great-circle distances. LightGBM 80 → 353 m from d = 0 to 64 km,
  ridge 386 → 399 m. LightGBM stays better than ridge up to 64 km: test cells that are still surrounded by
  training data are an interpolation problem; a held-out 220 km tile is extrapolation. (Absolute values not
  comparable with the main tables: the evenly spread test cells over-represent shallow water.)
- **E53 scale of the MLP gain:** the MLP's ~40 m gain over ridge is entirely in the between-block error
  (15 and 30 km block means); within blocks the error is the same (~93 m) for every learned model.
- **E51 few-shot adaptation (Aegean):** equal label budgets, transfer from five NW Africa splits. A constant
  bias correction fails (1769 → ~1110 m): the transferred relation is wrong in scale too. With 100 random local
  soundings, ridge from scratch reaches 562 m and transfer ridge + a local residual ridge 542 m (4/5 seeds
  better), close to ridge with all Aegean data (520 m). LightGBM from scratch needs more data (496 m at 1,000,
  435 m with all). Random scattered soundings are optimistic.
- **E55 VGG by seamount shape (proposal hypothesis 2):** in E27's four shape groups, VGG changes the recovered
  height by only a few per cent for every model (LightGBM slightly positive, ridge slightly negative); the
  narrow–steep advantage holds in 5/10 seeds for LightGBM. **Not confirmed.**

### 6.8 Holdout tiles never tested before

Of the 45 holdout test tiles, 8 had never been test tiles in seeds 0–9. Pooled RMSE on them vs the other 37:
classical 728 / 758, ridge **468** / 342, LightGBM 460 / 391, ridge + MLP **438** / 291, ridge + U-Net 455 / 311.
Every learned model is much worse on never-tested tiles, the classical method is not; the 8 tiles are not
shallower (6% vs 14% of cells shallower than 2 km). Possibly implicit tuning to the tiles we kept looking at;
only 8 tiles, so a warning, not a result.

---

## 7. Known weaknesses and caveats (please take these into account)

1. **One study region** for training. Transfer to the Aegean was tested and fails; we cannot claim the models work
   elsewhere without local soundings.
2. **Seeds 0–9 were all examined** during development; only seeds 10–14 are a true holdout, and those test tiles
   largely overlap with earlier test tiles (37 of 45). So the holdout confirms stability, not a new region.
3. **Seed-to-seed spread is large** (e.g. ridge 328 ± 63 m). Few comparisons among the good models pass our strict
   "every seed" rule; most differences of 10–40 m between MLP, U-Net, ridge and LightGBM are not decided.
4. **Several analyses are follow-ups decided after seeing earlier results** (the MLP itself was added after the
   first U-Net results; E44–E47 are on already examined seeds; E45's detrended metric is post hoc). They are
   labelled as such in the notes.
5. **The classical baseline is simplified** (our implementation, no polishing step, not checked line by line
   against the 1994 paper). A closer version (S6) did not do better.
6. **Crustal age is a location proxy** here (wrong physical sign); tree models may memorise regions through it.
7. **Some distance analyses use one latitude** (21.5°N) for the east–west cell size (E34 distance bins and a few
   diagnostics): about 6% too short at 9°N and 10% too long at 34°N; 5,125 of 4.47 M test observations (0.1%)
   fall below the 16 km bin. The split buffer itself uses each cell's own latitude (correct).
11. **Holdout tiles never tested before (8 of 45) give much higher errors** for every learned model (ridge 468,
    MLP 438 m vs 342 / 291 m on the 37 previously tested holdout tiles); see section 6.8.
12. **The split's depth rule uses the true depth of test tiles** (mean within 150 m, shallow share within 2 points).
    This makes tests comparable but may understate errors in regions whose depth distribution differs.
8. **The progress report's Table 1 caption is wrong:** its Seamounts / Flat columns are means over seeds, but the
   caption says "RMSE over all test cells of the ten seeds" (pooled values would be 573 / 403 / 401 and
   250 / 234 / 248). To be fixed in the final report.
9. LightGBM's 16 km-buffer number is slightly optimistic (+31 m with 32 km buffer).
10. The prediction map (ridge trained on all cells) compared with GEBCO is a visual comparison, not an accuracy
    measure; GEBCO itself is largely predicted from gravity away from ship tracks.

---

## 8. Progress report: grade and feedback

- **Grade: 101/100** (Format 14/15, Problem 10/10, Related work 19/20, Method 27/30, Implementation + evaluation
  23/25, preliminary-results bonus 8/10). Highest in the class.
- **Comment:** "one of the most convincing reports … meaningful physical baselines, careful spatial evaluation and
  substantial analysis of errors. The remaining weakness is that the limits of satellite-gravity resolution and
  transfer to more distant regions are not yet tested as thoroughly as they could be."
- **First priority for the final report:** "Break down errors by depth and terrain, and test a region that is
  geographically farther from training data."
- **How it is answered now:** depth and terrain → E43 (section 6.1); resolution limit → block averaging, coherence,
  seamount width E45 (section 6.2); farther region → latitude bands, Aegean transfer with all models and five
  training splits, distance analysis (section 6.3).
- Possible format point (our guess): the author line showed affiliation "1" without the affiliation text.
- The progress report (6 pages, ICML 2023 template) contained: introduction, related work, data, evaluation
  protocol, models, random vs held-out comparison (figure), MLP vs U-Net with a terrain table, input-group
  comparison table, conclusion, and a ridge prediction map next to GEBCO. It did **not** contain the holdout,
  E43–E47, the Aegean transfer, the latitude bands, the area of applicability, the external GEBCO check or S1–S7.

---

## 9. Final report: constraints and open questions for the reviewer

**Constraints:** ICML 2023 LaTeX template; main text at least 5 full pages plus references; simple English with
short sentences; tables with borders and captions below (course style).

**The story we plan to tell (open to criticism):**
1. A random split can change which model looks best (LightGBM vs ridge).
2. On held-out regions, the gain over the classical method comes from combining gravity with geology (sediment
   above all), not from model complexity.
3. The remaining error is regional (margin; between-block error), and no model recovers small seamounts
   (lower than ~600 m or narrower than ~4 km).
4. Models do not transfer to another sea without local soundings; the per-cell correction helps only where it was
   trained.

**Questions we would like help with:**
- Which of the many results belong in a 5-page main text, and which in an appendix?
- Is the decision rule ("better only if better in every seed") too strict to be useful, or is it a strength?
- How should we present the holdout, given that its test tiles overlap with earlier ones?
- Is the seamount-width result (E45) convincing evidence of the resolution limit, given the post-hoc metric?
- How should we phrase the Aegean result: a negative result, or a limitation?
- Are there obvious weaknesses a grader would still find?
