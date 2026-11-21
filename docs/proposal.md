# Seeing the Seafloor from Space: Prediction of High-Resolution Bathymetry from Satellite Gravity off Northwest Africa

**AID202 – Fall 2026 – Course Project Proposal, Project 09 (revised)**
**Team:** Sezer Aptourachman · Yusuf Mert Yıldız

---

## Problem to be investigated

Ships have measured only a small part of the ocean floor directly. For the rest, global maps estimate
depth from satellite altimetry. Seafloor features slightly change Earth's gravity field, which shows up
as bumps in the sea surface, so satellite-derived gravity can be turned into estimated depth. We frame
this as a supervised regression problem. The inputs are satellite gravity products (free-air gravity
anomaly and vertical gravity gradient) plus geological covariates (sediment thickness, crustal age,
distance to coast). The target is high-resolution depth measured by ship multibeam echosounders.

The problem is worth studying for three reasons:

- Better seafloor maps matter for ocean circulation, tsunami modelling, habitats and navigation.
- The labels are real physical measurements, not human annotations.
- Global products already merge ship data into their grids, so it is easy to evaluate on data the product
  has already seen. A careful leakage-free evaluation is therefore useful in its own right.

## Research question and hypotheses

Can machine learning models predict seafloor depth from satellite gravity more accurately than the
classical linear gravity–depth method when tested on geographic regions held out from training, and
which inputs contribute most?

All hypotheses are evaluated on the test tiles of the frozen geographic split (see *Data*), repeated over
3–5 tile assignments. A difference counts as real only if it holds in every repetition and is larger than
the standard deviation across repetitions.

1. **ML vs. the classical method.** A gradient-boosting model on all inputs achieves a lower test RMSE
   than the classical linear method (band-pass-filtered gravity plus a regional depth trend, both fitted on
   training tiles only).
2. **Nonlinearity itself helps.** With *identical* input features, gradient boosting achieves a lower test
   RMSE than ridge regression. This separates the gain from nonlinearity from the gain from extra
   inputs, which hypothesis 1 alone cannot do.
3. **The vertical gravity gradient helps most on steep, small features.** Adding the vertical gravity
   gradient to the gravity anomaly reduces RMSE relatively more on *seamount/ridge* cells than on
   *abyssal plain* cells. The terrain classes are defined from slope and roughness of the true depth with
   thresholds fixed before any model results are seen.
4. **Random splits overestimate performance.** For the same model, the test RMSE with a random
   cell-level split is lower than with the geographic block split.

## Data

**Labels.** Multibeam bathymetry compilation of RV METEOR, RV MARIA S. MERIAN, RV POLARSTERN and
RV SONNE from 99 cruises (1984–2019) on the Northwest African continental margin, 9–34°N, 30–9°W
(Tang et al., 2026; https://doi.pangaea.de/10.1594/PANGAEA.994084).

**Inputs.**

- Sandwell & Smith marine gravity V34 (https://topex.ucsd.edu/pub/global_grav_1min/): free-air gravity
  anomaly, vertical gravity gradient, and the gravity error grid (used only for error analysis). All are
  derived from satellite altimetry and contain no ship depths.
- Sediment thickness: GlobSed v3 (Straume et al., 2019).
- Crustal age: Seton et al. (2020) age grid.
- Distance to coast, computed from the GEBCO land mask.

**Reference only, never an input.** GEBCO_2026 elevation and its Type Identifier (TID) grid are used to
build the land mask, to quantify leakage, and as a reference score. They are never used as model inputs
because GEBCO already contains our ship surveys.

**Preprocessing.** All grids share one ~480 m grid (4851 × 5775 cells). We block-averaged the multibeam
data from ~40 m (12 × 12 source pixels per cell) and bilinearly resampled the other grids onto the same
cells. The target is the mean multibeam depth per cell. About 11.2% of the cells contain any multibeam
data. We keep cells where at least 50% of the area is covered, which leaves **2.98 million labelled cells**
(10.6% of 28.0 million). Gravity is extracted with a 2° margin around the study area so that band-pass
filtering has no edge effects. For the tabular models each example is one cell; for the CNN each example
is a 64 × 64-cell (~31 km) patch.

**Split.** Neighbouring cells are almost identical, so a random split would put nearly the same locations
in both training and test sets. We therefore split geographically into 2° × 2° tiles. Of the 143 tiles, 70
contain labels, with very uneven counts (106 to 127,000 labelled cells per tile). Tiles are therefore
assigned to train/validation/test so that about 70/15/15% of the *labelled cells*, not of the tiles, fall
into each set, and so that validation and test resemble train in depth (mean within 150 m). Training cells
within 16 km of a validation or test tile are dropped as a buffer. This is about the resolution of satellite
gravity (10–15 km) and costs 7–10% of the training cells, depending on the tile assignment. The split
is frozen and committed before any model is trained. Normalisation statistics come from training tiles
only.

## Baselines

1. **Classical linear method.** Following Smith & Sandwell (1997) in simplified form:
   - a smooth regional depth trend interpolated from training-tile labels only;
   - plus a linear regression of the residual depth on gravity band-pass filtered to ~15–160 km.

   Without the regional trend the comparison would be unfair, because band-pass gravity has zero mean
   and cannot explain the shelf-to-abyss depth range (−14 m to −5,891 m).
2. **Ridge regression and gradient boosting (LightGBM)** on the same engineered features:
   - band-pass and multi-scale smoothed gravity;
   - horizontal gravity gradients;
   - vertical gravity gradient;
   - sediment thickness, crustal age and distance to coast.
3. **Reference: GEBCO_2026**, reported separately for cells that its TID grid marks as directly
   measured and for the other cells. It is not a fair competitor; it shows the size of the leakage.

## Method

A small U-Net takes 64 × 64 patches of gravity anomaly and vertical gravity gradient (later also the
covariates) and predicts depth per cell. The loss is masked so that only labelled cells count. Patch
normalisation uses training-tile statistics only. Model selection uses validation tiles; test tiles are
used once per final configuration.

## Evaluation plan

- **Primary metrics:** RMSE and MAE in metres on the test tiles.
- **Also reported:** bias (mean error) and the share of cells within ±100 m, since one number can hide
  where a model fails.
- **Same split for every model:** all models use exactly the same split. Experiments are repeated over
  3–5 tile assignments and reported as mean ± standard deviation.

**Ablations:**

1. gravity anomaly → + vertical gravity gradient → + covariates (sediment, age, distance to coast);
2. ridge vs. gradient boosting on identical features (hypothesis 2);
3. tabular models vs. CNN, to test whether spatial context is worth the extra complexity;
4. random cell split vs. geographic block split (hypothesis 4).

**Error analysis:**

- errors broken down by terrain class (seamount/ridge, slope/canyon, abyssal plain), by water depth and
  by sediment thickness;
- error maps for each model;
- a check of whether large errors coincide with high values in the gravity error grid.

## Likely failure modes and risks

- **Leakage through global products.** We have measured it: GEBCO_2026 marks 69% of our labelled cells
  as directly measured, and its RMSE against our labels is only 60 m (96% within ±100 m), compared with
  ~138 m reported globally for predicted bathymetry (Harper & Sandwell, 2024). We therefore never use
  GEBCO or other merged bathymetry as input. Satellite gravity contains no ship depths.
- **Spatial autocorrelation.** This is a second leakage route. We handle it with block splits, buffers and
  a split frozen before training.
- **Resolution mismatch.** Satellite gravity resolves features larger than about 10–15 km, but the
  targets are at ~480 m. Part of the fine-scale variation may be unpredictable from the inputs, which
  puts a floor on achievable error. We will report how much error is explained at different spatial
  scales and, if time allows, repeat the main comparison at a coarser 1–2 km target.
- **Label noise.** The labels come from six echosounder systems over 35 years. We keep only cells with
  ≥50% coverage and will test weighting cells by coverage fraction.

## Related work

- **Smith & Sandwell (1997)**, "Global sea floor topography from satellite altimetry and ship depth
  soundings", *Science* 277, 1956–1962, doi:10.1126/science.277.5334.1956. The classical method: depth is
  predicted from altimetry-derived gravity with a band-limited linear transfer function, calibrated by ship
  soundings. It is the basis for our linear baseline.
- **Harper & Sandwell (2024)**, "Global predicted bathymetry using neural networks", *Earth and Space
  Science*. A neural network trained on ~50 million soundings reduced the global RMS error of predicted
  bathymetry from 165 m to 138 m; this model now underlies SRTM15+ (and therefore GEBCO). It shows
  that ML works on this problem. Our project differs by being a focused, leakage-aware regional study
  with ablations and error analysis rather than a global product.
- **Annan & Wan (2022)**, "Recovering bathymetry of the Gulf of Guinea using altimetry-derived gravity
  field products combined via convolutional neural network", *Surveys in Geophysics* 43, 1541–1561,
  doi:10.1007/s10712-022-09720-5. They combined gravity anomaly, vertical gravity gradient and vertical
  deflections with a CNN; the error standard deviation fell from 151.6 m (best conventional model) to
  123.9 m. This is the closest precedent for our CNN and multi-input ablation, in a nearby West African
  region.
- **Tang, Schneider von Deimling, Geersen & Krastel (2026)**, "An automated workflow to compile
  multibeam bathymetric data from multiple cruises: The Northwest African continental margin", *Marine
  Geophysical Research* 47(2), 20. Describes how our label dataset was built and explains its coverage
  gaps and heterogeneity.
- **Straume et al. (2019)**, "GlobSed: Updated total sediment thickness in the world's oceans",
  *Geochemistry, Geophysics, Geosystems* 20, doi:10.1029/2018GC008115.
- **Seton et al. (2020)**, "A global data set of present-day oceanic crustal age and seafloor spreading
  parameters", *Geochemistry, Geophysics, Geosystems* 21, doi:10.1029/2020GC009214.
