# 3. Data and evaluation split

> Draft for the progress report. Author: S. Source: `docs/report_notes.md` sections 2–4 and
> `docs/proposal.md`. Figures: `figures/data_and_split_overview.png`, `figures/buffer_16km_vs_32km.png`,
> `figures/results_gebco_tid.png`.

## 3.1 Study area and labels

We work on the Northwest African continental margin, 9–34°N and 30–9°W. The labels are the multibeam
bathymetry compilation of Tang et al. (2026): 99 cruises of four research vessels, 1984–2019
(doi:10.1594/PANGAEA.994084). We block-average the ~40 m source pixels (12 × 12 per cell) onto a common
~480 m grid of 4851 × 5775 = 28.0 million cells. The target is the mean multibeam depth per cell.

About 11.2% of the cells contain any multibeam data. We keep cells where at least 50% of the area is
covered, which leaves **2,981,947 labelled cells** (10.6%). Depths range from −14 m to −5,891 m, with a
median near −3,750 m. Neighbouring labelled cells differ by a median of only 3.8 m, which is why a random
split would leak (Section 3.4).

## 3.2 Inputs

| input | source | note |
|---|---|---|
| free-air gravity anomaly | Sandwell & Smith V34, 1 arc-min | derived from altimetry, contains no ship depths |
| vertical gravity gradient (VGG) | Sandwell & Smith V34 | same |
| gravity error grid | Sandwell & Smith V34 | error analysis only, not an input |
| sediment thickness | GlobSed v3 (Straume et al., 2019) | in our region taken from Divins (2003) |
| crustal age | Seton et al. (2020) | missing on the continental margin (5.4% of labelled cells) |
| distance to coast | computed from the GEBCO land mask | great-circle distance |

From these we build 12 per-cell features for the tabular models: raw, band-passed (15–160 km) and
smoothed (σ = 5, 20, 50 km) gravity, east and north gravity gradients, raw and smoothed VGG, sediment,
age and distance to coast. Gravity is extracted with a 2° margin so that the band-pass filter has no edge
effects inside the study area. For the U-Net each example is a 64 × 64-cell (~31 km) patch of the same
grids.

**Reference only, never an input.** GEBCO_2026 elevation and its Type Identifier (TID) grid are used to
build the land mask, to measure leakage and as a reference score. Latitude, longitude and any surface
derived from the labels are also never model inputs.

## 3.3 Why GEBCO is only a reference

GEBCO already contains ship surveys like ours. Its TID grid marks **69%** of our labelled cells as
directly measured. Scored against our labels, GEBCO_2026 has an RMSE of 60 m on all labelled cells, 59 m
on directly measured cells and 102 m on the rest (seed 0 test tiles). For scale, global predicted
bathymetry has an RMS error of about 138 m (Harper & Sandwell, 2024) **[VERIFY]**. We read this as
"GEBCO is informed by these surveys", not as "GEBCO equals our labels". The error on cells that are not
directly measured is still low, so we cannot tell how much of it comes from regional grids built from
the same tracks.

## 3.4 The split

Neighbouring cells are almost identical, so a random cell split would put nearly the same locations in
the training and test sets. We therefore split geographically into **2° × 2° tiles**. Of the 143 tiles, 70
contain labels, with very uneven counts (106 to 127,000 labelled cells per tile).

- **Assignment.** Tiles go to train, validation and test so that about 70/15/15% of the *labelled cells*,
  not of the tiles, fall into each set (±1%). Validation and test must resemble train in depth: mean
  depth within 150 m and the share shallower than 1000 m within 2 percentage points. Without that
  constraint a pilot draw gave a test set 500 m shallower than train, with three times the shallow share.
- **Buffer.** Training cells within **16 km** of a validation or test tile are dropped. This is about the
  resolution of satellite gravity (10–15 km) and costs 7–10% of the training cells; 32 km would cost 15%
  on seed 0. The validation buffer goes beyond our original proposal, so that model selection does not
  leak either. The smallest distance from any kept training cell to a validation or test tile is 16.0 km.
- **Seeds.** Five tile assignments (seeds 0–4) were drawn and **frozen** in `splits/tiles.csv` at commit
  `2617c05`, before any model was trained. Seed 0 is the main split. Five further assignments (seeds
  5–9, `splits/tiles_confirm.csv`) were kept unused for confirming later choices. The tables are never
  rewritten after results are seen.
- **Normalisation** statistics come from training cells only.

![Data and split overview](../../figures/data_and_split_overview.png)

## 3.5 Evaluation rules

- All models use the same split and the same metrics: RMSE and MAE in metres, bias (prediction minus
  truth) and the share of cells within ±100 m. One shared function scores every model and refuses NaN
  predictions instead of skipping them.
- Model choices use validation tiles only. Test tiles give the final numbers.
- Seed-to-seed spread is large (±172 m for Baseline 1), so models are compared by **paired per-seed
  differences**. "Better" means better in every seed and by more than the spread.
- **Disclosure.** During development we looked at the test results of Baseline 1 for diagnosis. Every
  choice (ridge regularisation, LightGBM early stopping, the regional-trend variant) was made on
  validation only, and the frozen split was not changed.
