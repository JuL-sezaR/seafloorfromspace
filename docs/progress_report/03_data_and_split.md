# 3. Data and evaluation split

> Draft for the progress report. Author: S; revised by M after an external review (22 Nov). Source: `docs/report_notes.md` sections 2–4 and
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

**What GEBCO is used for.** GEBCO_2026 depths and its Type Identifier (TID) grid are never model inputs.
GEBCO enters the inputs only through its land mask, from which distance to coast is computed. Otherwise
GEBCO is used to estimate the overlap with our labels and as a reference score. Latitude, longitude and
any surface derived from the labels are also never model inputs.

## 3.3 Why GEBCO is only a reference

GEBCO is compiled from ship surveys and other sources. Its TID grid records, per cell, the *type* of
source data (for example multibeam, single beam or predicted). It marks **69%** of our labelled cells as
based on direct measurements. TID does not say which cruise was used, so we cannot show that our cruises
are in GEBCO; we can only say that an overlap is likely. Scored against our labels, GEBCO_2026 gives:

| cells | GEBCO_2026 RMSE vs our labels |
|---|---|
| all labelled cells | 60.3 m |
| test tiles, seeds 0–4 | 60.1 ± 13.1 m |
| seed 0 test tiles, all cells | 76.5 m |
| seed 0 test tiles, TID "direct measurement" | 58.6 m |
| seed 0 test tiles, TID other | 101.7 m |

For scale, the global predicted bathymetry of Harper & Sandwell (2024) has an RMSE of 138 m. We read
this as "GEBCO is probably informed by these surveys", not as "GEBCO equals our labels". The error on
cells that are not marked as directly measured is still low, so we cannot tell how much of it comes from
regional grids built from the same tracks. Because of this possible overlap we report GEBCO as a separate
reference, never as a competing model.

## 3.4 The split

Neighbouring cells are almost identical, so a random cell split would put nearly the same locations in
the training and test sets. We therefore split geographically into **2° × 2° tiles**. Of the 143 tiles, 70
contain labels, with very uneven counts (106 to 127,000 labelled cells per tile).

- **Assignment.** Tiles go to train, validation and test so that about 70/15/15% of the *labelled cells*,
  not of the tiles, fall into each set (±1%). Validation and test must resemble train in depth: mean
  depth within 150 m and the share shallower than 1000 m within 2 percentage points. Without that
  constraint a pilot draw gave a test set 500 m shallower than train, with three times the shallow share.
  This choice also limits what the scores mean: the main evaluation measures depth-balanced geographic
  assignments within NW Africa. Wider spatial separation (whole latitude bands held out) and transfer to
  another region (the Aegean) are evaluated separately (Section 5).
- **Buffer.** Training cells within **16 km** of a validation or test tile are dropped. This is about the
  resolution of satellite gravity (10–15 km) and costs 7–10% of the training cells; 32 km would cost 15%
  on seed 0. The validation buffer goes beyond our original proposal, so that model selection does not
  leak either. The smallest distance from any kept training cell to a validation or test tile is 16.0 km.
- **Seeds.** Five tile assignments (seeds 0–4) were drawn and **frozen** in `splits/tiles.csv` at commit
  `2617c05`, before any model was trained. Seed 0 is the main split. Five further assignments (seeds
  5–9, `splits/tiles_confirm.csv`) were kept unused for confirming later choices. They are new
  assignments of the same 70 tiles, so they test whether results replicate on new block assignments.
  Five more (seeds 10–14) were reserved and used once, on 23 November, under a protocol frozen beforehand;
  37 of their 45 test tiles had been test tiles before. The tables are never rewritten after results are seen.
- **Normalisation** statistics come from training cells only.

![Data and split overview](../../figures/data_and_split_overview.png)

*Figure: labelled cells and the frozen 2° tile split for seed 0 (the main split), with the 16 km
buffer.*

## 3.5 Evaluation rules

- All models use the same split and the same metrics: RMSE and MAE in metres, bias (prediction minus
  truth) and the share of cells within ±100 m. One shared function scores every model and refuses NaN
  predictions instead of skipping them.
- Hyperparameters (ridge regularisation, LightGBM early stopping, the regional-trend variant of the
  classical method) were set on validation tiles only. Test tiles give the reported numbers.
- Seed-to-seed spread is large (standard deviation 171 m for the classical method on seeds 0–4), so
  models are compared by **paired per-seed differences**. Verdicts:
  - **confirmed:** better in every seed;
  - **supported:** better in all but one of 5 seeds (at least 8 of 10 when 10 seeds are used), and the
    mean paired gain is larger than the standard deviation of the paired differences;
  - **not confirmed:** anything else.
  The proposal's wording ("better in every seed and by more than the spread") is the strictest form; for
  each claim we report which level it reaches. Standard deviations across seeds describe the spread; they
  are not confidence intervals.
- **Disclosure.** During development we looked at test results on seeds 0–4, not only at validation:
  - the classical method's test results, for diagnosis;
  - the tabular and ablation test results, before designing the residual U-Net;
  - the first U-Net test results, before adding geology channels.
  The frozen split was never changed. Because of these choices, the main claims were re-tested, with
  verdict rules committed in advance, on seeds 5–9, which nobody had looked at.
