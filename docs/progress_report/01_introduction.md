# 1. Introduction and motivation

> Draft for the progress report (due 8 Dec). Author: S. Numbers come from `docs/report_notes.md`; the
> headline table uses all 10 tile assignments (seeds 0–4 plus the confirmation seeds 5–9). Items marked
> **[VERIFY]** have not been checked against the source and must not go into the report as fact.

Ships have measured only a small part of the ocean floor directly. For the rest, global maps estimate
depth from satellite altimetry: seafloor relief slightly changes Earth's gravity field, which appears as
bumps in the sea surface, so satellite-derived gravity can be turned into estimated depth (Smith &
Sandwell, 1997). Better seafloor maps matter for ocean circulation, tsunami modelling, habitats and
navigation.

Recent work shows that machine learning can improve these predictions (Harper & Sandwell, 2024; Annan &
Wan, 2022). But there is a catch in how they are evaluated. Global bathymetry products already merge
ship soundings into their grids, so scoring a model on cells the product has already seen says little
about how it will do where no ship has been. This project asks a narrower and harder question:

> **Can machine learning predict seafloor depth from satellite gravity more accurately than the classical
> linear gravity–depth method on regions that were held out from training, and which inputs contribute
> most?**

We study the Northwest African continental margin (9–34°N, 30–9°W). The labels are ship multibeam depths
on a 480 m grid (Tang et al., 2026), about 3.0 million labelled cells. The inputs are satellite gravity
(free-air anomaly and vertical gravity gradient) and geological covariates (sediment thickness, crustal
age, distance to coast). We split the region into 2° × 2° tiles, hold whole tiles out for validation and
test, and drop training cells within 16 km of them. GEBCO is used as a reference only, never as an input.

## What we have found so far

All numbers are test RMSE in metres on held-out tiles, mean ± standard deviation over 10 tile assignments.

| model | RMSE (m) |
|---|---|
| classical linear method (sounding trend + band-pass gravity) | 674 ± 140 |
| LightGBM, all features | 370 ± 41 |
| ridge, all features | 328 ± 63 |
| ridge + residual U-Net with geology channels | 298 ± 30 |

1. **How you evaluate decides what you conclude.** With a random cell split instead of the geographic
   split, LightGBM looks 6.5 times better (56 m instead of 363 m, seeds 0–4) and the model ranking changes.
   Neighbouring labelled cells differ by a median of only 3.8 m, so a random split leaks.
2. **Global products are not independent of our labels.** GEBCO_2026 marks 69% of our labelled cells as
   directly measured and scores 60 m RMSE against them, which is why we treat it as a reference only.
3. **Machine learning beats the classical method only with geological inputs.** With gravity alone the
   models score about 890–1060 m against 653 m for the classical method (seeds 0–4). With the covariates
   they roughly halve the error, and this held on fresh tile assignments.
4. **Spatial context helps less than it first appeared.** The U-Net has the lowest mean error, but its
   gain over ridge regression did not replicate on fresh splits, so we report the two as comparable.
5. **The vertical gravity gradient helps most on seamounts, but the effect is within the noise** (our
   third hypothesis is not confirmed).

These are preliminary: the U-Net hyperparameters were not tuned, and some choices (the residual U-Net, the geology
channels) were made after seeing earlier test results. We say this openly and checked those choices on
tile assignments nobody had looked at.

## Outline of this report

Section 2 reviews related work. Section 3 describes the data and the split. Sections 4 and 5 present the
methods and the preliminary results. Section 6 summarises the workshop feedback, and Section 7 lays out
the plan for the remaining weeks.
