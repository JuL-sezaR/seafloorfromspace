# 1. Introduction and motivation

> Draft for the progress report (due 8 Dec). Author: S; revised by M after an external review (22 Nov).
> Numbers come from `docs/report_notes.md` and `docs/experiment_log.md`. The headline table keeps the
> development seeds (0–4) and the confirmation seeds (5–9) apart. Items marked **[VERIFY]** have not been
> checked against the source and must not go into the report as fact.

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
test, and drop training cells within 16 km of them. GEBCO depths are never a model input; GEBCO enters
only through its land mask, from which distance to coast is computed (Section 3.2).

## Hypotheses

The submitted proposal had three hypotheses. Its first one ("a nonlinear model beats linear regression on
band-pass gravity") mixes two effects: more inputs and nonlinearity. The revised proposal
(`docs/proposal.md`) splits it in two, which shifts the numbering. The revision was committed on 21 Nov
(`3d513e1`), before the split was frozen (`2617c05`) and before any model was trained.

| submitted proposal | this report |
|---|---|
| 1. a nonlinear model beats linear regression on band-pass gravity | **H1** ML on all inputs beats the classical method; **H2** with *identical* inputs, a nonlinear model beats a linear one (new) |
| 2. the vertical gravity gradient (VGG) helps most on seamounts and ridges | **H3** |
| 3. random splits give clearly lower errors than geographic block splits | **H4** |

A comparison is **confirmed** if one model is better in every seed, and **supported** if it is better in
all but one of 5 seeds (at least 8 of 10) and the mean paired gain is larger than the standard deviation of the paired
differences (Section 3.5). Otherwise it is **not confirmed**. These are the project's own decision rules,
fixed in advance; they are not statistical tests. All 10 tile assignments reuse the same 70 labelled
tiles, so they are not 10 independent validations.

## What we have found so far

**In one sentence:** off Northwest Africa, ridge regression combining gravity and geological inputs lowered
the mean RMSE of a simplified classical method from 674 m to 328 m on geographic block tests; the additional
gain from more complex models on the same inputs depended on the architecture and on the test region.

Test RMSE in metres on held-out tiles, mean ± standard deviation across tile assignments (descriptive
spread). Seeds 0–4 were used while the models were developed; seeds 5–9 were first used after the
designs were fixed. Seeds 10–14 (holdout) were run once, after the protocol was frozen.

| model | seeds 0–4 (development) | seeds 5–9 (after the design was fixed) | seeds 10–14 (holdout) |
|---|---|---|---|
| classical linear method (sounding trend + band-pass gravity) | 653 ± 171 | 695 ± 117 | 748 ± 46 |
| ridge, all features | 331 ± 76 | 325 ± 57 | 380 ± 21 |
| LightGBM, all features | 363 ± 33 | 377 ± 50 | 390 ± 133 |
| ridge + residual U-Net with geology channels | 285 ± 25 | 311 ± 32 | 352 ± 49 |
| *paired: ridge − classical* | *−322 (better in 5/5)* | *−370 (5/5): confirmed* | *−368 (5/5): confirmed* |
| *paired: U-Net − ridge* | *−46 (3/5)* | *−14 (3/5): not confirmed* | *−28 (4/5): not confirmed* |

Seeds 5–9 are new assignments of the same 70 labelled tiles, so they test whether results replicate on
new block assignments, not whether they transfer to a new region. Over all 10 seeds the means are 674,
328, 370 and 298 m (descriptive only).

The other metrics promised in the proposal, for the same models (mean over seeds; bias = prediction minus
truth, negative = too deep):

| model | MAE 0–4 | MAE 5–9 | MAE 10–14 | bias 0–4 | bias 5–9 | bias 10–14 | within ±100 m, 0–4 | 5–9 | 10–14 |
|---|---|---|---|---|---|---|---|---|---|
| classical linear method | 445 | 519 | 536 | −21 | +37 | +95 | 25% | 17% | 15% |
| ridge, all features | 243 | 253 | 288 | −14 | +6 | −11 | 28% | 26% | 25% |
| LightGBM, all features | 288 | 284 | 288 | −68 | −63 | +38 | 22% | 25% | 25% |
| ridge + residual U-Net with geology | 223 | 233 | 260 | −39 | −16 | +14 | 28% | 30% | 26% |

By MAE the U-Net beats ridge in 3/5 seeds in both groups, as by RMSE.

1. **How you evaluate can decide what you conclude (H4; depends on the model).** Under a random cell split, LightGBM scores 56 m
   instead of 363 m under our geographic split (seeds 0–4): its geographic RMSE is 6.5 times its
   random-split RMSE, while ridge barely changes
   (340 m vs 331 m). The model ranking flips. The two protocols differ in two ways at once (blocks and the
   16 km buffer), so this is a difference between evaluation protocols. Neighbouring labelled cells
   differ by a median of only 3.8 m, which is why a random split leaks.
2. **Global products are probably not independent of our labels.** GEBCO's Type Identifier (TID) grid
   marks 69% of our labelled cells as based on direct measurements, and GEBCO_2026 scores 60 m RMSE
   against all labelled cells. TID records the type of source data, not which cruise, so this makes an
   overlap with our surveys likely but does not prove it. We therefore use GEBCO as a separate reference
   only.
3. **ML beats the classical method only with geological inputs (H1).** With the covariates, ridge beats the classical method in all 10 tile assignments. Linear
   ridge is as good as or better than LightGBM with the same inputs (better in 8/10 seeds, not confirmed),
   so the tree model's nonlinearity adds nothing on top of ridge here (H2 depends on the inputs). With only gravity (and
   the VGG) the models score about 890–1060 m against 653 m for the classical method (seeds 0–4). Without gravity,
   the error with geology alone roughly doubles, so gravity is not redundant.
4. **The U-Net's advantage over ridge was not confirmed.** The residual U-Net has the lowest mean error,
   but it beat ridge in only 3 of 5 seeds both during development and on the fresh assignments, and its
   mean gain shrank from 46 m to 14 m once the design was fixed. We do not claim the two are equivalent:
   that would need an equivalence margin defined in advance.
   A follow-up on seeds 0–9 separated the two things the U-Net adds: a per-cell (1×1) correction with the
   same inputs and training reached 286 m against the U-Net's 298 m (U-Net better in 2/10 seeds), so
   spatial context did not add to a nonlinear per-cell correction here. On the holdout the per-cell correction
   again beat the U-Net (5/5 seeds, by 19 m on average), but its own gain over ridge was not confirmed (4/5).
5. **The VGG gain is slightly larger on locally elevated cells, but H3 is not confirmed.** For LightGBM,
   adding the VGG lowered RMSE by 3.8% on cells at least 100 m above their surroundings (topographic
   position index ≥ 100 m, our "seamount/ridge" class) and by 2.7% on the abyssal plain. The direction
   matched H3 in 8 of 10 seeds, but the mean difference was within the seed spread. The class selects
   locally elevated cells; we did not check that each is a geomorphological seamount or ridge. A later
   follow-up on the same seeds 0–9 (plan committed first) used a feature-scale metric. Relief is depth
   minus its ~10 km neighbourhood mean; amplitude is the least-squares slope of predicted on true relief
   (1 = right height). With VGG, LightGBM's seamount relief RMSE fell from 202 to 197 m (9/10 seeds) and
   its amplitude rose from 0.34 to 0.36. Across models and seeds the amplitude was 0.24–0.62.
6. **Scope checks give a more mixed picture.** When a whole latitude band is held out (one run per band),
   ridge and the U-Net have the same mean RMSE (427 vs 428 m), but ridge is better in the middle band
   (338 vs 425 m) and the U-Net in the north (436 vs 522 m). Transfer to a different sea (Aegean) is a
   separate test, reported separately (Section 5): transfer of ridge and the U-Net was weak.

These results are preliminary. The U-Net hyperparameters were not tuned. Two choices were made after
seeing test results on seeds 0–4: the residual U-Net (after the tabular test results) and its geology
channels (after the first U-Net test results). We say this openly and re-tested the main claims, with
verdict rules committed in advance, on seeds 5–9, which nobody had looked at.

## Outline of this report

Section 2 reviews related work. Section 3 describes the data and the split. Sections 4 and 5 present the
methods and the preliminary results. Section 6 summarises the workshop feedback, and Section 7 lays out
the plan for the remaining weeks.
