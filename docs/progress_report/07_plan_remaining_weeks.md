# 7. Plan for the remaining weeks

> Draft for the progress report. Author: S. Source: `TODO.md` and `docs/report_notes.md` sections 8–9.
> Dates are the course deadlines in `TODO.md`.

## Where we stand

The data pipeline, the frozen split, the three baselines, the input ablation, the random-versus-block
comparison, the U-Net variants, a confirmation on fresh tile assignments and most of the error analysis
are done. Of our four hypotheses, H4 (random splits overestimate performance) is strongly supported, H1
(machine learning beats the classical method) holds with geological inputs but not with gravity alone,
H2 (nonlinearity helps) depends on the inputs, and H3 (the vertical gravity gradient helps most on steep
features) is not confirmed.

## 9–18 December: finishing the analysis

- **Error maps for each model.** We have them for one window on seed 0 (`figures/results_error_maps.png`).
  We will extend them to the other seeds if the report needs them.
- **Open questions we will state, not hide.**
  - *GlobSed leakage.* We found no bathymetry-derived step in our region, but we cannot verify how the
    older isopach maps behind Divins (2003) were contoured in data gaps. We report the sediment-free
    pipeline (396 ± 46 m on seeds 0–4) as a robustness check next to the headline numbers.
  - *Crustal age as a location proxy.* Age correlates with depth with the opposite sign to cooling
    physics (+0.58) and LightGBM puts 48% of its gain on it. We will show results with and without it.
  - *U-Net versus ridge.* Its gain did not replicate on fresh splits, so we report the two as comparable.
- **Possible follow-up for H3.** Test it where the large-scale part is already handled, for example VGG
  added on top of the geology inputs or in the residual U-Net. This needs its own written plan before
  anything is run, as for the earlier pre-registered tests.
- **Limits we have not quantified yet.** The resolution floor (gravity resolves features of about 10–15
  km, the labels are 480 m) and label noise (six echosounder systems over 35 years, with cells not yet
  weighted by coverage).

### Stretch goals (only if everything above is done)

- Self-supervised gravity embeddings (masked autoencoder) as a linear probe and as CNN initialisation.
- A location-embedding ablation (SatCLIP): does it help, or does it only memorise?
- A coarser 1–2 km target, to measure the resolution floor.
- A second region (EMODnet, eastern Mediterranean or Aegean) as a transfer test.

## 19–22 December: presentation

Slides on the problem, data, method, main results, and strengths and weaknesses. Rehearse with timing.
Final presentation on **22 December**.

## 23–31 December: final report and code

Write the abstract, introduction, related work, approach, experimental setup, results with error
analysis, conclusions and references, then proofread. The code must run from scratch with `uv sync`, with
fixed random seeds and the steps listed in the README, and no `.tif` or `.nc` files may be committed.
Submission on **31 December**.

## Risks to the plan

- The remaining error sits on the continental slope and rise, where depth changes fast and satellite gravity
  is least accurate. More modelling may not change that.
- Ridge and the U-Net are close, so we may not be able to name a clear winner. We will say so.
- The stretch goals need GPU time and are the first things we drop.
