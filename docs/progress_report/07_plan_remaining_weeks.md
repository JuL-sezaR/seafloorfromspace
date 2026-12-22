# 7. Plan for the remaining weeks

> Draft for the progress report. Author: S. Source: `docs/TODO.md` and `docs/report_notes.md` sections 8–9.
> Dates are the course deadlines in `docs/TODO.md`.

## Where we stand

The data pipeline, the frozen split, the three baselines, the input ablation, the random-versus-block
comparison, the U-Net variants, a confirmation on fresh tile assignments and most of the error analysis
are done. Of our four hypotheses, H4 (random splits overestimate performance) depends on the model
(LightGBM's error under the geographic split is 6.5 times its random-split error, while ridge barely
changes: 331 against 340 m), H1 (machine learning beats the classical method) holds with geological inputs
but not with gravity alone, H2 (nonlinearity helps) depends on the inputs, and H3 (the vertical gravity
gradient's gain is larger on seamounts and ridges) is not confirmed. The holdout (seeds 10–14) has been run once: ridge beats the classical
method in all five assignments (380 against 748 m), and neither network's gain over ridge is confirmed.
Seven further follow-up experiments on seeds 0–9 (S1–S7, Section 5) are also done.

## 9–18 December: finishing the analysis

- **Error maps for each model.** We have them for seed 0: one window (`figures/results_error_maps.png`)
  and all its test tiles for three models (`figures/test_error_map_seed0.png`). We will extend them to the
  other seeds if the report needs them.
- **Open questions we will state, not hide.**
  - *GlobSed leakage.* We found no bathymetry-derived step in our region, but we cannot verify how the
    older isopach maps behind Divins (2003) were contoured in data gaps. We report the sediment-free
    pipeline (396 ± 46 m on seeds 0–4) as a robustness check next to the headline numbers.
  - *Crustal age as a location proxy.* Age correlates with depth with the opposite sign to cooling
    physics (+0.58), and 48% of LightGBM's split-gain importance is assigned to it (a share of training-loss
    reduction, not of RMSE). We will show results with and without it.
  - *U-Net versus ridge.* Its advantage was not confirmed (better in 3/5 seeds both during development and
    on fresh splits). We report it as not confirmed; we do not claim the two are equivalent.
- **Follow-up for H3 (done, 22 Nov, plan committed first).** A feature-scale relief metric on seamount
  cells: VGG gives LightGBM a small gain (5 m, 9/10 seeds) but not ridge, and every model flattens
  seamounts to a third to a half of their height.
- **Resolution floor (done).** With truth and prediction both averaged over 15 km blocks, ridge's error
  is still 307 m (328 m at 480 m), so substantial error remains at scales gravity resolves.
- **Label noise (partly checked).** Weighting training cells by their multibeam coverage gave no confirmed
  change for ridge or LightGBM. Cells with less coverage have higher error, but this cannot be separated
  from location. The effect of cruise or echosounder system (six systems over 35 years) is not quantified.

### Stretch goals

- Done (22 Nov): location features instead of SatCLIP (too coarse for our region); a coarser target for
  the resolution floor; transfer to the Aegean (EMODnet); a leave-a-latitude-band-out test; checks from an
  external review (geology only, 32 km buffer, spline classical method). See `docs/experiment_log.md`.
- Dropped: self-supervised gravity embeddings.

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
- The U-Net's advantage over ridge is not confirmed, so we may not be able to name a clear winner. We
  will say so.
