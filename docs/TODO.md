# Seeing the Seafloor from Space: TODO

**Who:** `S` = Sezer · `M` = Mert · `S+M` = both
To claim a task, put the letter in front of it: `- [ ] S: build tile split`. Tick it when done: `- [x]`.
`[GPU]` = needs the machine with enough VRAM for training.

**Golden rule:** once the train/val/test split is frozen, nobody changes it after seeing model results.

**Status 29 Nov:** the holdout (seeds 10–14) has been run once; results so far are in `docs/report_notes.md` (ordered by report section) and
`results/checkpoint_2026-11-21.md`; figures in `figures/`; per-seed numbers in `results/*.json`.

---

## Deadlines
- [x] Proposal: 23 Oct
- [x] Workshop slides: 26 Oct
- [ ] Progress report (5 pages + refs): **8 Dec**
- [ ] Final presentation: **22 Dec**
- [ ] Final report (9 pages + refs) + code: **31 Dec**

---

## Week 1 (9–15 Nov): data foundation
- [x] S: Agree the data contract: one file (`.npz` / `.parquet`) with feature columns, `depth`, `validfrac`, `land_mask`, `tile_id`, `lat`, `lon`. Write it in the README (now `docs/reproduce.md`, section "Data contract").
  - M: draft = `src/dataset.py` → `data/cells_480m.npz` (12 features, depth, validfrac, tid_measured, row/col, lat/lon; split roles via `src/split.load_roles`). S: reviewed and written up in the README.
- [x] M: Land mask: GEBCO elevation > 0 on the 480 m grid (`download_external.py` → `data/land_mask_480m.tif`)
- [x] M: Download GEBCO_2026 + TID grid (subset W −32, E −7, S 7, N 36), resample to the 480 m grid
- [x] M: Check what fraction of our labelled cells GEBCO's TID marks as "measured" → **69%**; GEBCO RMSE vs our labels 60 m (102 m on "not measured" cells)
- [x] M: Build the 2°×2° tile split: assign tiles 70/15/15, add a buffer zone, save `tile_id` per cell (`src/split.py`, `splits/tiles.csv`)
- [x] M: **Freeze the split** (commit it, note the commit hash in Decisions below)
- [x] M: Repo structure: `data/`, `src/`, `figures/`, `results/`, `splits/`, `docs/`, `experiments/` (no `notebooks/` yet)
- [x] M: README: what the project is, how to run with `uv sync` / `uv run` (`README.md`; `uv.lock` regenerated with scikit-learn, lightgbm, CUDA PyTorch, pytest)
- [x] M: Shared evaluation function: RMSE, MAE, bias, % within ±100 m (`src/evaluate.py`)

## Week 2 (16–22 Nov): features and baselines
- [x] M: Band-pass filtered gravity (15–160 km, from the 1′ grid with a 2° margin; `src/features.py`)
- [x] M: Horizontal gravity gradients (x, y) (`src/dataset.py`)
- [x] M: Multi-scale smoothed gravity (σ 5, 20, 50 km) (`src/dataset.py`)
- [x] M: Distance to coast (great-circle, from the GEBCO land mask)
- [x] M: Optional: sediment thickness (GlobSed v3) and crustal age (Seton et al. 2020) on the 480 m grid
- [x] M: Baseline 1: sounding trend (train labels only) + linear regression on band-pass gravity → test RMSE **653 ± 171 m** (`src/linear_baseline.py`)
- [x] M: Baseline 2: ridge regression on all features → **331 ± 76 m**
- [x] M: Baseline 3: LightGBM on all features → **363 ± 33 m** (`src/tabular_models.py`)
- [x] M: Reference: GEBCO score on test tiles, split by TID (`python -m src.evaluate`)

## Week 3 (23–29 Nov): CNN and first results
- [x] M: Patch dataset: 64×64 cells, normalisation from training tiles only (built on the fly in `src/cnn.py`)
- [x] M: [GPU] Small U-Net with masked loss (RTX 3060; direct, residual-on-ridge, + geology channels)
- [x] M: [GPU] First CNN training run + learning curves (`figures/results_cnn_learning_curves.png`)
- [x] M: Random split vs block split experiment (hypothesis 4 in the revised proposal): LightGBM's geographic RMSE is 6.5× its random-split RMSE, and the ranking flips (`src/split_comparison.py`)
- [x] M: Prediction vs truth maps on test tiles (`figures/results_error_maps.png`)
- [ ] S+M: Sanity check together: do the numbers make sense? (go through `docs/report_notes.md`)
- [x] M: Confirmation on fresh split seeds 5–9, plan committed first (`src/confirm.py`, report notes 7.9–7.10)

## Week 4 (30 Nov–8 Dec): progress report
Section drafts (Markdown, to paste into the LaTeX template) are in `docs/progress_report/`.
- [ ] Download the LaTeX template
- [x] S: Introduction + motivation (`docs/progress_report/01_introduction.md`)
- [x] S: Related work (Smith & Sandwell 1997, Harper & Sandwell 2024, Annan & Wan 2022, Tang et al. 2026) (`docs/progress_report/02_related_work.md`)
- [x] S: Data + split section (sensors, resolution, preprocessing, tile split) (`docs/progress_report/03_data_and_split.md`)
- [ ] Methods section (baselines + CNN)
- [ ] Preliminary results table + figures
- [ ] Workshop feedback and how we addressed it
- [x] S: Plan for the remaining weeks (`docs/progress_report/07_plan_remaining_weeks.md`)
- [ ] Proofread each other's sections
- [ ] **Submit by 8 Dec**

## 9–18 Dec: ablations and analysis
- [x] M: Input ablation (tabular): gravity → + VGG → + distance to coast → + sediment → + age (`src/ablation.py`). CNN: with / without geology, with / without sediment.
- [x] M: [GPU] Patch size ablation: 64 vs 128 (plan committed first). **Not confirmed**: 128 better in only 5/10 seeds; mean 301 vs 298 m (report notes 7.13)
- [x] M: Tabular (gradient boosting) vs CNN comparison (geology U-Net beats LightGBM 9/10 seeds; vs ridge only 6/10)
- [x] M: Repeat main results over tile assignments: seeds 0–4 + confirmation seeds 5–9, paired comparisons
- [x] M: Error analysis by terrain (seamount / slope / plain) using slope + roughness from true depth (H3): classes and plan committed first (`src/terrain.py`, `src/h3.py`). **H3 not confirmed**: VGG gain is larger on seamounts than on the plain in 8/10 seeds, but within the noise (report notes 7.11–7.12)
- [x] M: Error analysis by depth and sediment thickness (`src/error_analysis.py`): continental slope (< 2 km) and thick sediment (> 4 km) are hardest
- [x] M: Errors vs gravity error grid: ridge error rises from 311 m (< 1 mGal) to 483 m (> 4 mGal), partly confounded with slope (report notes 7.14)
- [ ] Error maps for each model (done for one seed-0 window; extend if needed)
- [x] M: Extra: Baseline 1 error vs distance to training data; tile-size sensitivity (`experiments/`)
- [x] M: Extra: leave-a-latitude-band-out stress test (`experiments/leave_region_out.py`): all models degrade (ridge 1.29×, U-Net 1.50×, Baseline 1 1.96×); ridge is the most robust (report notes 7.16, experiment log E18)
- [x] M: Extra: final holdout split seeds 10–14 reserved, unseen (`splits/tiles_holdout.csv`); use once, for any model changed from now on
- [x] M+S: Agree on and freeze the holdout protocol (`docs/holdout_protocol.md`): frozen 23 Nov (`c7344bc`), run once by M (`ced465e`); results in report notes 7.33
- [x] M: Extra: experiment log with expectation vs outcome for every experiment (`docs/experiment_log.md`)
- [x] M: Extra: GlobSed leakage check: read Straume et al. 2019; in our region GlobSed = Divins (2003), no bathymetry step described
- [x] S: S1 gravity-error-aware ridge / LightGBM (input and sample weight), seeds 0–9 (`docs/experiments_s.md`): no useful gain. Ridge + input +3.5 m (not confirmed); LightGBM + input +8.1 m (supported) but a shuffled column gives +9.7 m, so not attributable to gravity error; as a weight it hurts
- [x] S: S2 label-efficiency curve: skill vs share of training tiles (`docs/experiments_s.md`): ridge with 25% of the tiles (401 m) beats Baseline 1 with 100% (674 m) in 10/10 seeds (L1 confirmed); ridge is still improving at 50% (L2 not confirmed)
- [x] S: S3 coherence of predictions by wavelength, 15–120 km (`docs/experiments_s.md`): ridge 0.05–0.18 more coherent than Baseline 1 at 20–60 km (every seed in the east–west 128-cell bands, 5–8/10 elsewhere; not pre-registered), no skill below about 12 km; tracks cannot see above about 120 km
- [x] S: S4 sparse-sounding hybrid: ML prior + K soundings in the held-out tile (`docs/experiments_s.md`): 100 scattered soundings per tile cut ridge from 328 to 123 m (K1 confirmed, 10/10); one straight track only to 286 m
- [x] S: S5 survey planning inside a held-out tile (`docs/experiments_s.md`): with 4 legs per tile, legs chosen to cover it give 205 m vs 233 m for random legs (T1 confirmed, 10/10); weighting by MLP–ridge disagreement is worse (217 m, T2 not confirmed)
- [x] S: S6 closer Smith & Sandwell (1994) baseline, our version (`docs/experiments_s.md`): downward continuation + local slope gives 684 m vs 674 m for Baseline 1 (F1 not confirmed); ridge ahead by 356 m (F2 confirmed, 10/10)
- [x] S: S7 ensemble of ridge, LightGBM, 1×1 MLP and U-Net, weights fitted on validation (`docs/experiments_s.md`): 284 m vs 316 m for the single member chosen on validation (N1 not confirmed, 8/10) and 282 m for a two-MLP average (N2 not confirmed)

### Stretch goals (only if everything above is done)
- [ ] [GPU] Self-supervised gravity embeddings (masked autoencoder on all gravity patches) → linear probe + CNN init
- [x] M: ~~SatCLIP~~ location-feature ablation (does it help or just memorise?): SatCLIP is too coarse for our region, so we used our own sin/cos location features at 3 scales (`experiments/location_features.py`). Location helps only by interpolating from neighbours (ridge −64 m random split vs +5.5 m block split) and makes LightGBM unstable on unsurveyed tiles (experiment log E19)
- [x] M: Coarser target test to measure the resolution floor (`src/resolution.py`): ridge error stays 307 m with truth and prediction averaged over 15 km blocks (328 m at 480 m); true detail < 15 km is ~60 m RMS (a data property, not a share of the error) (report notes 7.15)
- [x] M: Second region (EMODnet, Aegean) transfer test (`experiments/aegean_prepare.py`, `experiments/aegean_transfer.py`; plan committed first). Transfer is weak for ridge / U-Net (~1.9–2.1 km RMSE, too deep; better than the uninformed constant in only 3/5 and 2/5 seeds); transfer LightGBM 731 m, mostly but not entirely via the missing-age pattern (E26); in-region models 440–620 m (experiment log E20)
- [x] M: Checks from an external review, each pre-registered (report notes 7.19–7.20, experiment log E21–E24):
  - geology only (`experiments/geology_only.py`): gravity + VGG add 307 m (ridge) / 243 m (LightGBM), 10/10
  - buffer 16 vs 32 km (`experiments/buffer_sensitivity.py`): ridge +2.4%, LightGBM +8.4%; ranking unchanged
  - VGG and seamount heights (`experiments/vgg_relief.py`): VGG helps LightGBM relief by 5 m (9/10, supported), hurts ridge; all models flatten seamounts
  - spline Baseline 1 (`experiments/spline_baseline.py`): −34.5 m vs linear, 10/10 (H2 confirmed in a controlled form)
  - citations of the review checked against the papers (report notes §12)
- [x] M: Further checks from a fourth review (plans committed first, `c446f47`; experiment log E25–E26):
  - spatial context vs pointwise correction (`experiments/context_vs_pointwise.py`): ridge + 1×1 MLP 286 m vs ridge + U-Net 298 m vs ridge 328 m (seeds 0–9); U-Net better than the 1×1 model in only 2/10 → not confirmed
  - shape census for an H3 follow-up (`experiments/feature_census.py`, true depth only): 365 seamounts/ridges with both flanks surveyed in 39 tiles; per-seed test groups as small as 1 tile (experiment log E27). Decision (22 Nov): the full follow-up is not run; thin groups and narrow features below gravity resolution. H3 stays at E14 + E23
  - seed-8 VGG inspection (`experiments/seed8_vgg.py`, exploratory): the worsening is spread over tiles (top 44%) and mostly amplifies existing bias (experiment log E28)
  - tile-level comparison (`experiments/tile_level.py`): 1×1 beats ridge in 40/59 tiles, U-Net beats 1×1 in 27/59 (experiment log E29)
  - Aegean age (`experiments/aegean_age.py`): no age 1396 m, flag only 940 m, age + flag 731 m → the missing-age flag explains most, not all, of the transfer skill

## 19–22 Dec: presentation
- [ ] Slides: problem, data, method, main results, strengths and weaknesses
- [ ] Rehearse with timing
- [ ] **Present on 22 Dec**

## 23–31 Dec: final report and code
- [ ] Abstract
- [ ] Introduction + motivation
- [ ] Related work
- [ ] Approach
- [ ] Experimental setup (reproducible split, sensors, time ranges, preprocessing, metrics)
- [ ] Results + error analysis
- [ ] Conclusions + future work
- [ ] References
- [ ] Final proofread
- [ ] Code: runs from scratch with `uv sync`, fixed random seeds, steps listed in README
- [ ] Make sure no `.tif` / `.nc` files are committed
- [ ] **Submit by 31 Dec**

---

## Decisions (write down why)
- Target resolution: ~480 m (12 × 40 m multibeam pixels)
- Label threshold: cells with ≥ 50% multibeam coverage (~3.0 M cells)
- Split: 2°×2° tiles, 70/15/15 of labelled cells (±1%), val/test depth-balanced to train, 16 km buffer around validation + test tiles (≈ satellite gravity resolution), seeds 0–4 with seed 0 as the main split. Frozen at commit: `2617c05`
- Patch size: 64×64 cells (~31 km)
- Inputs never used: lat/lon, raw GEBCO (leakage), and any label-derived surface as a model input
- Buffer 16 km rather than 32 km: about the resolution of satellite gravity; costs 7–10% of train cells (32 km would cost 15–19%)
- Gravity is extracted with a 2° margin so the 15–160 km band-pass has no edge effects inside the area
- Baseline 1 = Smith & Sandwell style: long-wavelength "sounding trend" from **train** labels only + k · band-pass gravity. A physical age–depth trend (GDH1) was tried and rejected on validation: labelled cells lie on 90–194 Ma crust, where GDH1 varies by only ~190 m
- All model choices on validation only (ridge alpha, LightGBM early stopping, U-Net early stopping). Test results of Baseline 1 were looked at for diagnosis (disclosed in the notes)
- Models are compared with **paired per-seed differences**; "better" = better in every seed and by more than the std. (Later refined into confirmed / supported / not confirmed: see `docs/reproduce.md`, "Rules we follow".)
- Confirmation seeds 5–9 live in `splits/tiles_confirm.csv`; `splits/tiles.csv` (seeds 0–4) is never rewritten (`build_tiles` refuses)
- GlobSed sediment is kept as an input: in our region it is the Divins (2003) seismic/drilling compilation (no bathymetry step). The sediment-free pipeline is reported as a robustness check
- Residual U-Net (predicts ridge's error) was added after the tabular results (disclosed). Its gain over ridge was not confirmed on seeds 5–9 (3/5, also 3/5 on seeds 0–4): report it as not confirmed, not as equivalence
