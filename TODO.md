# Seeing the Seafloor from Space: TODO

**Who:** `S` = Sezer · `M` = Mert · `S+M` = both
To claim a task, put the letter in front of it: `- [ ] S: build tile split`. Tick it when done: `- [x]`.
`[GPU]` = needs the machine with enough VRAM for training.

**Golden rule:** once the train/val/test split is frozen, nobody changes it after seeing model results.

---

## Deadlines
- [x] Proposal: 23 Oct
- [x] Workshop slides: 26 Oct
- [ ] Progress report (5 pages + refs): **8 Dec**
- [ ] Final presentation: **22 Dec**
- [ ] Final report (9 pages + refs) + code: **31 Dec**

---

## Week 1 (9–15 Nov): data foundation
- [ ] Agree the data contract: one file (`.npz` / `.parquet`) with feature columns, `depth`, `validfrac`, `land_mask`, `tile_id`, `lat`, `lon`. Write it in the README.
- [ ] Land mask: GEBCO elevation > 0 or a coastline file, on the 480 m grid
- [ ] Download GEBCO_2026 + TID grid for 9–34°N, 30–9°W, resample to the 480 m grid
- [ ] Check what fraction of our labelled cells GEBCO's TID marks as "measured" (leakage size, goes in the report)
- [x] M: Build the 2°×2° tile split: assign tiles 70/15/15, add a buffer zone, save `tile_id` per cell (`src/split.py`, `splits/tiles.csv`)
- [x] M: **Freeze the split** (commit it, note the commit hash in Decisions below)
- [ ] Repo structure: `data/`, `src/`, `figures/`, `notebooks/`, `results/`
- [ ] README: what the project is, how to run with `uv sync` / `uv run`
- [ ] Shared evaluation function: RMSE, MAE, bias, % within ±100 m (every model uses this one)

## Week 2 (16–22 Nov): features and baselines
- [ ] Band-pass filtered gravity (~15–160 km)
- [ ] Horizontal gravity gradients (x, y)
- [ ] Multi-scale smoothed gravity (e.g. 5, 20, 50 km)
- [ ] Distance to coast
- [ ] Optional: sediment thickness (GlobSed) and crustal age (Müller et al.) on the 480 m grid
- [ ] Baseline 1: linear regression on band-pass gravity
- [ ] Baseline 2: ridge regression on all features
- [ ] Baseline 3: gradient boosting (LightGBM / XGBoost) on all features
- [ ] Reference: GEBCO score on test tiles, split by TID (measured vs predicted cells)

## Week 3 (23–29 Nov): CNN and first results
- [ ] Patch dataset: 64×64 cells, gravity + VGG channels, normalisation from training tiles only
- [ ] [GPU] Small U-Net with masked loss (only labelled cells count)
- [ ] [GPU] First CNN training run + learning curves
- [ ] Random split vs block split experiment (hypothesis 3)
- [ ] Prediction vs truth maps on test tiles
- [ ] Sanity check together: do the numbers make sense?

## Week 4 (30 Nov–8 Dec): progress report
- [ ] Download the LaTeX template
- [ ] Introduction + motivation
- [ ] Related work (Smith & Sandwell 1997, Harper & Sandwell 2024, Annan & Wan 2022, Tang et al. 2026)
- [ ] Data + split section (sensors, resolution, preprocessing, tile split)
- [ ] Methods section (baselines + CNN)
- [ ] Preliminary results table + figures
- [ ] Workshop feedback and how we addressed it
- [ ] Plan for the remaining weeks
- [ ] Proofread each other's sections
- [ ] **Submit by 8 Dec**

## 9–18 Dec: ablations and analysis
- [ ] Input ablation: gravity → + VGG → + sediment/age
- [ ] [GPU] Patch size ablation: 64 vs 128
- [ ] Tabular (gradient boosting) vs CNN comparison
- [ ] Repeat main results over 3–5 tile assignments (mean ± std)
- [ ] Error analysis by terrain (seamount / slope / plain) using slope + roughness from true depth
- [ ] Error analysis by depth and sediment thickness
- [ ] Errors vs gravity error grid
- [ ] Error maps for each model

### Stretch goals (only if everything above is done)
- [ ] [GPU] Self-supervised gravity embeddings (masked autoencoder on all gravity patches) → linear probe + CNN init
- [ ] SatCLIP location-embedding ablation (does it help or just memorise?)
- [ ] Coarser target test (1–2 km) to measure the resolution floor
- [ ] Second region (EMODnet, E. Mediterranean / Aegean) transfer test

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
- Inputs never used: lat/lon, raw GEBCO (leakage)
- ...
