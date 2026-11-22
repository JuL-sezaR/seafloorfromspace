# Extra Experiments S1–S4 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement, pre-register, run and report four new experiments (gravity-error-aware models, label-efficiency curve, spectral coherence, sparse-sounding hybrid) on seeds 0–9.

**Architecture:** One script per experiment in `experiments/`, sharing a small helper module (`experiments/s_common.py`) that reproduces M's sampling and fitting exactly. Results go to `results/s*.json` through `save_runs`; plans and results live in `docs/experiments_s.md`. The plan section for each experiment is committed before its script is run.

**Tech Stack:** Python 3.14 in `.venv` (run with `.venv/Scripts/python`), numpy, scipy, scikit-learn, LightGBM, PyTorch (existing `src/cnn.py`), pytest, matplotlib.

**Spec:** `docs/superpowers/specs/2026-11-23-extra-experiments-design.md`

## Global Constraints

- Seeds 0–9 only (`SEEDS` 0–4 + `CONFIRM_SEEDS` 5–9). Seeds 10–14 (`HOLDOUT_SEEDS`) are never loaded.
- Verdict rule, paired per seed on test RMSE: confirmed = better in 10/10; supported = better in ≥ 8/10 and mean gain > std (ddof=1) of the paired differences; not confirmed = anything else.
- Choices (weight form, GP length scale) are made on validation tiles only.
- `FEATURES` in `src/dataset.py`, `src/split.py`, `splits/*.csv` and all existing `results/*.json` are not modified.
- No `.tif` or `.npz` file is committed (new `results/*.npz` is already gitignored).
- A plan section is committed and pushed **before** the experiment it describes is run.
- Commit after each finished file with a brief message; push to `origin/main`. `includeCoAuthoredBy` is already `false`.
- Run Python as `.venv/Scripts/python` from the repo root (`-m experiments.<name>`, `-m pytest …`).
- Verified baseline for any rerun: seed 0, ridge test RMSE 342.1 m, LightGBM 364.8 m, Baseline 1 912.7 m.

## Review Focus

1. **Seeds 10–14 loaded by mistake.** Expected: impossible. Test pins the shared seed list to 0–9.
2. **Gravity-error weights explode on the tail** (max 36.8 mGal, min 0.21). Expected: finite, clipped, mean 1. Pinned in Task 3.
3. **A dropped train tile leaks back in** (into Baseline 1's sounding trend, or by a fraction of 1.0 not reproducing M's result). Pinned in Task 4.
4. **A coherence band built from too few windows.** Expected: the band is reported with its window count and skipped under 30. Pinned in Task 5.
5. **Revealed soundings counted in the score, or K larger than the tile's labelled cells, or a singular GP matrix** from near-duplicate neighbouring cells. Pinned in Task 6.

## File Structure

| file | responsibility |
|---|---|
| `docs/experiments_s.md` | pre-registered plans, then results, for S1–S4 |
| `experiments/s_common.py` | seed list, verdict rule, M-identical sampling and fits |
| `experiments/s1_gravity_error.py` | S1 |
| `experiments/s2_label_efficiency.py` | S2 |
| `experiments/s3_coherence.py` | S3 |
| `experiments/s4_sparse_soundings.py` | S4 |
| `tests/test_experiments_s.py` | synthetic self-checks and the data-dependent reproduction checks |
| `TODO.md`, `docs/experiment_log.md` | one linking line each; S rows ticked at the end |

---

### Task 1: Pre-register the four plans

**Files:**
- Create: `docs/experiments_s.md`
- Modify: `TODO.md` (add S rows under "9–18 Dec"), `docs/experiment_log.md` (one line linking to the new file)

**Interfaces:** Produces the claim names the scripts must use: G1–G4 (S1), L1–L2 (S2), P1 (S3, descriptive), K1–K2 (S4).

- [ ] **Step 1:** Write `docs/experiments_s.md`: a header (author S; seeds 0–9; verdict rule; "plans committed before running"), then one section per experiment with **Question, Design, Claims, Expectation**, copied from the spec with these values pinned:
  - S1: input is `log(grav_err)`; weight forms `1/err` and `1/err²`, clipped to the 5th–95th percentile of the training weights, normalised to mean 1; bins `<1, 1–2, 2–4, >4` mGal.
  - S2: fractions `0.1, 0.25, 0.5, 1.0` of train tiles; models Baseline 1, ridge, LightGBM, ridge + 1×1 MLP; U-Net (secondary) seeds 0–4, fractions `0.25, 1.0`. L1 = ridge at 25% < Baseline 1 at 100% (project verdict rule). L2 = ridge at 50% within ±10 m of ridge at 100%: confirmed if 10/10 seeds, supported if ≥ 8/10, else not confirmed (decided here, before running).
  - S3: windows of 128 cells, east–west and north–south; bands `15–20, 20–30, 30–40, 40–60` km; a longer 256-cell east–west analysis for `60–120` km; a band with fewer than 30 windows is not reported. P1 is descriptive (ridge − classical coherence > 0.1 for 40–60 km, within 0.1 for 15–30 km).
  - S4: `K ∈ {0, 10, 30, 100, 300, 1000}`, patterns scatter and east–west track; GP length scale ∈ {5, 10, 20, 40, 80} km and noise ratio ∈ {0.01, 0.1, 1}, chosen on validation tiles at K = 100, one choice per pattern applied to all K. K1 = ridge + GP < ridge at K = 100 scatter (project verdict rule). K2 descriptive.
- [ ] **Step 2:** In `TODO.md` under "9–18 Dec" add four unticked rows `- [ ] S: S1 …`, `S2`, `S3`, `S4`, each pointing at `docs/experiments_s.md`. Append one line to `docs/experiment_log.md`: "S1–S4 (S's experiments): see `docs/experiments_s.md`."
- [ ] **Step 3: Verify** `git diff --stat` shows only these three files.
- [ ] **Step 4: Commit and push**

```bash
git add docs/experiments_s.md TODO.md docs/experiment_log.md
git commit -m "docs: pre-register S1-S4 (plans, claims, verdict rules) before any run"
git push origin main
```

---

### Task 2: Shared helpers

**Files:**
- Create: `experiments/s_common.py`, `tests/test_experiments_s.py`

**Interfaces — Produces:**
- `ALL_SEEDS: list[int]` = seeds 0–9.
- `verdict(d: np.ndarray) -> str` : `"confirmed" | "supported" | "not confirmed"`; `d > 0` means the claim holds in that seed.
- `load_table() -> tuple[np.ndarray, np.ndarray, dict]` : `(X float32 of FEATURES, y float64 depth, cells dict)` from `load_cells()`.
- `draw_samples(role_cells: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]` : `(tr, va, te)` index arrays, using `np.random.default_rng(seed)` for train then validation, `TRAIN_SAMPLE`/`VAL_SAMPLE` from `src.tabular_models`.
- `fit_ridge(X, y, tr, weights=None) -> Pipeline` : `make_ridge(0.01)`, `ridge__sample_weight` when weights given.
- `fit_lgbm(X, y, tr, va, seed, weights=None) -> LGBMRegressor` : `LGB_PARAMS`, early stopping 100 on `va`.

**Consumes:** `src.tabular_models.{make_ridge, sample, LGB_PARAMS, TRAIN_SAMPLE, VAL_SAMPLE}`, `src.dataset.{FEATURES, load_cells}`, `src.split.{SEEDS, CONFIRM_SEEDS, ROLE_*}`.

- [ ] **Step 1: Write failing tests** in `tests/test_experiments_s.py`:
  - `test_all_seeds_are_0_to_9`: `ALL_SEEDS == list(range(10))` and `not set(ALL_SEEDS) & set(HOLDOUT_SEEDS)`.
  - `test_verdict_rules`: `verdict(np.ones(10))=="confirmed"`; `verdict(np.array([1]*8+[-0.1]*2)*5.0)=="supported"`; `verdict(np.array([1,-1]*5))=="not confirmed"`.
  - `test_draw_samples_matches_tabular_models` (needs data): for seed 0, ridge fitted on `draw_samples` output has test RMSE `342.1 ± 0.05`.
- [ ] **Step 2:** Run `.venv/Scripts/python -m pytest tests/test_experiments_s.py -v`. Expected: FAIL (`ModuleNotFoundError: experiments.s_common`).
- [ ] **Step 3:** Implement the signatures above in `experiments/s_common.py`. `draw_samples` must call `sample(...)` for train first, then validation, with one shared `rng`, exactly as `src/tabular_models.py` does, so that a 100% run reproduces M's numbers.
- [ ] **Step 4:** Run the tests. Expected: all PASS.
- [ ] **Step 5: Commit and push**

```bash
git add experiments/s_common.py tests/test_experiments_s.py
git commit -m "experiments: shared helpers for S1-S4 (seeds 0-9, verdict rule, M-identical sampling)"
git push origin main
```

---

### Task 3: S1 gravity-error-aware models

**Files:**
- Create: `experiments/s1_gravity_error.py`
- Modify: `tests/test_experiments_s.py`, `docs/experiments_s.md` (append "S1 results")

**Interfaces — Produces:**
- `grav_err_at_cells(cells: dict) -> np.ndarray` : float32 values of `data/grav_error_480m.tif` at `cells["row"], cells["col"]`.
- `inverse_error_weights(err: np.ndarray, power: float, train_idx: np.ndarray) -> np.ndarray` : `err**-power`, clipped to the 5th–95th percentile of the weights at `train_idx`, normalised to mean 1 over `train_idx`; same length as `err`.
- `main()` : writes `results/s1_gravity_error.json` with runs `Ridge`, `Ridge + input`, `Ridge weighted`, `LightGBM`, `LightGBM + input`, `LightGBM weighted` (metrics per seed) and `claims` G1–G4.

**Consumes:** Task 2 helpers; `src.evaluate.{metrics, save_runs}`.

- [ ] **Step 1: Write failing tests:**
  - `test_weights_finite_clipped_mean_one`: synthetic `err` with values 0.21 to 36.8; `w = inverse_error_weights(err, 2.0, idx)` is finite, `w[idx].mean()` ≈ 1 (±1e-6), and `w.max()/w.min()` is below that of the unclipped weights.
  - `test_weights_handle_equal_errors`: constant `err` gives all weights equal to 1 (no NaN from zero spread).
- [ ] **Step 2:** Run both tests. Expected: FAIL.
- [ ] **Step 3:** Implement `grav_err_at_cells` and `inverse_error_weights`. The input feature is `np.log(err)` appended as a 13th column inside this script only.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:** Implement `main()`: per seed, `draw_samples`; choose `power ∈ {1, 2}` on validation RMSE (ridge and LightGBM separately); fit the six models; score all test cells; build claims G1–G4 with `verdict` on `rmse_baseline − rmse_variant`; print the descriptive RMSE gain by gravity-error bin and LightGBM's gain share for `grav_err`; call `save_runs("s1_gravity_error", runs, seeds=ALL_SEEDS, claims=claims, …)`.
- [ ] **Step 6: Verify** run `.venv/Scripts/python -m experiments.s1_gravity_error`. Expected: the plain Ridge and LightGBM seed-0 rows print 342.1 and 364.8, ten seeds finish, the JSON exists.
- [ ] **Step 7:** Append "S1 results" (table of mean ± std, the four verdicts, the bin table, importance share, and one line on whether the expectation held) to `docs/experiments_s.md`.
- [ ] **Step 8: Commit and push** (`git add` the script, tests, `results/s1_gravity_error.json`, the doc; message: `experiments: S1 gravity-error-aware ridge and LightGBM, results and verdicts`).

---

### Task 4: S2 label-efficiency curve

**Files:**
- Create: `experiments/s2_label_efficiency.py`
- Modify: `tests/test_experiments_s.py`, `docs/experiments_s.md`

**Interfaces — Produces:**
- `tile_grid(transform, shape) -> np.ndarray` : int64 grid of `src.split.tile_id` per cell (from `cell_lonlat` and `tile_corner`).
- `subset_train_tiles(role: np.ndarray, tiles: np.ndarray, seed: int, fraction: float) -> np.ndarray` : copy of `role` in which train cells of dropped tiles are set to the buffer role `3`; tiles are ordered by `np.random.default_rng(10_000 + seed).permutation` of the sorted train tile ids and the first `max(1, round(fraction·n))` are kept (nested across fractions); validation, test and unlabelled cells unchanged.
- `run_seed(seed: int, fraction: float, models: tuple[str, ...]) -> dict[str, dict]` : test metrics per model name (`"baseline1" | "ridge" | "lgbm" | "pointwise" | "unet"`) for one seed and fraction.
- `main(unet: bool = False)` : writes `results/s2_label_efficiency.json` with runs keyed `"<model> @ <fraction>"` and claims L1, L2.

**Consumes:** Task 2; `src.linear_baseline.fit_predict(depth, role, transform, g_bp)["sounding trend + k * g_bp"]`; `src.cnn.ridge_grid(cells, role_cells, seed, shape)` and `src.cnn.train_one("residual", seed, x_raw, depth, role, ridge, transform, device, cnn.MAX_EPOCHS, return_model=True, arch="pointwise"|"unet")`.

- [ ] **Step 1: Write failing tests** on a small synthetic `role`/`tiles` grid (no data needed):
  - `test_subset_fraction_one_is_identity`.
  - `test_subset_is_nested`: train cells kept at 0.25 ⊂ at 0.5 ⊂ at 1.0.
  - `test_subset_leaves_val_test_untouched`: cells with role 1, 2, −1 equal the input.
  - `test_dropped_tile_is_not_train`: no cell with role 0 lies in a dropped tile, and kept-tile train cells are unchanged.
- [ ] **Step 2:** Run them. Expected: FAIL.
- [ ] **Step 3:** Implement `tile_grid`, `subset_train_tiles` and `run_seed` (build `role` with `subset_train_tiles`, derive `role_cells = role[row, col]`, fit each requested model on it; Baseline 1 needs the full-grid `role`).
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:** Add a data-dependent test `test_fraction_one_reproduces_seed0` (ridge at fraction 1.0 on seed 0 has RMSE 342.1 ± 0.05, Baseline 1 912.7 ± 0.05) and run it. Expected: PASS.
- [ ] **Step 6:** Implement `main()`: loop seeds 0–9 and the four fractions over `run_seed`; `--unet` adds the U-Net for seeds 0–4 at fractions 0.25 and 1.0. Claims L1 (ridge@0.25 vs Baseline 1@1.0, `verdict`) and L2 (within ±10 m rule from `docs/experiments_s.md`). Descriptive slope per model.
- [ ] **Step 7: Verify** `.venv/Scripts/python -m experiments.s2_label_efficiency`; then `… --unet`. Expected: the 1.0-fraction rows equal M's saved values; JSON written.
- [ ] **Step 8:** Append "S2 results" to `docs/experiments_s.md` (curve table per model and fraction, L1, L2, one line vs expectation) and a figure `figures/s2_label_efficiency.png` (RMSE vs fraction, mean ± std).
- [ ] **Step 9: Commit and push** (`experiments: S2 label-efficiency curve, results and verdicts`).

---

### Task 5: S3 spectral coherence

**Files:**
- Create: `experiments/s3_coherence.py`
- Modify: `tests/test_experiments_s.py`, `docs/experiments_s.md`

**Interfaces — Produces:**
- `extract_windows(mask: np.ndarray, length: int, axis: int) -> np.ndarray` : `(n, 2)` int array of `(line, start)`; non-overlapping windows lying entirely in runs of consecutive `True` along `axis` (`axis=1` = east–west rows).
- `ensemble_coherence(pred: np.ndarray, truth: np.ndarray, dx_km: float) -> dict` : inputs `(n_windows, length)`; each window linearly detrended and Hann-tapered; returns `{"wavelength_km", "coherence", "gain", "n"}` over `rfft` bins excluding zero frequency, with `coherence = |ΣP·T*|² / (Σ|P|²·Σ|T|²)` and `gain = |ΣP·T*| / Σ|T|²`.
- `band_mean(res: dict, lo_km: float, hi_km: float, min_windows: int = 30) -> float | None` : mean coherence over wavelengths in `[lo, hi)`, `None` if `res["n"] < min_windows`.
- `main()` : writes `results/s3_coherence.json` and `figures/s3_coherence.png`.

**Consumes:** `data/depth_480m.tif` via `load_labels`; `src.cnn.ridge_grid`; `fit_predict` (Baseline 1); `results/predictions_seed0_test.npz` (keys `idx, baseline1, ridge, lgbm`, `idx` into the labelled-cell order of `load_cells()`); optionally `results/main_preds.npz` and `results/context_vs_pointwise_preds.npz` (keys `s{seed}_flat`, `s{seed}_{model}`, `flat` = raveled grid index of test cells) if M has shared them.

- [ ] **Step 1: Write failing tests:**
  - `test_coherence_of_identical_signals_is_one`: random `(40, 128)` array against itself gives coherence 1 (±1e-9) and gain 1.
  - `test_coherence_of_independent_noise_is_low`: two independent random arrays, 200 windows, mean coherence < 0.1.
  - `test_coherence_of_scaled_signal`: `pred = 0.5·truth` gives coherence 1 and gain 0.5.
  - `test_extract_windows_inside_runs`: a mask with runs of 130 and 100 on one row and `length=128` returns exactly one window, wholly inside the run.
  - `test_band_mean_skips_thin_bands`: `res["n"]=10` returns `None`.
- [ ] **Step 2:** Run them. Expected: FAIL.
- [ ] **Step 3:** Implement the four functions. `dx_km` per orientation: east–west `|transform.a|·111.32·cos(21.5°)`, north–south `|transform.e|·110.57` (study-area mean latitude; stated in the doc).
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:** Implement `main()`: seed 0 first (saved predictions → prediction grids with NaN elsewhere; only windows where both fields are finite), models Baseline 1, ridge, LightGBM, plus MLP and U-Net when M's files exist; then seeds 1–9 for ridge and Baseline 1 (recomputed). Bands `15–20, 20–30, 30–40, 40–60` km from 128-cell windows in both orientations; `60–120` km from 256-cell east–west windows. Print the number of windows per band. Evaluate P1 per seed as a boolean pair.
- [ ] **Step 6: Verify** run `.venv/Scripts/python -m experiments.s3_coherence`. Expected: window counts near the plan's (seed 0 east–west ≥128: about 377, ≥256: about 79); coherence in `[0, 1]` everywhere; figure and JSON written.
- [ ] **Step 7:** Append "S3 results" to `docs/experiments_s.md`: band table (mean coherence by model), window counts, P1 outcome, and the stated limit (no wavelengths above about 120 km).
- [ ] **Step 8: Commit and push** (`experiments: S3 coherence of predictions by wavelength, results`).

---

### Task 6: S4 sparse-sounding hybrid

**Files:**
- Create: `experiments/s4_sparse_soundings.py`
- Modify: `tests/test_experiments_s.py`, `docs/experiments_s.md`

**Interfaces — Produces:**
- `reveal_scatter(n_cells: int, k: int, rng: np.random.Generator) -> np.ndarray` : indices (into the tile's labelled cells) of `min(k, n_cells // 2)` cells chosen without replacement.
- `reveal_track(rows: np.ndarray, cols: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray` : indices of up to `k` consecutive labelled cells along one randomly chosen row (a run of at least `k` cells if any exists, otherwise the longest run); empty for `k == 0`.
- `gp_correct(xy_km: np.ndarray, resid: np.ndarray, query_km: np.ndarray, length_km: float, noise_ratio: float) -> np.ndarray` : posterior mean of a zero-mean RBF Gaussian process fitted to `resid` at `xy_km`, evaluated at `query_km`; signal variance `= var(resid)`, noise variance `= noise_ratio · var(resid)`, plus `1e-6·var` jitter; queries processed in chunks of 20,000; returns zeros when `xy_km` is empty.
- `main()` : writes `results/s4_sparse_soundings.json` with runs keyed `"<base> + GP | <pattern> | K=<k>"`, per-seed metrics, scores by distance bin, and claim K1.

**Consumes:** Task 2; `src.cnn.ridge_grid`; `fit_predict` (Baseline 1); `src.split.{load_roles, tile_id}`.

- [ ] **Step 1: Write failing tests:**
  - `test_gp_interpolates_noise_free_points`: with `noise_ratio=1e-8`, `gp_correct` at the training points returns `resid` to 1e-3 relative error.
  - `test_gp_zero_reveal_returns_zeros`.
  - `test_gp_survives_duplicate_points`: duplicated coordinates do not raise and return finite values.
  - `test_gp_reverts_to_zero_far_away`: a query 1000 km from all points returns ≈ 0.
  - `test_reveal_scatter_caps_k_and_has_no_duplicates`: `k` larger than half the cells is capped; indices are unique.
  - `test_reveal_track_is_one_contiguous_row`: all indices share one row and columns are consecutive; `k=0` is empty.
- [ ] **Step 2:** Run them. Expected: FAIL.
- [ ] **Step 3:** Implement the three functions (Cholesky with jitter; chunked cross-covariance).
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:** Implement `main()`: per seed, base predictions for test **and** validation tiles (ridge via `ridge_grid`, Baseline 1 via `fit_predict`); choose `(length_km, noise_ratio)` per pattern on validation tiles at K = 100 and fix it; then for each test tile, each K and pattern, reveal cells with a seeded `rng` (`default_rng(seed)`), correct, and score only **unrevealed** labelled test cells; also score by distance to nearest revealed cell (bins under 2, 2–5, 5–10, 10–25, over 25 km). K = 0 must equal the base RMSE. Claim K1 on `rmse(ridge) − rmse(ridge + GP | scatter | K=100)`. Descriptive: monotonicity in K, and the K at which Baseline 1 + GP first reaches ridge's K = 0 RMSE (or "not within 1000").
- [ ] **Step 6: Verify** run `.venv/Scripts/python -m experiments.s4_sparse_soundings`. Expected: K = 0 rows equal ridge (342.1 on seed 0) and Baseline 1 (912.7); no scored cell is a revealed cell (the script asserts it); ten seeds finish; JSON written.
- [ ] **Step 7:** Append "S4 results" to `docs/experiments_s.md` (RMSE vs K table for both patterns and both bases, distance-bin table, K1 verdict, the descriptive headline, and the "different task, never used for model selection" caveat) and a figure `figures/s4_sparse_soundings.png`.
- [ ] **Step 8: Commit and push** (`experiments: S4 sparse-sounding hybrid, results and verdicts`).

---

### Task 7: Close out

**Files:**
- Modify: `TODO.md`, `docs/experiments_s.md`

- [ ] **Step 1:** Tick the four S rows in `TODO.md` (`- [x] S: S1 …`) with one line of result each, using the verdicts as recorded.
- [ ] **Step 2:** Add a "Summary for the report" section to `docs/experiments_s.md`: four bullets, one per experiment, each with its verdict and number, plus the limits (S3 wavelength range; S4 is a different task).
- [ ] **Step 3: Verify** `.venv/Scripts/python -m pytest tests -q`. Expected: all tests pass (existing 51 plus the new ones); `git status` shows no `.tif` or `.npz` staged.
- [ ] **Step 4: Commit and push** (`docs: summarise S1-S4 results and tick TODO`).
