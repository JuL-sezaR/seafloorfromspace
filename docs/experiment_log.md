# Experiment log: question → expectation → result → meaning

One entry per experiment, in the order they were run (21 Nov 2026). It is written for the Discussion
section of the reports: **what we expected before running, and what actually happened.** Full numbers and
tables are in `docs/report_notes.md` (section numbers given as §). All RMSE values are test-set values in
metres on held-out 2° tiles unless stated otherwise.

"Expectation" is what we wrote or said **before** the run. Where an expectation was wrong, the entry says
so; those are often the most useful findings.

**Pre-registered** = plan and verdict rules were committed to git before the run:

| experiment | plan commit |
|---|---|
| confirmation seeds 5–9 | `4c743c4` |
| H3 | `79d4d83` |
| patch size | `e606217` |
| holdout seeds 10–14 (split built at `141894e`) | `c7344bc` |
| location features (E19) | `3d0b6af` |
| Aegean transfer (E20) | `6ed0bb6` |
| external-review checks (E21–E24) | `f8efd8a` |
| context vs pointwise (E25), Aegean age (E26) | `c446f47` |

**Stage of each experiment.** E1–E12 were developed on seeds 0–4. E13 was the first use of seeds 5–9. E14,
E15 and E21–E24 are follow-ups on seeds 0–9, which had already been looked at; their plans were committed
before they ran, but the seeds were not new. Seeds 10–14 were used once, on 23 Nov, under a
frozen protocol. "Confirmed" and "supported" are
the project's own decision rules fixed in advance (not statistical tests), and the 10 assignments reuse the
same 70 tiles, so they are not 10 independent field validations.

---

## E1. GEBCO as a reference (§3)
- **Question:** how much do global products already know about our labels?
- **Expectation:** GEBCO contains some of our surveys (proposal: "most likely").
- **Result:**
  - 69% of labelled cells are "directly measured" in GEBCO's TID; GEBCO RMSE vs our labels is 60 m.
  - On seed-0 test cells: 59 m on "measured" cells, 102 m on "not measured" cells.
- **Meaning:** the leakage is large and measured, not assumed. GEBCO can only be a reference, never an
  input or a fair competitor.

## E2. Baseline 1, classical linear method (§4, §7.1)
- **Question:** how good is a Smith & Sandwell style method (trend from soundings + k · band-pass gravity)
  on unsurveyed tiles?
- **Expectation:** a few hundred metres, the "physics method ML has to beat".
- **Result:** **653 ± 171 m**, much worse than expected.
  - The error grows with distance to the nearest training cell: 509 m at 16–30 km, 1164 m beyond 100 km.
  - With an oracle trend (cheating, diagnostic only) it is 275 m.
  - The gravity term gains only ~40 m; k = 12.8 m/mGal, close to the Bouguer value of ~14.
- **Meaning:** the classical method depends on nearby soundings for the long wavelengths. It collapses
  where there are none, which is exactly the use case.

## E3. Physical regional trend from crustal age (§7.2)
- **Question:** can a cooling-plate age–depth curve (GDH1) replace the sounding trend?
- **Expectation:** yes; thermal subsidence should give the regional depth without soundings.
- **Result:** worse on validation (711 vs 666 m), with a fitted coefficient of the wrong sign.
  - Labelled cells lie on 90–194 Ma crust (whole area 46–194 Ma), where GDH1 varies only ~190 m
    (5451–5640 m), while observed depth spans 0–5900 m. The rejection itself rests on validation RMSE.
  - corr(depth, age) = +0.58, opposite to the physics.
- **Meaning:** on this passive margin, depth is controlled by the margin structure, not plate age. Age acts
  as a location proxy.

## E4. Tile size sensitivity (§6.4, local exploration)
- **Question:** how much does the choice of tile size change the evaluation?
- **Expectation:** smaller tiles give lower RMSE because test cells are closer to training data.
- **Result** (Baseline 1):

  | tiles | RMSE |
  |---|---|
  | 2° | 651 ± 170 |
  | 1° | 493 ± 34 |
  | 0.5° | 492 ± 42 |

  The buffer cost rises from 8% to 35%.
- **Meaning:** as expected down to 1°, then a plateau. One evaluation choice moves RMSE by 160 m and the
  seed spread by 5×. The frozen split was not changed (golden rule).

## E5. Ridge and LightGBM, all features (§6.1)
- **Question:** do ML models with engineered features beat Baseline 1? Is the nonlinear model better (H2)?
- **Expectation:** both beat Baseline 1; LightGBM beats ridge.
- **Result:**

  | model | RMSE |
  |---|---|
  | ridge | 331 ± 76 |
  | LightGBM | 363 ± 33 |

  - Both beat Baseline 1 in 5/5 seeds.
  - **LightGBM is worse than ridge** (+32 m, worse in 4/5).
  - 48% of LightGBM's total split-gain importance (seed 0) is assigned to crustal age. This is a share of
    the training-loss reduction from tree splits, not a share of the RMSE improvement.
  - LightGBM stops after 39–398 trees.
- **Meaning:** H1 yes. H2 no with all inputs: trees memorise regions through age, while ridge uses it as a
  smooth trend.

## E6. Input ablation (§6.2)
- **Question:** which inputs carry the skill?
- **Expectation:** gravity carries most of it; VGG helps; the covariates add something.
- **Result:**

  | inputs | Ridge | LightGBM |
  |---|---|---|
  | gravity only | 1062 | 936 |
  | + VGG | 1018 | 904 |
  | + distance to coast | 867 | 732 |
  | + sediment | 460 | 404 |
  | + age | 331 | 361 |

  - **Gravity alone is worse than Baseline 1.**
  - Sediment gives the biggest gain: −330 to −410 m in 5/5 seeds.
  - With gravity-only inputs, LightGBM beats ridge in 5/5 seeds.
  - The all-input LightGBM is 361 m here and 363 m in E5. Same features, same train/validation samples and
    seeds, but a different column order; with column subsampling (`colsample_bytree` 0.8) the same seed
    then picks different columns, so per-seed values differ by up to 17 m. Ridge is identical in both.
- **Meaning:** the expectation was wrong. The skill comes from large-scale covariates, not from gravity.
  H1 holds only with covariates. H2 depends on the inputs.

## E7. Random vs block split, H4 (§6.3)
- **Question:** how optimistic is a random cell split?
- **Expectation:** clearly optimistic (proposal H4).
- **Result:**

  | model | block | random | block / random |
  |---|---|---|---|
  | LightGBM | 363 | 56 | **6.5×** |
  | Baseline 1 | — | — | 2.8× |
  | LightGBM, gravity only | — | — | 2.3× |
  | ridge | — | — | 1.0× (unchanged) |

  - The model ranking flips.
  - The random split also shows false precision: seed std < 2 m.
- **Meaning:** much stronger than expected. A random split would not only inflate the scores, it would pick
  the wrong model. Ridge is the control: it cannot memorise neighbours.

## E8. GlobSed leakage check (§7.4)
- **Question:** is the sediment gain a leak (thickness = basement − a bathymetry grid)?
- **Expectation:** possibly a leak, given the very large gain.
- **Result:** in our region GlobSed comes from Divins (2003): isopach maps, drilling and seismic profiles.
  The paper describes no bathymetry step for building the grid. GEBCO_2014 is only used later, in an
  analysis.
- **Meaning:** a direct leak is unlikely, so sediment stays as an input. A sediment-free pipeline is kept
  as a robustness check (E12).

## E9. U-Net direct and residual (§7.6)
- **Question:**
  - Does spatial context (64×64 patches of gravity + VGG) help?
  - Does a U-Net that corrects ridge's error help?
- **Expectation:** the CNN is the best model (proposal).
- **Result:**

  | model | RMSE | comparison |
  |---|---|---|
  | U-Net direct | 887 ± 121 | ≈ LightGBM with the same inputs |
  | U-Net residual (grav + VGG) | 340 ± 57 | vs ridge: +9 m, better in 3/5 |

  - Learning curves: the direct variant overfits in some seeds. The residual variant stays near the
    "ridge alone" reference: little left to learn.
- **Meaning:** the expectation was wrong. Spatial context alone does not fix the long-wavelength problem.

## E10. Residual U-Net + geology channels (§7.7)
- **Question:** does the U-Net help when it also sees the geology maps around each cell?
- **Expectation:** yes. **[DISCLOSE]** This was chosen after E9's test results.
- **Result:** 285 ± 25 m, the lowest mean and the smallest spread.
  - vs ridge: −46 m, better in 3/5.
  - vs LightGBM: −78 m, better in 5/5.
- **Meaning:** promising, but chosen after seeing test results, so it needed confirmation (E13).

## E11. Learning curves (§7.6)
- **Question:** why does the U-Net early-stop so soon?
- **Expectation:** overfitting everywhere.
- **Result:**
  - Direct: overfitting only in some seeds.
  - Residual: no overfitting; training error barely falls either.
  - Residual + geology: training error falls to ~165 m while validation stops at epochs 2–8, so some
    memorisation.
- **Meaning:** the earlier blanket "overfitting" remark was corrected. The residual problem is lack of
  signal, not overfitting.

## E12. Sediment-free pipeline (§7.8)
- **Question:** do the conclusions survive without GlobSed?
- **Expectation:** ridge without sediment at ~400–460 m. (This was argued from a wrong reference: ablation
  set D *contains* sediment; there was no "age without sediment" set. The error was noticed and corrected.)
- **Result:**

  | model | RMSE |
  |---|---|
  | ridge, no sediment | 462 ± 131 |
  | U-Net, no sediment | 396 ± 46 |

  - U-Net vs ridge: −66 m, better in 4/5.
  - U-Net vs Baseline 1: −257 m, better in 5/5.
  - Sediment helps in every seed, on average by 130 m (ridge) and 111 m (U-Net).
- **Meaning:** the conclusions hold without sediment. The absolute numbers depend on it.

## E13. Confirmation on fresh split seeds 5–9 (pre-registered, §7.9–7.10)
- **Question:** which seed 0–4 findings replicate on unseen splits?
- **Expectation:** C1–C6 as listed in the plan.
- **Result:**

  | claim | verdict | pooled, 10 seeds |
  |---|---|---|
  | C1 ridge < Baseline 1 | **confirmed** | 10/10 |
  | C3 U-Net + geology < LightGBM | **supported** | 9/10 |
  | C5 U-Net without sediment < Baseline 1 | **supported** | 9/10 |
  | C2 U-Net + geology < ridge | **not confirmed** | 6/10 |
  | C4 same, without sediment | **not confirmed** | 7/10 |
  | C6 ridge < LightGBM | **not confirmed** | 8/10 |

- **Meaning:** the U-Net's edge over ridge was partly forking paths. Report it as not confirmed, not as
  equivalence.

## E14. H3 by terrain class (pre-registered, §7.11–7.12)
- **Question:** does VGG help most on seamounts/ridges?
- **Expectation:** yes (proposal H3).
- **Design** (`src/terrain.py`, classes from the TRUE depth, fixed before any model error by class):
  - slope from central differences; roughness = std of depth in a 5×5-cell (~2.4 km) window;
    TPI = depth − mean depth in a 21×21-cell (~10 km) window (≥ 100 labelled cells);
  - **seamount/ridge:** TPI ≥ 100 m (2.7% of labelled cells);
  - **slope/canyon:** slope ≥ 2° and not seamount/ridge (17.1%);
  - **abyssal plain:** slope < 0.5° AND roughness < 15 m AND |TPI| < 30 m (34.1%);
  - **other:** everything else (46.1%), not used in the H3 statistic.
  - Gain per class G_c = (RMSE without VGG − RMSE with VGG) / RMSE without VGG; D = G_seamount − G_plain.
- **Result:**
  - LightGBM, relative gain from VGG: seamounts +3.8%, plain +2.7%. D > 0 in 8/10 seeds, but mean D
    (0.010) < std (0.058).
  - Ridge: seamounts +9.2%, plain −3.6%, D > 0 in 7/10.
- **Verdict:** **not confirmed.**
- **Meaning:** the direction is right but the effect is within the noise. Gravity-only models are dominated
  by large-scale error (see E16).

## E15. Patch size 64 vs 128 (pre-registered, §7.13)
- **Question:** does seeing ~61 km instead of ~31 km help the residual + geology U-Net?
- **Expectation:** yes, because the patch could see more of the margin structure.
- **Result:** 301 vs 298 m. Patch 128 is better in only 5/10 seeds. **Not confirmed.**
- **Scope:** this tested one 128×128 setting against 64×64 (same training budget); it does not rule out
  other large-patch settings.
- **Meaning:** the larger context tried adds nothing transferable. The large scales are already in the ridge base and
  the geology channels.

## E16. Where the models fail: depth, sediment, gravity error (§7.14, descriptive)
- **Question:** where is the remaining error?
- **Expectation:** steep and complex terrain.
- **Result** (ridge, 10 seeds):
  - by depth: 693 m at < 1 km and 558 m at 1–2 km, vs 251–317 m in the deep basin;
  - by sediment: > 4 km gives 398 m, < 0.5 km gives 267 m;
  - by gravity error: rises from 311 m (< 1 mGal) to 483 m (> 4 mGal), partly confounded with slope.
- **Meaning:** the error is concentrated on the continental slope and rise.

## E17. Resolution floor (§7.15, descriptive)
- **Question:** how much error is detail that satellite gravity cannot see (< 10–15 km)?
- **Expectation:** a large part. Earlier in discussion we said "300 m is partly a resolution floor".
- **Design:**
  - A: RMS of (true depth − its own Gaussian low-pass at wavelength L), on labelled cells with enough
    labelled neighbours (smoothing weight > 0.2). This describes the data, not a model.
  - B: truth and prediction both averaged over k×k-cell blocks of test cells; a block counts if ≥ 25% of
    it is test cells; each block has equal weight. So the cell set and the weighting change with the
    block size, unlike the 480 m RMSE, where each cell has equal weight.
- **Result:**
  - A: detail shorter than 15 km has an RMS of **~60 m**.
  - B: ridge's RMSE of 15 km block means is **307 m** (480 m cells: 328 m).
- **Meaning:** **the expectation was wrong.** Even with truth and prediction both averaged over 15 km
  blocks, ridge's error stays at 307 m, so there is substantial prediction error at coarse scales. (60 m
  and 328 m are different quantities: 60 m is a property of the truth, 328 m is a model error. We did not
  show that the first is an independent part of the second, so 60²/328² ≈ 3% is not an "explained" or
  "unavoidable" share of the error.)

## E18. Leave a latitude band out (descriptive)
- **Question:** what happens when a whole region (south / middle / north third) has no training data at
  all, i.e. extrapolation instead of scattered test tiles?
- **Expectation:** errors clearly higher than on the main split for all models, most for Baseline 1 and for
  models leaning on location-like inputs (age).
- **Design:** `experiments/leave_region_out.py`, `results/leave_region_out.json`.
  - 3 folds; each holds out one band (test 28–37% of labelled cells).
  - Validation = random 2° tiles of the rest; 16 km buffer around the band and the validation tiles.
  - One run per fold, so the result is descriptive.
- **Result:** test RMSE, mean over the 3 bands vs the main block split:

  | model | south 8–16N | middle 16–24N | north 24–34N | mean | main split | ratio |
  |---|---|---|---|---|---|---|
  | Baseline 1 | 1457 | 991 | 1386 | **1278** | 653 | 1.96 |
  | Ridge (all) | 419 | 338 | 522 | **427** | 331 | 1.29 |
  | LightGBM (all) | 500 | 485 | 518 | **501** | 363 | 1.38 |
  | U-Net residual + geology | 422 | 425 | 436 | **428** | 285 | 1.50 |

  - Large systematic biases appear, e.g. the middle band is predicted too deep by every model: ridge −195
    m, LightGBM −374, U-Net −270.
  - The 3-band means of ridge and U-Net are almost equal (427 vs 428 m), but the better model changes by
    band: ridge in the middle (338 vs 425 m), U-Net in the north (436 vs 522 m), about equal in the south
    (419 vs 422 m). One run per band.
- **Meaning:**
  - As expected, every model gets worse when a whole region is missing. Baseline 1 roughly doubles.
  - LightGBM degrades more than ridge (1.38 vs 1.29), in line with E5 (age as location).
  - **Not expected:** the U-Net degrades the most (1.50×). Its mean equals ridge's (428 vs 427 m), but the
    equal means hide a band-to-band reversal (above).
  - Ridge has the smallest degradation ratio (1.29×).
  - For the report: put the per-band table in the main text; the mean alone hides the reversal.

## E19. Location features: location effect or memorisation? (pre-registered, §7.17)
- **Question:** if the models are given location directly, do they learn a transferable location effect
  or memorise places?
- **Expectation:**
  - fine location helps under a random split (L1);
  - it does not help under the block split (L2);
  - coarse location might help under the block split (L3, open).
- **Result** (`results/location_features.json`): paired RMSE change from adding location features
  (negative = helps):

  | added | block, ridge | block, LightGBM | random, ridge | random, LightGBM |
  |---|---|---|---|---|
  | coarse (+ raw lat/lon) | +5.5 (5/10, std 68) | **−57.2** (8/10, **std 87**, range −181 … +120) | **−64.0 (5/5)** | −6.9 (5/5) |
  | medium | +10.1 (5/10) | −3.7 (6/10) | −6.6 (5/5) | −5.9 (5/5) |
  | fine | 0.0 | −7.3 (8/10, std 10) | −0.2 | −3.3 (5/5) |

- **Verdicts:**

  | claim | verdict | note |
  |---|---|---|
  | L1 random split, fine helps LightGBM | **confirmed** | only −3 m |
  | L2 block split, fine does not help LightGBM | **not confirmed** | it helped slightly, −7 m in 8/10, about one std |
  | L3 block split, coarse helps ridge | **not confirmed** | |
  | L3 block split, coarse helps LightGBM | **not confirmed** | large mean gain, but std > mean |

- **Meaning:**
  - **Location helps only where neighbours are in training.** Ridge gains −64 m from coarse location under
    the random split (5/5) but nothing under the block split. That is spatial interpolation, and it does
    not transfer to unseen tiles.
  - **For tree models, raw lat/lon gives an unstable regional effect.** LightGBM with coarse location (which
    includes raw lat/lon) is better on average under the block split (313 vs 370 m). But the per-seed
    change ranges from −181 to +120 m. It helps when a test tile resembles its surroundings and hurts when
    it does not, so it cannot be relied on for unsurveyed regions.
  - **Our "fine" features were a weak memorisation probe.** 20–50 km sinusoids repeat, so they cannot
    single out a place. LightGBM already memorises under the random split through the feature values
    (56 m without any location), so the fine features add ~nothing either way. Design limitation: in
    hindsight, raw coordinates are the stronger memorisation probe for trees, and they sat inside the
    "coarse" set.
  - **For the report:** this supports the rule of never using lat/lon as inputs. Location information
    either does not transfer (ridge) or makes the error depend on luck (LightGBM).

## E20. Transfer to a second region: Aegean Sea (pre-registered, `docs/report_notes.md` §7.18)

**Question:** do models trained off NW Africa work in a different sea?

**Expectation:**
- Transfer is clearly worse than training in the region: the Aegean is shallow, tectonically active and
  on continental crust, crustal age is missing there, and GlobSed in the Mediterranean is coarse.
- Transfer may not even beat a constant Aegean mean.
- Gravity + VGG + coast-only models may transfer better than all-feature models.

**Design:**
- **Labels:** EMODnet DTM 2024, tile F7, no-GEBCO version, survey cells only (not interpolated, has
  soundings and a CDI survey id), block-averaged to the NW Africa cell size.
- **Region:** 23.25–29 E, 34–41 N.
- **Transfer models:** trained once on NW Africa seed 0 (fixed models).
- **In-region references:** trained on 1° Aegean tiles, seeds 0–4, retrained for each seed.
- **Same test cells:** every model, transfer and in-region, is scored on the same Aegean test cells of
  each seed. For the transfer models the ± only reflects which cells are tested; for in-region models it
  also includes retraining.
- **Labels are survey cells only:** EMODnet interpolation flag 0, number of soundings > 0, CDI survey id
  present; interpolated cells are excluded. Cells ≥ 50% covered, as in NW Africa.
- **Missing inputs** (share of labelled cells): crustal age 93.5% in the Aegean vs 5.4% in NW Africa;
  sediment 3.4% vs 0.2%. Ridge (and the ridge base of the U-Net) fills them with the training median plus
  a 0/1 missing flag (for transfer: the NW Africa median); LightGBM handles NaN natively; the U-Net gets
  0/1 missing-mask channels.
- Note: the Aegean cells are ~480 m like NW Africa.

**Data as built:**
- 584,110 labelled Aegean cells (27% of the grid).
- Depth −2 to −4468 m; median −1225 m, vs −3767 m in NW Africa.
- Crustal age is missing on 93.5% of the labelled cells. Where present it is 289–321 Ma, far outside the NW
  Africa labelled-cell range of 90–194 Ma.

**Result** (`results/aegean_transfer.json`): test RMSE on the Aegean 1° tiles, seeds 0–4.

| model | RMSE | bias |
|---|---|---|
| **Transfer (trained on NW Africa only)** | | |
| ridge (all) | 1913 ± 485 | −1616 |
| ridge (grav + VGG + coast) | 1905 ± 87 | −1844 |
| U-Net residual + geology | 2067 ± 570 | −1413 |
| LightGBM (grav + VGG + coast) | 1377 ± 241 | −1022 |
| **LightGBM (all)** | **731 ± 137** | −335 |
| constant = NW Africa mean | 2174 | −1969 |
| **In-region (trained in the Aegean)** | | |
| **LightGBM** | **440 ± 74** | |
| U-Net residual + geology | 468 ± 75 | |
| ridge | 520 ± 140 | |
| Baseline 1 | 618 ± 105 | |
| constant = Aegean mean | 1026 ± 106 | |

**Pre-registered verdicts:**

| claim | verdict | detail |
|---|---|---|
| A1 in-region ridge < transfer ridge | **confirmed** | −1393 m |
| A2 transfer ridge < NW Africa mean | **not confirmed** | 3/5 |
| A3 transfer ridge < Aegean mean | **not confirmed** | +887 m, as expected |
| A4 transfer U-Net < transfer ridge | **not confirmed** | +154 m |
| A5 transfer ridge, gravity + VGG + coast < all features | **not confirmed** | both fail equally |

**Descriptive (not pre-registered):** transfer LightGBM (all) vs the Aegean-mean constant: −296 m, better in
5/5. vs in-region Baseline 1: +112 m, worse in 3/5.

**Descriptive, per seed (not pre-registered):** wins against the two constants (NW Africa mean: uses no
Aegean information; Aegean train mean: uses Aegean labels):

| transfer model | better than NW Africa mean | better than Aegean mean |
|---|---|---|
| ridge (all) | 3/5 | 0/5 |
| U-Net residual + geology | 2/5 | 0/5 |
| ridge (grav + VGG + coast) | 4/5 | 0/5 |
| LightGBM (grav + VGG + coast) | 5/5 | 0/5 |
| LightGBM (all) | 5/5 | 5/5 |

**Meaning:**
1. **Transfer of the linear and CNN models is weak.** On average they beat the uninformed NW Africa
   constant (ridge 1913, U-Net 2067 vs 2174 m), but not consistently (3/5, 2/5), never the Aegean-mean
   constant, and they stay far from in-region training (520, 468 m).
   - They keep NW Africa's depth level: bias −1400 to −1850 m, i.e. they predict the Aegean too deep, as if
     it were the 3.7 km-deep Atlantic.
   - Gravity + VGG + coast alone does not fix it (A5). The gravity-to-depth relation learned off NW Africa
     carries that region's mean depth with it.
2. **Transfer LightGBM (all) looks reasonable (731 m, better than the Aegean mean in 5/5); the missing-age
   pattern is a strong candidate explanation, not a demonstrated one.**
   - In NW Africa, cells without crustal age are the continental margin, with median depth −1407 m (vs
     −3860 m where age is known).
   - LightGBM learned "age missing → shallow". In the Aegean, 93.5% of cells lack age, so it predicts
     margin-like depths, close to the Aegean median of −1225 m.
   - Between LightGBM (all, 731 m) and LightGBM (grav + VGG + coast, 1377 m) both age AND sediment
     change. **E26 isolates age:** without age 1396 m, with only an "age missing" flag 940 m, with age
     731 m. The flag explains most, but not all, of the gain (the pre-registered rule says "not
     supported" for the flag-only explanation). Gravity is not shown to contribute nothing: the
     gravity + VGG + coast LightGBM beats the uninformed constant in 5/5 seeds.
3. **With local labels, everything works again:** LightGBM 440, U-Net 468, ridge 520, Baseline 1 618 m. The
   in-region ranking resembles NW Africa's.
4. **For the report:** transfer from one margin to a different tectonic setting was weak.
   - Part of the apparent skill may come from proxies (missing crustal age); this is a candidate
     explanation that a run without age would test.
   - Predicted bathymetry from satellite gravity needs regional calibration from soundings: the same
     reason Baseline 1 needs nearby soundings (E2).

## E21–E24. Checks from an external review (plans committed first, `docs/report_notes.md` §7.19)

Follow-up experiments on seeds 0–9, which had already been examined: not a fresh confirmation.

| exp | question | expectation |
|---|---|---|
| E21 | given geology, how many metres does satellite gravity add? | positive, smaller than the sediment gain |
| E22 | does a 32 km buffer change the results? | < ±5% RMSE change; same ranking |
| E23 | does VGG get seamount/ridge heights right (relief, amplitude)? | open |
| E24 | does a spline gravity–depth relation beat the linear one in Baseline 1? | small gain at most |

**Results** (block split seeds 0–9, paired per seed; files `results/geology_only.json`,
`buffer_sensitivity.json`, `vgg_relief.json`, `spline_baseline.json`):

| exp | result | verdict vs expectation |
|---|---|---|
| E21 | geology only: ridge 634.9 ± 115.6 vs all 328.0 ± 63.4 → gravity + VGG add **307 m** (10/10); LightGBM 612.8 ± 66.4 vs 369.8 ± 40.5 → **243 m** (10/10) | G-ridge and G-lgbm **confirmed**; as expected, smaller than the 330–410 m that sediment added |
| E22 | 32 km vs 16 km buffer, identical test cells: ridge 336.1 vs 328.0 (+8.0 m, **+2.4%**); LightGBM 400.8 vs 369.8 (+31.0 m, **+8.4%**, worse in 9/10) | ridge inside ±5%, LightGBM outside; ranking (ridge < LightGBM) unchanged |
| E23 | seamount/ridge relief RMSE, LightGBM: 202 m without VGG → 197 m with (−5.3 m, 9/10); amplitude 0.34 → 0.36 (9/10). Ridge: 187 → 198 m (VGG worse, 0/10); amplitude 0.40 → 0.35. Relief r = depth − its mean over a 21×21-cell (~10 km) window of test cells (same for truth and prediction); amplitude = Σ r_pred·r_true / Σ r_true² on seamount/ridge test cells (least-squares slope through the origin): 1 = predicted relief has the true height on average, 0.35 = about a third | V1 **supported** for LightGBM (primary), **not confirmed** for ridge |
| E24 (designed 22 Nov, after seeds 0–9 were examined; spline settings fixed in the plan commit `f8efd8a`: 10 quantile knots, cubic, linear extrapolation, ridge penalty 1e-3; not tuned; same trend, cells and input as the linear version) | Baseline 1 with spline f(g_bp): 639.6 ± 139.5 vs linear 674.2 ± 140.3 → **−34.5 m** (10/10) | S1 **confirmed**; a small gain (5%), as expected |

1. **Gravity carries real information beyond geology** (E21). Without gravity, both models are ~2× worse.
   The sediment + age + coast-distance layers are not doing all the work.
2. **The 16 km buffer is mostly adequate** (E22). LightGBM loses more than ridge when nearby train cells
   are removed: it relies more on near neighbours, so its 16 km score is slightly optimistic. Ridge's is not.
3. **All models flatten seamounts** (E23). Amplitude 0.24–0.62: predicted relief is a third to a half of the
   true relief. VGG helps LightGBM a little (consistent with E9/§7.12) but hurts ridge, whose linear
   use of VGG adds noise. Profile (`figures/results_vgg_profile.png`, seed 0): a ~1 km high, <1 km wide
   pinnacle is missed by every model; a broad ~5 km wide hill is followed only as a gentle bump; the
   ridge prediction has the right smooth shape but is ~800 m too deep.
4. **Nonlinearity helps even in the classical method** (E24), when everything else is held fixed. The
   gain (35 m) is small next to the trend error that dominates Baseline 1 (E2, E17).

## E25. Spatial context vs a pointwise correction (plan committed first, `docs/report_notes.md` §7.21)
- **Question:** does the residual U-Net gain from seeing neighbouring cells, beyond what a nonlinear
  correction of the same inputs at the cell itself gives?
- **Expectation:** the pointwise model gets at least half of the U-Net's gain over ridge; U-Net < pointwise
  (K1) not confirmed. K3 (context helps more on seamounts) open.
- **Design:** ridge + 1×1 MLP (34,945 parameters) vs ridge + residual U-Net (1,929,569), same channels,
  target, patches, loss and early stopping; seeds 0–9 (follow-up on examined seeds).
- **Result** (`results/context_vs_pointwise.json`, seeds 0–9):

  | model | parameters | RMSE | MAE | bias | ±100 m |
  |---|---|---|---|---|---|
  | ridge | — | 328.0 ± 63.4 | 248 | −4 | 27% |
  | ridge + pointwise MLP (1×1) | 34,945 | **286.3 ± 50.1** | 217 | −19 | 31% |
  | ridge + residual U-Net | 1,929,569 | 297.8 ± 30.2 | 228 | −27 | 29% |

  - Per seed, RMSE(pointwise) − RMSE(U-Net): −36 −27 −32 +5 −3 −40 −6 −4 +50 −23 (U-Net better in 2/10).
  - **K1** U-Net < pointwise: **not confirmed** (−11.5 m on average, i.e. the pointwise model is lower).
  - **K2** pointwise < ridge: +41.8 m, better in 7/10: **not confirmed**.
  - **K3** context gain larger on seamounts than on the plain: D > 0 in 6/10, mean 0.09 < std 0.25:
    **not confirmed**. On seamount/ridge cells both corrections are equal (399 vs 399 m, ridge 539 m);
    on the plain the pointwise model is lower (227 vs 243 m, ridge 245 m).
  - Mean gain over ridge: pointwise 41.8 m, U-Net 30.2 m (share 1.38).
  - The U-Net rerun reproduced the earlier per-seed numbers exactly (difference 0 m in all 10 seeds).
- **Verdict by the rule fixed in advance:** K1 not confirmed and share ≥ 0.5 → the U-Net's (unconfirmed)
  gain over ridge is available without spatial context. In these runs the pointwise correction is as good
  or better on average, with a larger seed spread (± 50 vs ± 30 m) and 7/10 wins over ridge.
- **Matches the expectation** (share ≥ 0.5, K1 not confirmed); the share above 1 was not expected.

## E26. Aegean: the missing-age pattern (plan committed first, `docs/report_notes.md` §7.22)
- **Question:** is the transfer LightGBM's 731 m in the Aegean due to the "age missing" pattern?
- **Expectation:** flag only ≈ age + flag, both clearly better than no age.
- **Design:** NW Africa seed-0 LightGBM with (a) no age, (b) only an "age missing" flag, (c) age as is;
  same Aegean test cells, seeds 0–4.
- **Result** (`results/aegean_age.json`; transfer LightGBM trained on NW Africa seed 0, Aegean seeds 0–4):

  | age information | NW Africa test (seed 0) | Aegean RMSE | Aegean bias | per seed |
  |---|---|---|---|---|
  | no age | 413 | 1396 ± 507 | −961 | 1781 838 844 1738 1777 |
  | flag only | 414 | 940 ± 104 | −584 | 992 787 954 1063 906 |
  | age + flag (= E20) | 365 | **731 ± 137** | −335 | 645 788 888 793 540 |

  - Setup check: "age + flag" reproduces E20's 731 m.
  - **A6** flag only < no age: +455 m, 4/5 (seed 2: −111) → **supported**.
  - Age values beyond the flag: RMSE(flag only) − RMSE(age + flag) = +210 m (per seed +347 −1 +67 +271
    +366), more than the 100 m allowed by the plan.
  - **Rule fixed in advance → the missing-age explanation is NOT supported** in its strict form ("the
    flag alone explains the skill"). The flag accounts for 455 m of the 665 m gap between "no age" and
    "age + flag" (68%); the remaining 210 m comes with the age values.
  - Mean prediction on Aegean cells where age is missing: −2552 (no age), −2021 (flag only), −1666 m
    (age + flag); Aegean median depth −1225 m.
- **Note, not tested:** 93.5% of Aegean cells have no age, so the extra 210 m probably comes from how the
  NW Africa model is built when it can use age values (its NW Africa test RMSE is 365 vs 414 m), not from
  Aegean age values. This is a candidate reading only.
- **Expectation was partly wrong:** the flag helps a lot (as expected), but it does not match the full
  model.

## E27. Shape census for an H3 follow-up (descriptive, true depth only; no model errors)
- **Question** (suggested by a fifth review): how many seamounts/ridges have both flanks surveyed, so that
  the VGG gain could be split by feature width and steepness?
- **Design** (`experiments/feature_census.py`):
  - features = connected regions of TPI ≥ 100 m (≥ 4 cells); peak = shallowest cell;
  - cross-section through the peak, perpendicular to the region's long axis, ±15 km;
  - both flanks measured = on each side ≥ 70% surveyed, a half-height crossing reached with no gap > 2
    cells, height ≥ 100 m;
  - width = distance between the half-height crossings; steepness = 75th percentile of cell slope between
    them; groups split at the medians.
- **Result** (`results/feature_census.json`, `figures/feature_census.png`):
  - 2,981 TPI ≥ 100 m regions; rejected: 1,275 too small, 1,269 a side < 70% surveyed, 51 height < 100 m,
    17 no crossing / gap, 4 too few slope values.
  - **365 features with both flanks measured, in 39 of the 70 labelled tiles.**
  - Width at half height: median 3.4 km (10th–90th percentile 1.4–10.5 km); steepness median 9.0°
    (4.6–18.0°); height median 291 m. Widths are quantised in ~0.48 km steps (the cell size).

  | group (median split) | features | tiles | test features per seed 0–9 (test tiles) |
  |---|---|---|---|
  | narrow-steep | 122 | 32 | 26(8) 23(4) 22(6) 30(7) 23(7) 35(6) 10(3) 25(5) 14(5) 23(4) |
  | wide-steep | 60 | 20 | 12(3) 16(4) 16(5) 13(3) 10(2) 16(5) 1(1) 7(3) 3(2) 22(5) |
  | narrow-less steep | 77 | 22 | 12(5) 16(3) 11(5) 11(4) 17(3) 11(4) 4(3) 11(4) 8(2) 20(3) |
  | wide-less steep | 106 | 25 | 22(5) 19(3) 18(6) 20(4) 12(3) 16(5) 9(3) 9(5) 6(3) 22(5) |

  - Example profiles were checked by eye: narrow pinnacles are captured well; some "wide-less steep"
    features are bumps on a regional slope.
- **Feasibility facts (no interpretation of model results):**
  - per seed, the smallest group (wide-steep) has 1–22 test features in 1–5 test tiles (seed 6: 1 feature
    in 1 tile);
  - the same 365 features recur across the 10 seeds (39 tiles in total), so the effective sample is
    the tiles;
  - every "narrow" feature is ≤ 3.4 km wide at half height, below the ~10–15 km that satellite gravity
    resolves.

## E28. Seed 8: why VGG made seamount/ridge cells worse (exploratory error inspection)
- **Status:** exploratory, not a hypothesis test. Seed 8 was chosen after E14 showed VGG raising the
  LightGBM (gravity-only) RMSE on seamount/ridge cells by ~121 m there. Suggested by a sixth review.
- **Design** (`experiments/seed8_vgg.py`): the two E14 LightGBM models of seed 8 retrained exactly as
  `src/h3.py` (reproduced: 943.9 and 1,064.6 m); per test tile: cells, RMSE, mean signed error (prediction
  − truth) and the tile's share of the total increase in squared error; a profile through the cell with
  the largest increase in the top tile.
- **Result** (`results/seed8_vgg.json`, `figures/seed8_vgg_profile.png`):

  | tile | seamount/ridge cells | RMSE without VGG | with VGG | bias without | bias with | share of the increase |
  |---|---|---|---|---|---|---|
  | −24E10N | 2,578 | 978 | 1,140 | +837 | +963 | 44% |
  | −20E8N | 1,120 | 723 | 957 | +446 | +674 | 22% |
  | −18E28N | 2,513 | 758 | 856 | −472 | −556 | 20% |
  | −18E20N | 418 | 2,211 | 2,302 | −2,202 | −2,293 | 9% |
  | 5 other tiles | 1,656 | | | | | 5% |

  - The worsening is spread over several tiles: the top tile has 44%, the top three 86%.
  - In 7 of 9 tiles VGG enlarges the existing bias in the same direction (too shallow → shallower, too
    deep → deeper); the two exceptions are small (37 and 101 cells).
  - Profile (tile −24E10N): the gravity-only model is already 1–2.5 km too shallow along the row; with VGG
    it predicts a ~2 km high feature at 0–8 km where the multibeam shows bumps of ~200 m on a regional
    rise.
- **Reading (descriptive only):** in seed 8 the VGG model mainly amplified large existing offsets of the
  gravity-only model across several tiles, rather than mis-shaping one feature. This does not test H3.

## E29. Tile-level comparison of ridge, ridge + 1×1 MLP, ridge + U-Net (descriptive)
- **Question** (suggested by a sixth review): does the mean advantage spread over many test tiles or come
  from a few large ones?
- **Design** (`experiments/tile_level.py`): E25 test predictions (seeds 0–9; the E25 rerun that saved them
  reproduced every number exactly). Each distinct 2° test tile counted once: its repeats over seeds are
  pooled (RMSE over all its test cells). 59 distinct test tiles (1–5 occurrences each); 55 have ≥ 2,000
  test cells per occurrence.
- **Result** (`results/tile_level.json`, `figures/tile_level.png`; difference = RMSE(a) − RMSE(b), negative
  = a better):

  | pair (a vs b) | a better in (all 59 tiles) | median per-tile diff | tile-equal mean | a better in (55 tiles ≥ 2,000 cells) | cell-weighted diff |
  |---|---|---|---|---|---|
  | 1×1 vs ridge | 40/59 | −36.6 | −52.8 | 38/55 | −42.1 |
  | U-Net vs ridge | 36/59 | −18.4 | −31.4 | 34/55 | −33.4 |
  | U-Net vs 1×1 | 27/59 | +7.6 | +21.5 | 26/55 | +8.7 |

- **Reading (descriptive only):** the 1×1 model's advantage over ridge is spread over most tiles (40/59).
  U-Net vs 1×1 is close to an even split by tiles (27/59 for the U-Net); the 1×1 model's lower mean comes
  with a median per-tile difference of only 7.6 m.

## E30–E36. Robustness and remaining analyses (plan committed first, `docs/report_notes.md` §7.26)
Follow-ups on seeds 0–9 / 0–4; holdout untouched.

| exp | question | expectation |
|---|---|---|
| E30 | is E25's U-Net vs 1×1 result just training randomness? | training-seed std 5–20 m; conclusion robust (≥ 4/5 splits) |
| E31 | which main differences are clear at tile level (cluster bootstrap)? | ridge–classical, spline–linear, gravity value: yes; U-Net vs 1×1 / ridge: no |
| E32 | does label quality (validfrac) matter? | error a bit higher at low validfrac; weighting < 1% change |
| E33 | do the untuned networks change with tuning (validation only)? | < 15 m; E25 conclusion unchanged |
| E34 | how does each model's error grow with distance to training data? | rises for all, fastest for the classical method |
| E35 | which inputs does each model rely on? | sediment, coast distance for ridge; age for LightGBM |
| E36 | what does a predicted map look like next to GEBCO? | presentation figure |
| E37 | at what window size does context stop helping (1×1, 3×3, 7×7, 15×15, U-Net)? | 3×3 ≈ 1×1; worse with larger windows; 15×15 worse than 1×1 (R1 supported) |
| E38 | does the 1×1 MLP do well because its inputs carry pre-computed context? (ridge base on per-cell values only) | U-Net recovers more than the 1×1 MLP (C1, C2 supported) |
| E39 | Bayesian comparison with a ±10 m ROPE: better, equivalent or undecided? | big gains "better"; U-Net vs 1×1 undecided |
| E40 | where is the model applicable (area of applicability), and is the error higher outside? | < 10% of test cells outside; AOA1 supported |
| E41 | do 90% conformal intervals (calibrated on validation tiles) cover 90% of test cells? | mean ~90%, varies by seed; CF1 not met, CF2 met or close |
| E42 | how accurate is the product map against GEBCO-measured soundings that are not in our compilation? | ridge ~300–400 m, worse outside the AOA and on the shelf |

Results of E37–E42: see the E30–E36 results block above (E34, E36b, E37–E42 tables).

**Results** (follow-ups on seeds already examined):

**E30 training randomness** (`results/init_seeds.json`; splits 0–4 × training seeds +0/+100/+200; +0 reproduces E25):

| split | 1×1 MLP (3 training seeds) | U-Net (3 training seeds) | 1×1 − U-Net, mean |
|---|---|---|---|
| 0 | 237.7 258.1 266.1 | 273.8 257.3 249.2 | −6.1 |
| 1 | 250.0 252.5 244.9 | 277.1 244.1 301.6 | −25.1 |
| 2 | 267.8 285.2 249.6 | 300.2 298.2 264.3 | −20.1 |
| 3 | 324.8 340.9 344.5 | 319.5 377.5 332.9 | −6.6 |
| 4 | 251.4 233.4 254.1 | 254.5 272.1 278.6 | −22.1 |

- 1×1 better (mean over training seeds) in 5/5 splits → **E25 conclusion robust** (rule ≥ 4/5); 10/15
  individual runs.
- Training-seed std per split: 1×1 11.6 m, U-Net 20.9 m (std of split means 37.8 and 33.2 m).
- 1×1 beats ridge in 15/15 runs; U-Net in 11/15.

**E31 tile bootstrap** (`results/bootstrap_tiles.json`; 59 distinct test tiles, all occurrences of a tile over
seeds 0–9 kept together, 2,000 resamples, pooled RMSE):

| difference (a − b) | m | 95% interval | excludes 0 | expectation |
|---|---|---|---|---|
| ridge − classical | −351.5 | [−435.8, −274.2] | yes | yes ✓ |
| spline − linear | −33.7 | [−49.0, −20.5] | yes | yes ✓ |
| ridge − ridge (geology only) | −308.6 | [−385.3, −222.6] | yes | yes ✓ |
| LightGBM − ridge | +39.2 | [−21.8, +96.4] | no | — |
| 1×1 − ridge | −42.1 | [−79.8, −9.0] | yes | — |
| U-Net − ridge | −33.4 | [−69.9, −1.6] | yes (borderline) | no ✗ |
| U-Net − 1×1 | +8.7 | [−10.0, +28.6] | no | no ✓ |

- The intervals do not include training randomness (E30) or similarity between neighbouring tiles; the
  U-Net − ridge interval is treated as borderline and no claim rests on it.

**E32 label noise** (`results/label_noise.json`):
- Test RMSE by validfrac (seeds 0–9 pooled): 0.50–0.60: ridge 451, 1×1 392, U-Net 409, classical 1017 m;
  ≥ 0.95 (95% of test cells): ridge 328, 1×1 286, U-Net 295, classical 667 m. Not separable from location.
- Weighting by validfrac: W1 ridge −0.26 m (2/10) and W2 LightGBM +5.5 m (6/10): **not confirmed**.

**E33 tuning on validation** (`results/tuning.json`; mean validation RMSE, seeds 0–4):
- U-Net: default 339.4, base 16 357.3, base 64 345.0, lr 3e-4 343.0, lr 3e-3 349.3 → **default**.
- 1×1: default 324.9, width 64 341.7, width 256 339.2, 2 layers 348.1, 4 layers 338.3, lr 3e-4 338.8,
  lr 3e-3 329.8 → **default**. Phase 2 not needed; E25 unchanged.

**E35 input importance** (`results/importance.json`; validation cells, seeds 0–9):
- Grouped permutation importance (RMSE increase): LightGBM age +527, gravity +374, sediment +231, coast
  +110, VGG +21 m. Ridge's numbers (gravity +3,260, VGG +2,722 m) are inflated by large, opposite-signed
  coefficients on correlated gravity features (grav_s20 +7,897, grav −7,497 m per std), so they are not a
  measure of contribution; for ridge the ablation (E6, E21) is the evidence.

**E36 prediction map** (`figures/prediction_map.png`, `results/prediction_map.json`): ridge on all labelled
cells, 1.3 M ocean points. RMS difference from GEBCO 338 m on surveyed and 582 m on unsurveyed points
(ridge 132 m deeper on average there); > 1 km deeper in the north-west corner far from any survey, and
systematic differences along the shelf edge. Agreement with GEBCO is not accuracy; the measured test error
is shown separately (E36b, seed-0 test-error map).

**E34 distance to training data** (`results/distance_error.json`; distance = horizontal distance from a test cell to
the nearest training multibeam cell of the same seed, km at 21.5 N; RMSE pooled over all cell-split observations
of seeds 0–9, each weighted equally. E2's 1,164 m for > 100 km was seed 0 only, classical method, other bands):

| distance | cell-split obs. | distinct cells | distinct tiles | classical | ridge | LightGBM | 1×1 | U-Net |
|---|---|---|---|---|---|---|---|---|
| 16–30 km | 619,758 | 410,845 | 59 | 429 | 338 | 320 | 261 | 266 |
| 30–50 km | 896,776 | 612,430 | 59 | 552 | 329 | 363 | 278 | 285 |
| 50–100 km | 1,802,667 | 1,220,019 | 58 | 702 | 337 | 380 | 293 | 307 |
| ≥ 100 km | 1,149,609 | 830,847 | 56 | 845 | 328 | 394 | 315 | 318 |

- The 1×1 MLP is lowest in every band; its advantage over ridge shrinks from 77 to 13 m. Ridge's band means
  (328–338 m) do not show that distance has no effect within tiles.

**E36b seed-0 test-error map** (`figures/test_error_map_seed0.png`): measured error on the seed-0 test tiles,
classical 912.7 m, ridge 342.1 m, 1×1 237.7 m, with train/validation/test tile outlines.

**E37 receptive-field sweep** (`results/receptive_field.json`; mean test RMSE, seeds 0–9):

| window | parameters | RMSE | better than 1×1 in |
|---|---|---|---|
| 1×1 (E25) | 35k | 286.3 | — |
| 3×3 | 42k | 296.6 | 3/10 |
| 7×7 | 338k | 292.9 | 3/10 |
| 15×15 | 929k | 304.6 | 1/10 |
| U-Net (E25) | 1.93M | 297.8 | 2/10 |

- **R1** (15×15 worse than 1×1): +18.3 m, worse in 9/10, but mean < std → **not confirmed**. No window beats
  1×1; window size and parameter count change together.

**E38 local-only ridge base** (`results/local_base.json`; mean test RMSE, seeds 0–9):

| | full base (E25) | per-cell base only |
|---|---|---|
| ridge | 328.0 | 402.8 |
| + 1×1 MLP | 286.3 | 342.7 |
| + U-Net | 297.8 | 338.3 |

- **C1** U-Net < 1×1 with the local base: +4.4 m, 5/10 → not confirmed. **C2** 1×1 loses more: +15.9 m, 7/10 →
  not confirmed. The explanation "the 1×1 MLP does well because its inputs carry pre-computed context" is
  **not supported** by the rule. The pre-computed context matters for all models (40–75 m).

**E39 Bayesian correlated t-test, ROPE ±10 m** (`results/bayes_rope.json`; P(a better) / P(equivalent) /
P(b better)):

| a − b | mean | probabilities | decision |
|---|---|---|---|
| ridge − classical | −346.1 | 0.998 / 0.001 / 0.001 | a better |
| spline − linear | −34.5 | 0.955 / 0.042 / 0.004 | a better (undecided with ROPE ±20) |
| ridge − ridge (geology) | −306.9 | 1.000 / 0.000 / 0.000 | a better |
| LightGBM − ridge | +41.8 | 0.078 / 0.105 / 0.817 | undecided |
| 1×1 − ridge | −41.8 | 0.883 / 0.083 / 0.034 | undecided |
| U-Net − ridge | −30.2 | 0.757 / 0.152 / 0.091 | undecided |
| U-Net − 1×1 | +11.5 | 0.081 / 0.377 / 0.542 | undecided |
| U-Net − 1×1, 15 E30 runs | +16.0 | 0.016 / 0.279 / 0.705 | undecided |
| windows 3×3 / 7×7 / 15×15 − 1×1 | +10.3 / +6.6 / +18.3 | — | undecided |

**E40 area of applicability** (`results/aoa.json`, `figures/aoa_map.png`): on test tiles (100,000 sampled cells
per seed) 5.9–23.4% are outside the AOA; ridge RMSE is higher outside in **10/10** seeds (mean +213 m) →
**AOA1 confirmed**; the 1×1 MLP too (e.g. seed 3: ridge 876 vs 1×1 432 m outside). Map: 14.3% of ocean
points outside, mainly the north-west corner and around the Canary and Cape Verde islands.

**E41 conformal intervals, ridge, 90%** (`results/conformal.json`): mean coverage 91.5% (global) and 90.3%
(Mondrian by distance), but 78–99% by seed; within 85–95% in 5/10 and 6/10 → **CF1, CF2 not met**. Half-width
~560–590 m in every distance band (ridge error does not grow with distance), so the width map adds little.

**E42 external reference** (`results/independent_soundings.json`; reference = GEBCO grid values at 6.97 M cells
GEBCO marks as directly measured that contain no multibeam pixel of our compilation; 400,000 sampled; product
models trained on all our labels; the 1×1 MLP added by the plan amendment §7.31b; all models on the same cells):

| group | n | classical RMSE / bias | ridge RMSE / bias | 1×1 MLP RMSE / bias |
|---|---|---|---|---|
| deeper than 200 m | 353,156 | 926 / +427 | 710 / −228 | **464** / −69 |
| shelf 0–200 m | 46,844 | 2,310 / −2,010 | 1,021 / −656 | **570** / −245 |
| deep, 0–16 km from our labels | 113,337 | 371 / −60 | 354 / +9 | **254** / +38 |
| deep, 16–50 km | 70,335 | 445 / +21 | 315 / +120 | **281** / +97 |
| deep, 50–100 km | 31,076 | 757 / +325 | 286 / +111 | **241** / +64 |
| deep, ≥ 100 km | 138,408 | 1,359 / +1,055 | 1,055 / −676 | **665** / −271 |
| deep, inside the AOA | 272,962 | 871 / +436 | 328 / +13 | **248** / +56 |
| deep, outside the AOA | 80,194 | 1,093 / +398 | 1,361 / −1,050 | **859** / −493 |

- Outside the AOA the classical method beats **ridge** (1,093 vs 1,361 m), but the **1×1 MLP** beats both
  (859 m). The 1×1 MLP is the best model in every group; its errors outside the AOA are still large.
- Inside the AOA ridge reaches 328 m and the 1×1 MLP 248 m, the same order as on our held-out tiles.



## Holdout: seeds 10–14 (pre-registered, run once 23 Nov, `docs/report_notes.md` §7.33)
Split built at `141894e`, protocol frozen at `c7344bc`, result `results/holdout.json`.

- **Expectation** (protocol): P1, ridge < classical, holds; the open questions are P7 (U-Net vs 1×1 MLP) and P8
  (1×1 MLP < ridge).
- **Outcome:** P1 confirmed (+368 m, 5/5). P8 not confirmed (4/5, mean +47 m < std 58). 1×1 MLP < U-Net confirmed
  (5/5, +19 m). Spline < linear and gravity on top of geology confirmed; U-Net < ridge, U-Net < LightGBM and
  ridge < LightGBM not confirmed.
- Ridge scores worse than on seeds 0–9 (380 vs 328 m). The seeds are now used up.

---

## E43. Error by water depth and terrain class, all five models (descriptive, 17 Dec)
- **Why:** first priority in the progress-report feedback ("break down errors by depth and terrain").
  §7.14 had all models on seed 0 only and ridge on seeds 0–9; Table 1 had terrain for ridge, MLP and U-Net only.
- **How:** `python -m experiments.depth_terrain_breakdown`, from the saved test predictions of seeds 0–9
  (`main_preds.npz`, `context_vs_pointwise_preds.npz`); nothing retrained. Overall means match the published
  674 / 328 / 370 / 286 / 298 m.
- **Result** (mean over seeds, m; full tables `docs/report_notes.md` §7.34):
  - by depth, ridge: 693 (< 1 km), 558, 387, 251 (3–4 km), 297, 317 (> 5 km); ridge + MLP lowest in 5 of 6 bins;
  - classical: 1841 at < 1 km and 820 at > 5 km;
  - by terrain (seamount / slope / flat): classical 1148 / 863 / 477, ridge 539 / 394 / 245,
    LightGBM 520 / 395 / 336, MLP 399 / 336 / 227, U-Net 399 / 341 / 243.
- **Reading:** the shallow margin is hardest for every model; no model is best in every seed in any bin.
- **Found on the way:** progress-report Table 1 shows seed means under a caption that says pooled cells.

## E44. Ridge + 1×1 MLP in the far-region tests (descriptive, 17 Dec; plan `docs/report_notes.md` §7.35)
- **Why:** the product model was missing from the latitude-band and Aegean tests, and both were single runs.
- **How:** `python -m experiments.far_region_mlp`. Bands as in E18 with the MLP trained three times per band;
  Aegean transfer models trained on NW Africa seeds 0–4 instead of seed 0 only; in-region MLP on Aegean
  seeds 0–4. Saved ridge, LightGBM and in-region ridge numbers reproduced exactly.
- **Result:** bands, MLP 429 / 436 / 450 m vs ridge 419 / 338 / 522 m (mean 438 vs 427); Aegean transfer,
  ridge 1769, MLP 1879, LightGBM 763 m (means over 5 × 5 seed pairs); in-region Aegean, ridge 520 →
  MLP 472 m (4/5).
- **Reading:** the correction helps where it was trained and not under extrapolation; transfer is poor for
  every training split, so E20 was not a seed accident. Expectation "the MLP keeps its gain on the bands" was
  wrong. Full tables: §7.37.

## E45. How small a seamount can the models see (descriptive, 17 Dec; plan §7.35)
- **How:** `python -m experiments.seamount_width`; the E27 census features in test tiles of seeds 0–9
  (536 feature–seed pairs, 295 features); predicted / true height by half-height width; saved predictions.
- **Metric change (post hoc):** the planned "height above the shallower base" is biased on the sloping
  margin (negative values when a model only follows the regional slope); the reported metric is height
  above the line between the two bases. Both are saved.
- **Result** (median recovery): < 2 km 0.00–0.03, 2–4 km 0.02–0.04, 4–8 km 0.04–0.14, ≥ 8 km 0.21 (classical),
  0.33 (ridge), 0.41 (LightGBM), 0.45 (MLP), 0.50 (U-Net).
- **Reading:** below ~4 km nothing is seen (gravity resolution); only features wider than ~8 km are recovered
  in part, and even then less than half their height. Full table: §7.36.

## E46. Leave one geological input out (17 Dec; plan `docs/report_notes.md` §7.38)
- **Why:** the progress report promised to measure each geological input separately; §6.2 added them in a
  fixed order on seeds 0–4 only.
- **How:** `python -m experiments.geology_loo`; ridge and LightGBM, all 12 inputs vs without one of distance
  to coast / sediment / age; seeds 0–9; all-input runs reproduce the saved numbers exactly.
- **Result** (RMSE without − with, m): ridge: coast +5 (8/10, not confirmed), sediment +141 (10/10,
  confirmed), age +105 (8/10, supported); LightGBM: coast +30 (10/10, confirmed), sediment +53 (9/10,
  supported), age +32 (7/10, not confirmed).
- **Reading:** sediment is the key geological input; distance to coast is redundant for ridge once sediment
  and age are in. Expectation "distance to coast helps both" was wrong for ridge. Full table: §7.39.

## E47. Which inputs the per-cell correction uses (17 Dec; plan §7.38)
- **How:** `python -m experiments.correction_importance`; ridge + 1×1 MLP retrained per seed 0–9 (saved E25
  test RMSE reproduced exactly); grouped permutation importance on 200,000 validation cells, ridge kept fixed.
- **Result** (RMSE increase, m): sediment +157, age +119, distance to coast +73, gravity +59, VGG +34.
- **Reading:** the correction refines the regional depth from the geological inputs rather than adding
  gravity detail; consistent with E44 and E45. Seed spread is large (seed 8 near zero for all inputs).
  Full table: §7.40.

## E48–E55. Follow-ups from an external review (17 Dec; plans `docs/report_notes.md` §7.41 and §7.46)
Numbers follow the review's list; E50, E52 and E54 were not run (reasons in §7.41). All on examined seeds.
- **E49 coordinates baseline** (`experiments/coords_baseline.py`, §7.44): LightGBM with only 18 coordinate
  features reaches 61 m on the random split (all 12 physical inputs: 56 m) but 763 m on held-out tiles. With
  gravity + VGG, geology beats coordinates in 10/10 seeds for ridge (+359 m) and LightGBM (+187 m): confirmed.
  Coordinates on top of all inputs hurt badly on latitude bands.
- **E53 scale of the MLP gain** (`experiments/gain_by_scale.py`, §7.42): the MLP's 37–43 m gain over ridge is
  entirely in the between-block (15 and 30 km block mean) error; 0 m within blocks.
- **E51 few-shot Aegean** (`experiments/aegean_fewshot.py`, §7.43): revised run with equal label budgets and
  transfer from NW Africa seeds 0–4. A bias shift alone fails (1769 → ~1110 m); ridge from 100 local
  soundings 562 m; transfer ridge + local residual ridge 542 m (4/5 better than scratch); all Aegean data 520 m.
- **E48 controlled leakage** (`experiments/controlled_leakage.py`, §7.48): same 1,273 isolated test cells,
  equal training size; LightGBM 80 → 353 m as training cells within 0–64 km are removed, ridge 386 → 399 m;
  LightGBM stays better up to 64 km. First run with a distorted distance discarded.
- **E55 VGG by seamount shape** (`experiments/vgg_by_shape.py`, §7.47): proposal hypothesis 2 tested directly;
  VGG's effect on recovered heights is a few per cent for every E27 shape group and model; the narrow–steep
  advantage holds in 5/10 seeds for LightGBM: not confirmed.
- **E45 revised** (§7.36): width and height of seamounts go together; at matched height even wide features are
  barely recovered. Safe wording: models recover almost none of the height of features lower than ~600 m or
  narrower than ~4 km.
- **Holdout tiles never tested before** (§7.45): on the few holdout test tiles never used as test tiles before,
  every learned model is much worse (ridge 468, MLP 438 m vs 342 / 291 m on the others); classical is not.

## Cross-cutting lessons for the Discussion section
1. **Evaluation design dominates the conclusions** (E4, E7):
   - split type: LightGBM's geographic RMSE was 6.5× its random-split RMSE;
   - tile size: 160 m difference;
   - single seeds mislead (seed spread up to ±170 m).
2. **The hard part is the long wavelengths on the margin, not fine detail** (E2, E6, E16, E17). Methods
   aimed at local detail (VGG, bigger patches, CNN context) gave small or no gains (E9, E14, E15).
3. **Location-like covariates (crustal age) help linear models but let tree models memorise** (E3, E5, E6).
4. **Pre-registration and confirmation seeds caught over-optimism** (E10 → E13): the U-Net's edge over
   ridge did not replicate. Under true extrapolation the means are equal, but the better model changes
   from band to band (E18); ridge degrades least.
5. **Several of our own expectations were wrong**, and the log keeps them:
   - gravity carries most of the skill (E6);
   - the CNN is best (E9);
   - the resolution floor explains ~300 m (E17);
   - the physical age trend helps (E3).


## S1–S7 (S's experiments)
Plans and results: `docs/experiments_s.md`. They are numbered S1–S7 so they do not clash with E1–E42.
