# 5. Preliminary results: follow-up experiments (S1–S7)

> Draft for the progress report. Author: S. Sources: `docs/experiments_s.md` (plans and full results) and
> `results/s*.json`. This file covers only the follow-ups; it is not the main results table of Section 5.
> Optional further figures: `figures/s2_label_efficiency.png`, `figures/s5_survey.png`.

We ran seven further experiments on seeds 0–9, each with its plan committed before it was run, and judged
them with the verdict rules of Section 3.5 (S2's second claim and S3 have their own criteria). These seeds
had been examined before, so the results are follow-ups, not confirmation on fresh data. None of the seven
touches the holdout. Values are mean test RMSE in metres; "classical" is the classical linear method and
"ridge" uses all features.

| | question | main result | verdict |
|---|---|---|---|
| S1 | Does the satellite gravity error grid help as an input or a sample weight? | As input, ridge gains 3.5 m and LightGBM 8.1 m, but a shuffled column (a check added afterwards) gives LightGBM 9.7 m. As weight, both get slightly worse. | LightGBM input supported, but not attributable to gravity error; other three not confirmed |
| S2 | How much ship coverage does each method need? | Ridge with 25% of the training tiles: 401 m; classical with all of them: 674 m. Ridge at 50%: 360 m, at 100%: 328 m. | ridge beats classical: confirmed (10/10); ridge flat from 50% (within 10 m): not confirmed |
| S3 | At which wavelengths do predictions agree with the truth? | Coherence is near zero below about 12 km for every model. Ridge is 0.05–0.18 above classical at 20–60 km: in all 10 seeds in the two east–west short-window bands, in 5 to 8 of 10 in the other five. | descriptive; the expected pattern did not appear |
| S4 | How much do soundings inside a test tile help? | 100 scattered soundings per tile take ridge from 328 to 123 m (classical: 145 m). One straight track of up to 100 cells: ridge only 286 m. | ridge gain from scattered soundings: confirmed (10/10) |
| S5 | Which ship legs should a survey of an unseen tile run? | 4 legs of about 10 km per tile: chosen to cover the tile 205 m, random 233 m, weighted by model disagreement 217 m. | coverage beats random: confirmed (10/10); disagreement beats coverage: not confirmed |
| S6 | Does a closer version of the Smith & Sandwell method narrow the gap? | Downward continuation plus a local, robustly fitted slope: 684 m, against 674 m for the classical method; ridge is 356 m better than it. | closer version beats classical: not confirmed; ridge beats closer version: confirmed (10/10) |
| S7 | Does combining ridge, LightGBM, the per-cell (1×1) network and the U-Net help? | Weights fitted on validation: 284 m; single model chosen on validation: 316 m; average of two 1×1 networks: 282 m. | both claims (ensemble beats the chosen model; beats the two-network average) not confirmed |

![Sparse soundings inside test tiles](../../figures/s4_sparse_soundings.png)

*Figure (S4): test RMSE on the unrevealed cells against the number of soundings revealed per test tile,
mean ± standard deviation over seeds 0–9. "Baseline 1" is the classical method; "GP" is a Gaussian-process
correction fitted to the residuals at the revealed cells.*

**What we take from them.**

- Where soundings lie matters more than how many there are (S4), and choosing short legs to cover a tile
  does better than choosing them at random (S5).
- Ridge needs much less ship coverage than the classical method (S2). Adding downward
  continuation and a local slope, in our form, does not close the gap (S6).
- Neither the gravity error grid (S1) nor mixing model families (S7) gave an improvement we can claim.

**Limits.** S4 and S5 use soundings from inside test tiles, a different task from the main comparison, and
choose no model for it. Scattered soundings are an optimistic bound. S5 also places a candidate leg next to
every scored area and ignores ship time, and one of its settings sat at the edge of its search grid in every
seed. S3 sees only wavelengths up to about 120 km. S6 is our version of the method, not checked against the
1994 paper, with both chosen settings at the smallest value tried. In S7 the validation tiles had already
been used for early stopping, and the retrained networks differ from the earlier ones (U-Net by up to 40 m
in single seeds).
