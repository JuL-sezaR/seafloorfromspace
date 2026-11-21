# 2. Related work

> Draft for the progress report. Author: S; revised by M after an external review (22 Nov). Source:
> `docs/proposal.md` (related-work section) and `docs/report_notes.md` (§12: facts checked in the papers).
> **[VERIFY]** = not yet checked in the source itself.

**The classical method.** Smith & Sandwell (1997) predict depth from altimetry-derived gravity with a
band-limited linear transfer function. Ship soundings calibrate it and supply the long wavelengths that
gravity cannot. Our Baseline 1 is a simplified version: a smooth regional depth trend interpolated from
training soundings, plus a linear fit on gravity band-passed to roughly 15–160 km. We fitted the gravity
coefficient at about 12.8 m/mGal, close to the 14 m/mGal that a simple Bouguer-slab estimate gives for a
density contrast of 1670 kg/m³ (our own calculation). A physical age–depth trend (Stein & Stein, 1992)
was tried as the regional term and rejected because it scored worse on validation (711 m vs 666 m RMSE,
seed 0). A likely reason: our labelled cells lie on 90–194 Ma crust, where that curve varies by only
about 190 m, while the observed depth spans 0–5,900 m because of the continental margin.

**Machine learning on a global scale.** Harper & Sandwell (2024) train a neural network on about 50
million soundings and report that the RMS error of predicted bathymetry falls from 165 m to 138 m. They
partition training and test data with geographic bins (30 arc-minutes), because a random partition at
data resolution makes the two sets dependent and underestimates the misfit. This shows that machine
learning works on this problem. It also explains our caution with global products: grids such as GEBCO are compiled from ship
surveys and may include the ones we test on (Section 3.3).

**The closest precedent for our CNN.** Annan & Wan (2022) combine gravity anomaly, vertical gravity
gradient and vertical deflections with a convolutional network in the Gulf of Guinea. They report an
error standard deviation of 123.93 m for the CNN model against 151.60 m for the conventionally derived
models. We use a similar multi-input design, and we add what that setting does not isolate: a tile-based hold-out with a
buffer, an input ablation, a comparison against simple tabular models, and an error analysis.

**Labels.** Tang et al. (2026) describe the multibeam compilation we use as labels: 99 cruises from four
research vessels on the Northwest African margin, built with an automated workflow. Their paper explains
the coverage gaps and the mix of echosounder systems that we treat as label noise.

**Geological covariates.** Sediment thickness comes from GlobSed v3 (Straume et al., 2019). In our region
GlobSed takes its values from the Divins (2003) seismic and drilling compilation, and we found no step
in the GlobSed paper that derives thickness from a bathymetry grid (see Section 3). Crustal age comes
from Seton et al. (2020).

**How this work differs.** Harper & Sandwell (2024) build a global product and already evaluate on held-out
geographic bins. Annan & Wan (2022) show that a CNN helps in one region. Our contribution is regional and
about evaluation: on the same multibeam data we measure how the model ranking changes when the evaluation
protocol changes (random cells vs geographic blocks with a buffer). The split is fixed before any model is
trained, every model is scored on the same held-out tiles and compared per seed, and the choices made after
seeing results are disclosed and re-checked on fresh tile assignments.

## References

- Annan, R. F. & Wan, X. (2022). Recovering bathymetry of the Gulf of Guinea using altimetry-derived
  gravity field products combined via convolutional neural network. *Surveys in Geophysics* 43,
  1541–1561. doi:10.1007/s10712-022-09720-5
- Divins, D. L. (2003). Total sediment thickness of the world's oceans and marginal seas. NOAA National
  Geophysical Data Center. **[VERIFY: full citation]**
- Harper, H. & Sandwell, D. T. (2024). Global predicted bathymetry using neural networks. *Earth and
  Space Science* 11(3), e2023EA003199. doi:10.1029/2023EA003199
- Seton, M. et al. (2020). A global data set of present-day oceanic crustal age and seafloor spreading
  parameters. *Geochemistry, Geophysics, Geosystems* 21. doi:10.1029/2020GC009214
- Smith, W. H. F. & Sandwell, D. T. (1997). Global sea floor topography from satellite altimetry and ship
  depth soundings. *Science* 277, 1956–1962. doi:10.1126/science.277.5334.1956
- Stein, C. A. & Stein, S. (1992). A model for the global variation in oceanic depth and heat flow with
  lithospheric age. *Nature* 359, 123–129. doi:10.1038/359123a0
- Straume, E. O. et al. (2019). GlobSed: Updated total sediment thickness in the world's oceans.
  *Geochemistry, Geophysics, Geosystems* 20. doi:10.1029/2018GC008115
- Tang, Schneider von Deimling, Geersen & Krastel (2026). An automated workflow to compile multibeam
  bathymetric data from multiple cruises: The Northwest African continental margin. *Marine Geophysical
  Research* 47(2), 20.
