# 2. Related work

> Draft for the progress report. Author: S. Source: `docs/proposal.md` (related-work section) and
> `docs/report_notes.md`. **[VERIFY]** = quoted from memory or from the proposal and not yet re-read in the
> paper itself.

**The classical method.** Smith & Sandwell (1997) predict depth from altimetry-derived gravity with a
band-limited linear transfer function. Ship soundings calibrate it and supply the long wavelengths that
gravity cannot. Our Baseline 1 is a simplified version: a smooth regional depth trend interpolated from
training soundings, plus a linear fit on gravity band-passed to roughly 15–160 km. We fitted the gravity
coefficient at about 12.8 m/mGal, close to the 14 m/mGal that a simple Bouguer-slab estimate gives for a
density contrast of 1670 kg/m³ (our own calculation). A physical age–depth trend (Stein & Stein, 1992)
was tried as the regional term and rejected on validation, because the crust in our area is 46–194 Ma,
where that trend is almost flat.

**Machine learning on a global scale.** Harper & Sandwell (2024) train a neural network on about 50
million soundings and report that the global RMS error of predicted bathymetry falls from 165 m to 138 m
**[VERIFY]**. That model now underlies SRTM15+ and therefore GEBCO. This shows that machine learning
works on this problem, but it also creates the leakage issue we address: the product we would want to
compare against was trained on the ship data we test on.

**The closest precedent for our CNN.** Annan & Wan (2022) combine gravity anomaly, vertical gravity
gradient and vertical deflections with a convolutional network in the Gulf of Guinea. The standard
deviation of the error fell from 151.6 m for the best conventional model to 123.9 m **[VERIFY]**. We use a
similar multi-input design, and we add what that setting does not isolate: a tile-based hold-out with a
buffer, an input ablation, a comparison against simple tabular models, and an error analysis.

**Labels.** Tang et al. (2026) describe the multibeam compilation we use as labels: 99 cruises from four
research vessels on the Northwest African margin, built with an automated workflow. Their paper explains
the coverage gaps and the mix of echosounder systems that we treat as label noise.

**Geological covariates.** Sediment thickness comes from GlobSed v3 (Straume et al., 2019). In our region
GlobSed takes its values from the Divins (2003) seismic and drilling compilation, and we found no step
in the GlobSed paper that derives thickness from a bathymetry grid (see Section 3). Crustal age comes
from Seton et al. (2020).

**How this work differs.** Harper & Sandwell (2024) build a global product. Annan & Wan (2022) show that a
CNN helps in one region. We do a focused, leakage-aware regional study: the split is fixed before any model
is trained, every model is scored on the same held-out tiles and compared per seed, and the choices
made after seeing results are disclosed and re-checked on fresh tile assignments.

## References

- Annan, R. F. & Wan, X. (2022). Recovering bathymetry of the Gulf of Guinea using altimetry-derived
  gravity field products combined via convolutional neural network. *Surveys in Geophysics* 43,
  1541–1561. doi:10.1007/s10712-022-09720-5
- Divins, D. L. (2003). Total sediment thickness of the world's oceans and marginal seas. NOAA National
  Geophysical Data Center. **[VERIFY: full citation]**
- Harper, H. & Sandwell, D. T. (2024). Global predicted bathymetry using neural networks. *Earth and
  Space Science*. **[VERIFY: volume and DOI]**
- Seton, M. et al. (2020). A global data set of present-day oceanic crustal age and seafloor spreading
  parameters. *Geochemistry, Geophysics, Geosystems* 21. doi:10.1029/2020GC009214
- Smith, W. H. F. & Sandwell, D. T. (1997). Global sea floor topography from satellite altimetry and ship
  depth soundings. *Science* 277, 1956–1962. doi:10.1126/science.277.5334.1956
- Stein, C. A. & Stein, S. (1992). A model for the global variation in oceanic depth and heat flow with
  lithospheric age. *Nature* 359, 123–129. **[VERIFY: page range]**
- Straume, E. O. et al. (2019). GlobSed: Updated total sediment thickness in the world's oceans.
  *Geochemistry, Geophysics, Geosystems* 20. doi:10.1029/2018GC008115
- Tang, Schneider von Deimling, Geersen & Krastel (2026). An automated workflow to compile multibeam
  bathymetric data from multiple cruises: The Northwest African continental margin. *Marine Geophysical
  Research* 47(2), 20.
