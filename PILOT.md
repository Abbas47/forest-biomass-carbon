# Forest Biomass & Carbon Stock

The [industry and data-quality follow-up](europe/industry/README.md) recovered missing GEDI metadata, tested four correction candidates on the same spatial folds, and added a probability-sampling estimation demonstration. The correction candidates did not clearly improve footprint accuracy; the v0.2 hybrid remains the retained predictor. The finite-record estimation demonstration reduced mean-estimation RMSE by 21.3% at 120 sampled records; it is not field validation or a European forest-stock estimate.

**Current v0.2 release:** [trained CNN–CatBoost hybrid and research report](europe/research/README.md). On a matched reserved spatial assessment, RMSE is 60.72 versus 66.55 Mg/ha for the prior configuration (8.8% lower). Adaptive intervals have 90.4% overall coverage. Dense-forest errors remain substantial, and the assessment rows were previously used for uncertainty calibration.

**Additional reference review:** [CNN biomass repository audit](europe/CNN_REPOSITORY_REVIEW.md), including independently recalculated metrics from two saved prediction files.

**New development experiment:** [Wider image context and forest type](europe/context/README.md) reduced four-fold country-balanced development RMSE from 73.87 to 70.67 Mg/ha. This is development evidence, not a new independent-test result.

**European follow-up:** [Austria and Greece experiment](europe/README.md) now trains on expanded regional data and tests on 13,021 fresh observations. ExtraTrees reduces same-test RMSE from 80.46 to 72.97 Mg/ha (9.3%). Regional uncertainty remains wide; this is not an operational carbon-credit model. The original pilot below is preserved for comparison.

**How well do satellite biomass models transfer to an unseen region, and do their uncertainty intervals remain reliable?**

This project trains biomass regressors from scratch using Sentinel-2, ALOS PALSAR-2 radar and terrain measurements paired with GEDI biomass reference estimates. It compares optical-only and radar-fusion inputs, uses geographically separate training and test areas, and translates predicted aboveground biomass into conditional carbon stock density.

The main finding is a transfer gap: a model that works reasonably on spatial holdouts in familiar study regions performs much worse in the held-out Nepal study area. Its nominal 90% uncertainty intervals also under-cover there. This is a measured limitation of the model, not a carbon-credit product.

![Current research assessment](europe/research/comparison.png)

## Original pilot results

The pilot retains **45,869 forest observations** from the published AGBD-Lite validation file: 22,093 training, 6,740 tuning, 5,769 calibration, 9,218 spatial-test and 2,049 external-test observations. This is a new experimental split inside one source file, **not the official AGBD benchmark protocol**.

The tuning set selected gradient boosting with optical, radar and terrain features. It was frozen before test evaluation.

| Evaluation | Mean-baseline RMSE | Selected-model RMSE | R² | Nominal 90% interval coverage |
|---|---:|---:|---:|---:|
| Spatial test in familiar study regions | 107.38 | **79.64** | 0.445 | 88.0% |
| Unseen Nepal study area | 156.71 | **118.90** | 0.044 | 73.3% |

RMSE units are **Mg dry aboveground biomass/ha**; lower is better. References are GEDI model-derived estimates, not direct field measurements. The selected model improves spatial-test RMSE by about 26% over the mean baseline. Its regional transfer is weak despite beating that baseline.

Random forest has the lowest spatial-test RMSE (79.26); Ridge has the lowest Nepal RMSE (110.02). Neither replaces the tuning-selected model after seeing the tests. This distinction keeps model selection auditable. Adding radar to the same boosting configuration makes a small observed improvement; paired block-bootstrap intervals in [summary.json](results/summary.json) show the uncertainty in that comparison.

Read the [results report](results/RESULTS.md), [all model scores](results/model_scores.csv), [regional scores](results/region_scores.csv) and [biomass-stratified errors](results/biomass_bin_scores.csv).

## How it works

1. **Verify the source.** Download a pinned AGBD-Lite HDF5 file and verify its size and SHA-256 checksum. The repository includes a compact derived feature table so model experiments can run without downloading 1.5 GB again.
2. **Prepare forest observations.** Select centre-pixel Copernicus forest classes, valid nonnegative reference values, and sufficiently valid optical windows. Compute 35 features from the central 3×3 window: reflectance means and standard deviations, vegetation/moisture indices, radar statistics, elevation and slope. Apply Sentinel-2 BOA offsets and the PALSAR digital-number calibration.
3. **Separate geography.** Use deterministic 0.25° spatial cells with a 1 km buffer inside every cell edge. Allocate entire cells to fitting, model selection, calibration or spatial testing. Keep the Nepal study area out of all three development subsets. The measured minimum separation between subsets is about 2.08 km.
4. **Train and select.** Fit a mean baseline, Ridge, random forest, gradient boosting with all features, and the same boosting model without radar. Imputation and scaling fit training observations only. Select using tuning RMSE, never test RMSE. No pretrained predictor, GEDI height, coordinates, region labels or land-cover class enters the regression inputs.
5. **Calibrate and audit.** Use absolute residuals from separate calibration blocks for split-conformal prediction intervals. Measure coverage and width on the tests, including high-biomass strata. Resample spatial blocks for paired RMSE confidence intervals.
6. **Convert stock density.** Calculate aboveground carbon as `AGB × carbon_fraction`, and stored CO₂ mass equivalent as `C × 44/12`. Show sensitivity to carbon fraction; do not infer credits or time-dependent removals.

![Uncertainty audit](assets/uncertainty_audit.png)

## Run it

Python 3.11 or newer; CPU execution is sufficient.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install '.[dev]'

# Train and evaluate using the bundled real-data feature table.
biomass-carbon run --results run-output/results --figures run-output/figures

# Verify scientific calculations and the delivered results.
python -m pytest -q
```

To reproduce feature extraction from the original published imagery patches:

```bash
# Downloads approximately 1.5 GB; no Earth Engine or Earthdata account required.
biomass-carbon fetch --output cache/AGBD-Lite-val.h5
biomass-carbon prepare --source cache/AGBD-Lite-val.h5 --output run-output/data
biomass-carbon run --data run-output/data/biomass_features.csv.gz \
  --results run-output/results --figures run-output/figures
```

`biomass-carbon plot` regenerates figures from the saved results. The [environment lock](requirements-lock.txt) records the packages used for the delivered run; [summary.json](results/summary.json) records Python/library versions, parameters, feature sets, selection rules, distance audits and input checksums. Numerical results may vary slightly across library versions.

## What is original here?

The contribution is the reproducible experiment: feature preparation, spatial partitions, independent tuning and calibration, geographic transfer analysis, matched radar ablation, block-bootstrap comparisons and carbon-density accounting. The regressors are established algorithms fitted here from scratch. **The satellite imagery, GEDI labels and AGBD dataset are third-party work**, credited below. This project does not introduce a new neural architecture.

It complements [forest-height-ml](https://github.com/Abbas47/forest-height-ml), which predicts canopy height, and [sentinel-sr-benchmark](https://github.com/Abbas47/sentinel-sr-benchmark), which evaluates pretrained super-resolution. Height, biomass and image detail are distinct targets; this project does not derive biomass from height alone or super-resolved textures.

## Limits

- **Reference quality:** GEDI L4A biomass is estimated from waveform/field-calibrated models. This file lacks per-shot AGB standard errors and detailed quality/cloud flags. Our intervals quantify residual agreement with the reference product, not all uncertainty against true biomass.
- **Scale:** 3×3 pixels approximate footprint support. Patches are on a 10 m grid, but native band resolutions and the approximately 25 m GEDI footprint differ. These are footprint predictions, not independently validated 10 m biomass measurements.
- **Geographic transfer:** Nepal coverage is below its nominal target; high biomass is underpredicted. One external study area and one spatial allocation do not establish global generalization. Regional sample sizes are imbalanced and some are small.
- **Sampling and time:** Study labels use coordinate boxes rather than administrative masks. Observations are sparse and biased, not an area-probability sample. The source labels in this file span approximately 0–500 Mg/ha; performance outside that range is untested. This pilot is a stock-estimation workflow, not an implemented multi-date monitoring system.
- **Carbon:** A default carbon fraction of 0.47 is an accounting assumption. Carbon bounds are conditional on that fraction. There are no estimates of belowground or soil carbon, regional totals, sequestration rates, additionality, permanence, leakage or verified credits.
- **Benchmark scope:** Only the source validation file is used here, with our own partitions. Scores are not comparable to papers using the official AGBD training/test files. Future model changes need fresh external evaluation rather than repeated optimization against Nepal.

![Predictions at held-out footprints](assets/nepal_footprints.png)

## Data, references and licensing

Original code is [MIT](LICENSE). The feature table, source data and derived predictions/plots retain **CC BY-NC 4.0** terms. This is a noncommercial research experiment; the data license does not provide unrestricted commercial usage. See [DATA_LICENSE.md](DATA_LICENSE.md).

- **AGBD / AGBD-Lite:** Sialelli, G., Peters, T., Wegner, J. D. and Schindler, K. (2025), [AGBD: A Global-scale Biomass Dataset](https://doi.org/10.5194/isprs-annals-X-G-2025-829-2025). [Dataset](https://huggingface.co/datasets/prs-eth/AGBD-Lite), [project](https://agbdataset.github.io/), [generation code and calibration conventions](https://github.com/ghjuliasialelli/AGBD-GFMs).
- **Carbon fraction:** [IPCC 2006 Guidelines, Volume 4, Chapter 4, Table 4.3](https://www.ipcc-nggip.iges.or.jp/public/2006gl/pdf/4_Volume4/V4_04_Ch4_Forest_Land.pdf#page=48). The 0.44/0.50 values shown here are sensitivity scenarios, not a confidence interval.

The exact source revision, source/derived checksums, filters, schema discrepancy and regional boxes are in [data/provenance.json](data/provenance.json). The pinned validation HDF5 omits the `region` dataset listed in its card; this project explicitly assigns study-area labels from coordinates. No remote pickle or pretrained weights are loaded.
