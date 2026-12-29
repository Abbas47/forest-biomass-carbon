# Research-backed improvement: patch CNN and geographic/seasonal fusion

**Outcome:** the frozen development selection is **blend:catboost_geo_season:patch_cnn:0.5**. On the same 8,233 reserved spatial observations, RMSE changes from **66.55 to 60.72 Mg/ha** relative to the prior 400-tree configuration, a **8.8%** reduction. Relative to the context-aware boosting baseline (63.85), the change is **4.9%**.

**Assessment disclosure:** these rows were used for uncertainty calibration in the earlier European experiment. They were excluded from this experiment's model selection, training and interval calibration. This is a new matched reserved point assessment, **not pristine external validation**. It does not replace independent field validation.

![Reserved results](comparison.png)

## What was implemented

An original, compact residual CNN learns local multispectral/radar/land-cover structure, combining a footprint-centre readout with wider context and tabular summaries. It is trained from scratch on CPU. CatBoost learns nonlinear relationships in contextual features plus location and annual acquisition-phase covariates. A fixed blend grid tests whether their errors complement one another.

The selected blend, where applicable, uses its development-selected coefficient without adjustment after assessment. The final CNN uses 23,563 gradient-training rows and 2,025 inner stopping rows; tree components use the full development pool. Geographic covariates are available priors, not biomass labels; they support regional interpolation and do not establish geographic extrapolation. Independent canopy height, GEDI height, new field plots, seasonal image stacks and super-resolution outputs are not introduced.

See [research notes and primary sources](RESEARCH_NOTES.md), [frozen protocol](results/plan.json) and [selection record](results/frozen_selection.json). Architectural ideas are credited; the CNN code and weights are original to this experiment, not copied from the reference repository.

## Development evidence

| Development candidate | Four-fold country-balanced RMSE |
|---|---:|
| geography_only | 88.77 |
| centre_extra_trees | 73.89 |
| context_boosting | 70.42 |
| catboost_context | 69.60 |
| catboost_geo_season | 67.77 |
| catboost_geo_balanced | 69.73 |
| patch_cnn | 67.88 |
| patch_cnn_balanced | 69.95 |
| blend:catboost_geo_season:patch_cnn:0.5 | 67.09 |

The selected configuration improves this development metric from 73.89 to 67.09 Mg/ha. CNN stopping epochs are chosen on inner geographic cells; outer labels score the candidate. Four-fold results are model-selection evidence, not a separate external test.

The location-only control checks whether gains merely reflect geographic interpolation. Balancing experiments are retained even when they worsen overall error. We did not replace the selected model after looking at assessment results.

## Reserved assessment

| Study area | Prior 400-tree RMSE | Context boosting RMSE | Selected RMSE | Selected MAE | Selected R² |
|---|---:|---:|---:|---:|---:|
| all | 66.55 | 63.85 | 60.72 | 41.92 | 0.517 |
| Austria | 88.20 | 85.65 | 83.00 | 63.69 | 0.392 |
| Greece | 56.96 | 54.08 | 50.55 | 34.22 | 0.417 |

All error units are Mg dry aboveground biomass/ha. Baselines are refitted on the same development observations, so this comparison does not attribute gains solely to architecture or compare unmatched countries. The prior configuration uses 400 ExtraTrees with its previous settings; the centre development ablation uses 150 trees and is reported separately.

Paired spatial-block bootstrap 95% interval for prior-minus-selected RMSE: **[4.35, 7.45] Mg/ha**. For context-minus-selected: **[2.20, 4.34]**. These intervals are conditional on the sampled test blocks and fitted models, not guarantees across Europe.

![Biomass-bin errors](biomass_bias.png)

**Remaining failure:** the selected model worsens RMSE in the Greek 300–400 and 400+ bins, despite its lower overall error. In the 400+ bin, RMSE changes from 315.83 to 332.60 Mg/ha (14 observations). Austrian high-biomass error improves but remains large. Lower overall RMSE does not establish precise local carbon accounting. See [all biomass-bin errors](results/biomass_bin_scores.csv), [prediction agreement](prediction_agreement.png) and [assessment scores](results/reserved_scores.csv).

## Uncertainty

| Method | Coverage | Mean width (Mg/ha) |
|---|---:|---:|
| Prior configuration, symmetric | 93.2% | 214.3 |
| Selected model, symmetric | 93.8% | 199.6 |
| Regional adaptive CQR | 90.4% | 168.5 |

All three methods target 90% nominal coverage against GEDI estimates. Adaptive intervals use two quantile CatBoost models and separate country calibration. Their point predictor differs from the selected point-estimate blend, so the intervals need not be centred on that blend. Spatial dependence weakens exchangeability; the observed coverage is an empirical audit.

Country-specific adaptive coverage: Austria **89.5%**, Greece **90.7%**. Width must be considered together with coverage; narrow intervals that miss references are not a success. **Marginal coverage is not high-biomass coverage:** among the 14 Greek assessment observations above 400 Mg/ha, 0 fall inside the adaptive interval. Coverage in the Austrian 400+ bin is 16.7% (n=42). These small reference-defined strata are diagnostic, not new calibration groups available at prediction time. See [conditional coverage](results/interval_bin_scores.csv). Missing per-shot reference uncertainty and field-validation error remain outside these claims.

## Separation and provenance

Counts by country/role:

```csv
,assessment,development,interval_calibration
Austria,2150,10542,1391
Greece,6083,15046,1430
```

Complete geographic cells stay in one role. The minimum measured separation between roles is **2056 m**. Raster normalization, tabular preprocessing and frequency weights fit training observations only. The source-test HDF5 used in earlier assessments is not opened.

The parent dataset's upstream quality screening is acknowledged. Absence of flags in Lite does not demonstrate absent screening. The source has 10 m grids but native resolutions differ; the supplied elevation layer has a parent-source provenance discrepancy described in the research notes. This is not independently measured 10 m biomass truth.

[Role assignments](results/roles.csv.gz), [development fold predictions](results/development_oof.csv.gz), [interval calibration](results/interval_calibration.csv.gz), [reserved predictions](results/reserved_predictions.csv.gz), and [distance-stratified diagnostics](results/distance_scores.csv) make the evaluation auditable.

## Reproduce

Install the project and research dependencies in a suitable Python environment:

```bash
python -m pip install '.[dev,research]'
```

Rebuild the memory-mapped imagery cache from the pinned, checksum-verified AGBD-Lite training/validation HDF5 files and bundled European table:

```bash
python -m biomass_carbon.research_data --train cache/AGBD-Lite-train.h5 --val cache/AGBD-Lite-val.h5 --output cache/research
python -m biomass_carbon.research_run develop --cache cache/research --output run-output/research
python -m biomass_carbon.research_run assess --cache cache/research --output run-output/research
python -m pytest -q
```

The train file is approximately 5.4 GB and validation approximately 1.5 GB; use the revision in [the cache manifest](cache_manifest.json) when downloading from the source dataset. The generated image cache is approximately 1.5 GB and is excluded from the project archive. CPU execution was tested; this is a compact-model experiment, not a replication of a large GPU model's training budget.

The delivered [model bundle](results/model_bundle.json) includes the trained point components and quantile models. The small example is provided for inference replay:

```bash
python -m biomass_carbon.research_predict --features europe/research/example_features.csv --patches europe/research/example_patches.npy --output run-output/example_predictions.csv
```

Use correctly prepared inputs with the documented channel order and units. The bundle covers Austria/Greece study areas; it is not an operational wall-to-wall inventory service.

## Carbon interpretation

Predicted AGB × 0.47 yields conditional aboveground C density in Mg C/ha. Multiplication by 44/12 yields stored CO₂ mass equivalent. These are stock-density conversions, not annual removals, avoided emissions or verified credits. Field data, independent new landscapes and temporal validation are still needed.

Original software is MIT. Source data, derived features/results and this research release's data-derived trained artifacts retain the attribution/noncommercial terms stated in [DATA_LICENSE.md](../../DATA_LICENSE.md).
