# Results: biomass prediction and geographic transfer

This is a secondary pilot on **45,869 forest observations** extracted from the published AGBD-Lite validation file. We created new spatial partitions inside that file. These results must not be compared directly with the published AGBD official train/test benchmark.

## What was trained

We fitted Ridge, random forest and gradient boosting regressors from scratch, plus a training-mean baseline. The optical/terrain-only boosting model is a matched radar ablation. No pretrained biomass predictor or GEDI height was used. Model selection used tuning blocks only: **boosting_fusion** won. Models were not refitted on tuning or calibration observations.

![Model comparison](../assets/model_comparison.png)

| Test | n | RMSE (Mg/ha) | MAE (Mg/ha) | R² | Bias (Mg/ha) |
|---|---:|---:|---:|---:|---:|
| test_spatial | 9,218 | 79.64 | 53.49 | 0.445 | -0.87 |
| test_external | 2,049 | 118.90 | 90.41 | 0.044 | -47.05 |

RMSE is sample-weighted and evaluated against GEDI model-derived reference estimates, not direct field measurements. See [all model scores](model_scores.csv), [per-region scores](region_scores.csv), and [block-bootstrap intervals](summary.json). Small or imbalanced regional samples limit generalization.

## Radar comparison

The two boosting models use the same hyperparameters, with and without five radar features. Positive differences favour radar fusion.

- **test_spatial**: radar reduces RMSE by 1.50 Mg/ha; paired block-bootstrap 95% interval [0.82, 2.23].
- **test_external**: radar reduces RMSE by 1.38 Mg/ha; paired block-bootstrap 95% interval [0.49, 2.34].

The observed gain is small. Bootstrap intervals resample entire test blocks and remain conditional on the fitted models and this geographic sample; they do not establish improvement in all regions.

## Uncertainty

The selected model's absolute residuals on 5,769 separate calibration observations give a nominal 90% split-conformal radius of **121.60 Mg/ha**. Bounds are clipped at zero.

- **test_spatial**: 88.0% empirical coverage, mean interval width 193.2 Mg/ha.
- **test_external**: 73.3% empirical coverage, mean interval width 228.2 Mg/ha.

Spatial and regional shifts violate ordinary exchangeability assumptions, so nominal coverage is not guaranteed. This audit measures agreement with the reference product. The source file lacks per-shot AGB standard errors and detailed quality/cloud flags; intervals do not establish uncertainty against true field biomass.

![Uncertainty audit](../assets/uncertainty_audit.png)

## Carbon stock density example

The example is the first external-test row by source index (101), chosen without ranking its error. Predicted aboveground biomass is **123.70 Mg/ha**, with a nominal 90% interval **[2.10, 245.30]**. At carbon fraction 0.47, that becomes **58.14 Mg C/ha**, with conditional bounds **[0.99, 115.29]**.

| Assumed carbon fraction | Aboveground C (Mg C/ha) | Stored CO₂ mass equivalent (Mg CO₂/ha) |
|---:|---:|---:|
| 0.44 | 54.43 | 199.57 |
| 0.47 | 58.14 | 213.17 |
| 0.50 | 61.85 | 226.78 |

The 0.44 and 0.50 values are illustrative sensitivity scenarios, not a probability interval. The default 0.47 follows [IPCC 2006, Volume 4, Chapter 4, Table 4.3](https://www.ipcc-nggip.iges.or.jp/public/2006gl/pdf/4_Volume4/V4_04_Ch4_Forest_Land.pdf#page=48); locally appropriate fractions may differ. This is **aboveground stock density**, not sequestration, avoided emissions, or saleable credits. No regional total is estimated from these spatially biased footprints. Belowground biomass, deadwood, litter, soil, additionality, permanence, leakage and verification are outside this pilot.

## Geographic checks

No spatial cell or source row crosses subsets. Every point lies at least 1 km inside its grid cell. The measured minimum geodesic separation between any two subsets is **2,077 m**. A separate [partition audit](summary.json) records every pair. Regional labels use study-area coordinate boxes; they are not administrative boundary masks.

![Nepal footprint predictions](../assets/nepal_footprints.png)

## How to interpret this pilot

This demonstrates an auditable workflow: original regression training, optical/radar comparison, spatial testing, regional transfer, and uncertainty checks. It does not establish a new state of the art or create an operational monitoring system. Improve it next with the official training/test split, multiple held-out regions, nested spatial tuning, field validation, and multi-date measurements before any change or credit claims.

The data and its derivatives are **CC BY-NC 4.0** (AGBD / AGBD-Lite, Sialelli et al.). Original code is MIT. See [provenance](../data/provenance.json) for the exact source revision and checksums.
