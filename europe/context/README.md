# Project 2: image-context development experiment

**Scope:** forest biomass and conditional carbon stock estimation. Project 1, Sentinel-2 super-resolution, was not modified.

This experiment tests the repository audit's hypothesis that our small centre window discards useful context. It uses **28,409 real development observations** from Austria and Greece. The existing 13,021 European test observations and 8,233 calibration observations are excluded.

![Development comparison](comparison.png)

## Results

| Inputs and model | Mean country-balanced RMSE (Mg/ha) | Fold standard deviation |
|---|---:|---:|
| Context + forest type · Boosting | 70.67 | 2.28 |
| Context + forest type · ExtraTrees | 70.89 | 2.47 |
| Wider context · ExtraTrees | 71.11 | 2.53 |
| Centre window · ExtraTrees | 73.87 | 2.74 |

The leading configuration reduces this development metric from 73.87 to 70.67 Mg/ha (4.3%). Among matched ExtraTrees models, wider context provides the main gain; forest type adds a small further reduction. This supports richer predictors as a development direction. It does not establish a new independent-test accuracy or improved carbon-credit suitability.

Fold standard deviation is variability across four spatial allocations, not a confidence interval for future accuracy. Do not compare these country-balanced cross-validation numbers directly with the earlier pooled test RMSE of 72.97.

## What changed

- Retained the original 35 centre-window features.
- Added 9×9 (90 m) and 25×25 (250 m) optical/radar/terrain context summaries, valid-value fractions and forest-cover fractions.
- Added one-hot centre forest classes from the independently mapped source land cover. No GEDI height, coordinates, country names or biomass-derived layer enters the regressors.
- Used four country-stratified, spatially grouped folds, seed 247. A complete grid cell remains in one validation fold; original 1 km cell-interior buffers remain. The measured minimum separation across fold train/validation pairs is 2035 m.
- Matched the three ExtraTrees configurations at 150 trees and identical parameters to isolate input changes. The boosting candidate is a separate algorithm comparison. This differs from the earlier 400-tree assessment.
- Fit imputation inside each fold, never on its validation observations.

## Unresolved issues

The data audit records the available HDF5 fields. It does not find the per-shot AGB standard errors, detailed GEDI quality flags or cloud/shadow mask needed for a complete independent quality audit. Finite-value screening is not cloud screening. The packaged Sentinel-2 acquisition metadata alone does not establish complete date matching with GEDI.

The wider windows provide contextual information, not finer target resolution or exact circular-footprint alignment. No seasonal composites, new climate/soil products, external canopy height or field validation were obtained in this experiment. Those remain candidates requiring source/provenance checks and controlled tests.

## Reproduce

From the project root:

```bash
python -m biomass_carbon.context --data europe/context/development.csv.gz
python -m biomass_carbon.context_report
python -m pytest -q
```

To rebuild the development features, also supply the checksum-verified source files:

```bash
python -m biomass_carbon.context --train cache/AGBD-Lite-train.h5 --val cache/AGBD-Lite-val.h5
```

See [fold scores](results/fold_scores.csv), [out-of-fold predictions](results/oof_predictions.csv.gz), [protocol and feature lists](results/protocol.json), and [data audit](development.csv.audit.json).

The existing European assessment remains frozen. A future independent claim needs a fresh landscape after development choices are fixed. Source data and derivatives remain [CC BY-NC 4.0](../../DATA_LICENSE.md); original code is MIT.
