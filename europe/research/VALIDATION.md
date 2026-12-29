# Research release validation

- Verified the pinned source training and validation HDF5 SHA-256 checksums before caching imagery. No previously inspected source-test HDF5 was opened by the new experiment.
- Prepared 36,642 observations: 25,588 development, 2,821 interval calibration and 8,233 reserved point assessment. Complete geographic cells stay within one role; measured minimum role separation exceeds 2 km.
- Completed four spatial development folds, including inner geographic stopping for each CNN fit, tabular ablations, rare-target weighting and a location-only control. A fixed blend grid selected 50% location/season-aware CatBoost and 50% unweighted patch CNN.
- Recorded plan/input checksums and froze selection before the reserved point assessment. Previously used uncertainty-calibration rows are disclosed as such; these are not pristine external test data.
- Refit the selected components and matched baseline configurations on the current development rows. Fitted independent quantile models and calibrated intervals using the separate interval-calibration role.
- Recalculated overall/country/bin metrics, spatial-block bootstrap intervals, uncertainty coverage/width and distance diagnostics. High-biomass failures, including worse Greek dense-forest errors, remain in the report.
- Reloaded the saved CatBoost, CNN and preprocessing artifacts. Predictions and interval endpoints match the eight-example replay within the declared floating-point tolerance. The command-line inference entry point also executed successfully.
- Passed **41 local pytest checks**, including training-only raster statistics, valid weighting, CNN gradients, role separation, out-of-fold membership, plan/selection integrity, recalculation of reported scores and saved-model replay.
- Added CPU research dependencies and a GitHub Actions research job. That new job is configured but has not been executed on GitHub in this local project.

Artifacts include exact library versions in `results/frozen_selection.json`, source/cache provenance in `cache_manifest.json`, and trained-file checksums in `results/model_checksums.json`. Large raster caches are rebuilt from the documented sources and are not bundled.

Successful software checks do not establish field accuracy, conditional high-biomass coverage, Europe-wide transfer, temporal monitoring accuracy or carbon-credit eligibility.
