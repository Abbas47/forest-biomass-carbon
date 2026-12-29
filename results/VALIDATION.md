# Local validation

- Downloaded the actual published `AGBD-Lite-val.h5` file (1,518,491,977 bytes). Its SHA-256 matched the publisher's LFS object checksum: `9093820374d516b27671bd56489b49ed98d2cd8481f819f151ca6f47744cce65`.
- Executed feature extraction against that HDF5, retaining 45,869 real forest observations. No simulated observations enter the delivered training or evaluation tables.
- Executed the complete five-model fitting, model-selection, calibration, spatial/region testing and block-bootstrap workflow twice. The recorded scores reproduced to the reported precision.
- Passed **25 pytest checks**, including radiometric units, terrain slope, spatial leakage rejection, training-only preprocessing, test-independent model selection, finite-sample conformal quantiles, carbon conversion, input integrity and recalculation of delivered scores/coverage.
- Built and installed the editable Python package successfully; checked the `biomass-carbon` command and regenerated all five scientific figure sets through its installed entry point.
- Configured GitHub Actions for Python 3.11 and 3.12. That workflow has not been run on GitHub for this new local project. Local validation used Python 3.12.3; package versions are recorded in `summary.json` and `../requirements-lock.txt`.

Passing these checks verifies implementation and reproducibility. It does not establish field accuracy, calibrated uncertainty under all geographic shifts, official AGBD benchmark comparability or eligibility to issue carbon credits.

## European follow-up

The expanded experiment verified all three source HDF5 checksums, trained and selected European models on separate spatial blocks, and assessed the fresh source test file. It retained 21,794 training, 6,615 tuning, 8,233 calibration and 13,021 test observations. The measured minimum separation between subsets was 2,035 m. All **29 checks passed**, including the new European exclusions, quantile calibration and recalculation of the reported test errors. European results are in `../europe/README.md`.

A cross-file coordinate audit found near-duplicate locations between source files. The European split already excluded these neighborhoods. The global comparator was corrected to apply test-cell and 2 km neighborhood exclusions to both its training and calibration observations. Final reported scores use that corrected comparator; its minimum training-to-test distance is 7,592 m.

## Image-context development experiment

Four spatially grouped folds on 28,409 development observations compared matched ExtraTrees feature sets and a boosting candidate. Existing European test and calibration observations were excluded. All **33 checks passed**, including complete out-of-fold coverage and assessment exclusion checks. No new independent-test score is claimed.

## Research-backed hybrid release

The v0.2 patch CNN/CatBoost experiment, saved model bundle and reserved assessment are documented in `../europe/research/VALIDATION.md`. All **41 local checks passed**. The original source-test assessment remains unchanged. The new reserved rows were used for uncertainty calibration previously; high-biomass failures and that reuse are disclosed.
