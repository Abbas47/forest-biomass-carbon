# Satellite Biomass Estimation & Uncertainty

A reproducible GeoAI study of forest aboveground biomass using Sentinel-2, ALOS PALSAR-2 and GEDI reference estimates. It combines a compact residual CNN with CatBoost, evaluates geographically separated observations, and investigates when apparently good average performance hides unreliable local predictions.

**Research question:** How much can satellite fusion improve biomass estimation, and when do spatial transfer, reference uncertainty and measurement scale limit its use?

**Current result:** 8.8% lower RMSE than a matched tree baseline on 8,233 reserved spatial observations. Dense-forest errors remain large. A follow-up recovered missing reference metadata, retained four inconclusive correction experiments, and tested an inventory-style estimator for average biomass.

![Matched spatial assessment and uncertainty](europe/research/comparison.png)

## Results at a glance

| Evaluation | Baseline | Selected approach | Interpretation |
|---|---:|---:|---|
| Reserved spatial assessment RMSE | 66.55 | **60.72 Mg/ha** | 8.8% lower; same observations and training pool |
| Reserved assessment MAE | 48.12 | **41.92 Mg/ha** | Error against GEDI reference estimates |
| Nominal 90% adaptive intervals | — | **90.4% coverage** | Overall coverage hides dense-forest failures |
| Four-fold development RMSE after correction tests | 67.094 | 67.068 at best | Difference is inconclusive; original hybrid retained |
| Mean-estimation RMSE with 120 sampled records | 7.32 | **5.76 Mg/ha** | Sampling demonstration over existing records, not new field validation |

**Assessment qualification:** the reserved rows were used for uncertainty calibration in an earlier experiment. They were excluded from the current model's fitting, selection and interval calibration, but are not a pristine external test. Reference values are GEDI model-derived estimates, not independent field measurements. Development, assessment and mean-estimation metrics above answer different questions and must not be compared as one accuracy progression.

Read the [model and assessment report](europe/research/README.md), [industry/data-quality investigation](europe/industry/README.md) and [verification record](europe/industry/VALIDATION.md).

## What this project contributes

- **Geospatial engineering:** pinned source checksums, Sentinel reflectance-offset handling, radar calibration, missing-data masks, feature extraction and reproducible raster caching.
- **Model development:** an original compact CNN implementation trained from scratch, contextual CatBoost, spatial cross-validation, controlled ablations and a development-selected ensemble. Established methods are used; no new state-of-the-art architecture is claimed.
- **Evaluation design:** complete-cell holdouts, geographic buffers, separate model selection and interval calibration, location-only controls and paired spatial-block comparisons.
- **Reference-data investigation:** consistent metadata recovery for 33,380/36,642 observations, explicit decoding of unknown phenology flags, acquisition-lag analysis and tested geometry/weighting variants.
- **Uncertainty and inventory inference:** adaptive conformal intervals, conditional coverage audits, and a stratified difference estimator with finite-population sampling uncertainty.
- **Reproducible software:** saved trained components, eight-example inference replay, reported environments, numerical provenance and 47 local passing tests. GitHub Actions is configured; no hosted CI result is claimed before publication.

The satellite observations, GEDI reference models and AGBD dataset are third-party work. Attribution and licensing are below.

## Method

```mermaid
flowchart LR
    A[Sentinel-2 + radar + terrain] --> B[Verified preparation and spatial splits]
    B --> C[Patch CNN and contextual CatBoost]
    C --> D[Spatial evaluation and interval calibration]
    D --> E[Biomass estimates and failure analysis]
    E --> F[Sampling-based mean estimation demonstration]
```

The European experiment contains 25,588 development, 2,821 interval-calibration and 8,233 reserved assessment observations from Austria/Greece study boxes. The minimum role separation exceeds 2 km. CNN training uses an inner spatial stopping split; outer development folds score candidate models. The selected predictor blends CNN and geographic/season-aware CatBoost predictions equally. Geographic inputs support regional interpolation; they do not establish transfer across Europe.

The [earlier global pilot](PILOT.md) also documents weak transfer to the unseen Nepal study area. Its source files, partitions and scores differ from the European experiment.

## Run the saved-model example

Python 3.11+; CPU execution was tested. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install '.[dev,research]'

python -m biomass_carbon.research_predict \
  --features europe/research/example_features.csv \
  --patches europe/research/example_patches.npy \
  --output run-output/example_predictions.csv

python -m pytest -q
```

This replays eight prepared real-data examples; it does not train the model or download the full imagery dataset. Expected predictions are bundled in [example_expected_predictions.csv](europe/research/example_expected_predictions.csv). Preprocessing artifacts are local, project-generated files; load serialized artifacts only from a trusted checkout.

For CPU-only PyTorch installation, use the appropriate official PyTorch package for your platform before installing the research extras. The tested research versions are in [frozen_selection.json](europe/research/results/frozen_selection.json); the original pilot environment is in [requirements-lock.txt](requirements-lock.txt).

## Reproduce the experiments

| Task | Instructions and evidence |
|---|---|
| Rebuild inputs, train and assess the hybrid | [Research reproduction guide](europe/research/README.md#reproduce) |
| Inspect model selection and data roles | [Frozen plan](europe/research/results/plan.json), [selection](europe/research/results/frozen_selection.json) |
| Reproduce metadata, correction and sampling experiments | [Industry experiment guide](experiments/industry/README.md) |
| Audit reference quality and missing matches | [Metadata provenance](europe/industry/metadata_provenance.json) |
| Inspect geographic-transfer pilot | [Pilot report](PILOT.md), [pilot results](results/RESULTS.md) |

Full image-cache reconstruction requires the pinned original HDF5 files, approximately 6.9 GB for training and validation combined. Large original imagery and generated image caches are not bundled. Compact derived tables, predictions, figures and the saved example are included.

## Findings that constrain use

1. **Dense forests remain difficult.** The selected model underestimates high biomass. None of the 14 Greek assessment references above 400 Mg/ha falls inside its nominal 90% adaptive interval. Aggregate coverage does not establish reliable local carbon accounting.
2. **Data corrections require evidence.** Circular support, small positional offsets, repeated-reference weights and uncertainty/lag weights did not clearly improve spatial development error. The current model was retained rather than reporting a negligible change as progress.
3. **Prediction support differs from image resolution.** A 10 m grid does not establish independent 10 m biomass accuracy. GEDI footprints are about 25 m, native band resolutions vary, and super-resolution is not an independent structural measurement.
4. **Maps and inventories answer different questions.** A probability-sampling demonstration improved estimation precision for the existing record collection. It does not turn GEDI tracks into an area-representative forest inventory. Independent plots, suitable sampling weights and aligned airborne LiDAR are the next validation requirement.
5. **Carbon stock is not a credit.** AGB × 0.47 is a conditional aboveground carbon-density conversion. This project does not establish stock change, soil/belowground carbon, additionality, leakage, permanence or verified credits.

The [industry review](europe/industry/README.md) compares these limits with CEOS, FAO, PathFinder, JRC, GCOS and a Verra methodology, using linked primary sources. It makes no claim of operational certification or universal accuracy-standard compliance.

## Repository map

```text
biomass_carbon/       Preparation, modelling, inference and statistical helpers
tests/               Numerical, leakage, result-integrity and inference checks
europe/research/     Current hybrid model, results, provenance and replay example
europe/industry/     Metadata audit, correction experiments and inventory demonstration
experiments/industry/ Reproduction scripts for the latest investigation
results/             Original geographic-transfer pilot results
PILOT.md             Earlier experiment documentation
```

## Data, attribution and license

Original software is [MIT](LICENSE). AGBD source data, derived features, figures, predictions and data-derived trained artifacts retain **CC BY-NC 4.0** terms. The code license does not grant commercial rights to those materials. See [DATA_LICENSE.md](DATA_LICENSE.md).

- Sialelli, G., Peters, T., Wegner, J. D. and Schindler, K. (2025). [AGBD: A Global-scale Biomass Dataset](https://doi.org/10.5194/isprs-annals-X-G-2025-829-2025). [AGBD-Lite](https://huggingface.co/datasets/prs-eth/AGBD-Lite), [AGBD_raw](https://huggingface.co/datasets/prs-eth/AGBD_raw).
- [IPCC 2006 Guidelines, Volume 4, Chapter 4](https://www.ipcc-nggip.iges.or.jp/public/2006gl/pdf/4_Volume4/V4_04_Ch4_Forest_Land.pdf): carbon-density accounting context.

Related portfolio projects: [canopy-height estimation](https://github.com/Abbas47/forest-height-ml) and [Sentinel super-resolution benchmarking](https://github.com/Abbas47/sentinel-sr-benchmark). These address different targets; this biomass study does not claim to derive physical structure from generated image detail.
