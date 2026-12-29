# Research decisions behind the new experiment

This is Project 2 (biomass/carbon stocks). Project 1 (super-resolution) is unchanged.

## Research consulted

- [Sialelli et al., AGBD, ISPRS Annals 2025](https://doi.org/10.5194/isprs-annals-X-G-2025-829-2025): motivates learning from multisource patches with geographic covariates and evaluating different input combinations. [Author repository](https://github.com/ghjuliasialelli/AGBD).
- [Lang et al., A high-resolution canopy height model of the Earth, 2023](https://doi.org/10.1038/s41559-023-02206-6): motivates residual spatial networks and a separate, softened rare-target balancing experiment. Height estimation is a different target; this is methodological inspiration, not a biomass accuracy guarantee. [Author repository](https://github.com/langnico/global-canopy-height-model).
- [Yang et al., Delving into Deep Imbalanced Regression, ICML 2021](https://proceedings.mlr.press/v139/yang21m.html): motivates treating continuous-target imbalance explicitly. We test clipped square-root frequency weights, not a reproduction of their LDS/FDS algorithms. [Author repository](https://github.com/YyzHarry/imbalanced-regression).
- [CNN_Global_Biomass_Estimation](https://github.com/pinkychow1010/CNN_Global_Biomass_Estimation): relevant patch-based GEDI biomass workflow; its reported results and random/reweighted sampling were reviewed separately. We do not import its code or checkpoints.
- [CatBoost regression documentation](https://catboost.ai/docs/en/concepts/python-reference_catboostregressor): implementation reference for the stronger tabular baseline.

## Corrections to the earlier diagnosis

The parent AGBD paper documents upstream GEDI screening and scene-classification-based Sentinel patch selection. Missing quality fields in Lite constrain independent verification; they do not establish that unfiltered data caused our error.

The Lite card calls its elevation layer Copernicus DEM, while the parent paper/repository identify AW3D30, a surface model. The cache lacks source-product identifiers to resolve this independently. Treat derivatives of this layer as surface-elevation/slope proxies, not verified bare-earth terrain. No new slope threshold is imposed.

Geographic covariates are not intrinsically target leakage. They are useful available priors if validation separates locations and the claimed prediction domain is explicit. Our new model tests them under geographic holdouts; results cannot establish transfer to new countries.

## Implemented hypotheses

1. **Better spatial representation:** an original compact residual CNN consumes optical, radar, supplied elevation and land-cover patches. A central readout and context readout are combined with tabular features. A 15-pixel learned window complements 9/25-pixel tabular context. This approximately 13k-parameter CPU model is not a replication of a paper's large GPU model.
2. **Geography and acquisition season:** sine/cosine location encodings and annual phase of the supplied Sentinel acquisition-day offset are tested as separate added covariates. Annual phase uses the source relative-day convention; it is not a reconstructed GEDI acquisition date.
3. **Rare high biomass:** mildly clipped inverse-frequency weighting is tested separately for CatBoost and for CNN head-only fine-tuning. Any high-biomass bias gain must be weighed against errors at low biomass and overall RMSE.
4. **Complementary errors:** a fixed grid of CNN/tree convex blends is selected using development out-of-fold predictions only.
5. **Prediction uncertainty:** symmetric residual intervals and a prespecified country-calibrated quantile model use separate interval-calibration rows. Learned variances or ensemble spread alone are not treated as calibrated coverage.

## Frozen evaluation design

- Development, interval calibration and assessment are assigned by complete geographic cells. Original cell-edge buffers are preserved and separation is measured.
- Four spatial development folds select the candidate. CNN epoch choice uses additional inner stopping cells, not outer evaluation labels. Imputation, scaling, pixel statistics and balancing weights fit training observations only.
- Candidate specifications are recorded in plan.json before assessment. The chosen configuration and input/plan checksums are frozen before point assessment.
- The 8,233 assessment rows were previously used for uncertainty calibration in the earlier European experiment. They are excluded from this experiment's development and interval calibration. They provide a new reserved point assessment, but are **not pristine external validation**.
- Previously inspected source-test imagery is not opened. No accuracy claim is made for a new continent, country, field inventory or unobserved year.
- Matched centre-window, prior 400-tree ExtraTrees and context-aware baselines are refitted on the same development rows for assessment.
- Report country-level errors, biomass-bin bias, spatial-block bootstrap intervals, coverage and width. Do not select the final model from assessment scores.

## Reproducibility and scope

All neural code here was written for this project and trained from scratch. CatBoost and scikit-learn are established libraries. AGBD data and derivatives retain CC BY-NC 4.0 terms. No pretrained canopy-height map or GEDI height predictor is introduced.

The source files are checksum pinned. A derived image cache can be rebuilt with the research_data command. Large raster caches are kept outside the deliverable archive. The provided experiment scripts reconstruct selection and assessment from that cache.

No guaranteed error reduction is assumed. Negative experiments are retained, including cases where reweighting worsens total error.
