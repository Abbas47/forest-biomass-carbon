# Repository comparison and diagnosis

**Research clarification:** the parent AGBD paper documents upstream GEDI and Sentinel screening. Missing Lite flags limit verification, and do not prove unfiltered inputs. See [the research notes](research/RESEARCH_NOTES.md).

Inspected ForestCarbonPotentialProject at commit 3feaac9a889c71b46a56de727de17180dca9394a and Forest-SOC-Biomass at af3674ea6084d780e4a455b9296a78be02d73647. This is a code/method review, not a reproduction of their results. Their pipelines were not executed.

## Main conclusion

Our current footprint experiment has limited ecological/structural predictors and incompletely auditable reference quality. Switching estimators improved performance but did not resolve those limitations. The other repositories address different scientific questions and scales; their figures are not directly comparable to our spatial-test RMSE.

## What the repositories do

- [ForestCarbonPotentialProject](https://github.com/LidongMo/ForestCarbonPotentialProject): individual-tree allometry and wood density, plot aggregation, canopy-cover adjustments, spatial subsampling, environmental predictors, random-forest ensembles and existing/potential carbon maps. The inspected STEP_08 notebook uses climate, soil, hydrology, terrain, human pressure and tree cover, with log-scale responses and ordinary random folds for tuning. Separate STEP_15 scripts implement buffered spatial evaluation (including a 100 km buffer). Some inventory inputs are sample-only/restricted; the code is not a complete open replacement for our reference data.
- [Forest-SOC-Biomass](https://github.com/ecozihaochen/Forest-SOC-Biomass): soil carbon stock/flux/turnover relationships with biomass, using processed environmental inputs/PCA, XGBoost, SHAP and causal forests. The README describes 41,899 soil profiles and kilometre-scale output products. This is not an equivalent optical/radar-to-GEDI footprint benchmark.
- [Mo et al., Nature 2023](https://www.nature.com/articles/s41586-023-06723-z): the reported average R² of 0.72 for agreement between ground-sourced and satellite-derived maps at approximately 1 km² is a different statistic from held-out footprint prediction accuracy.

## Confirmed limitations of our code and experiment

1. We summarize the central 3×3 window of a 25×25 patch. This discards broader spatial structure. We use no seasonal history, independent canopy-height layer, stand age or explicit forest-type predictor. Climate and soils are absent. These gaps are plausible contributors, not experimentally established causes of all error.
2. The optical valid-fraction check counts finite reflectance values. It does **not** screen clouds/shadows. Upstream masking may exist, but available metadata does not independently verify it. We also lack per-shot GEDI AGB uncertainty and a complete quality/date-alignment audit.
3. A uniform 30×30 m window approximates a 25 m GEDI footprint. The support shapes and native sensor resolutions differ. Exact footprint/plot matching and sensitivity to scale deserve more attention.
4. Predictions compress toward the mean. On the independent Austria test, reference values averaging 31.85 Mg/ha in the 0–50 bin receive mean predictions of 91.77. Reference values averaging 340.21 in the 300–400 bin receive 194.25. In the 400–501 bin, 442.16 becomes 194.44. This explains large local errors despite low aggregate bias. See the accompanying error-bin table.
5. GEDI labels are model-derived estimates. Without independent reference observations we cannot attribute a numerical fraction of the error to label noise, alignment or our model.
6. Two study areas and one spatial allocation do not establish Europe-wide performance. A 2 km exclusion prevents very close neighbours but does not establish an adequate ecological decorrelation distance.
7. Eight fixed candidate configurations are baseline tuning, not an exhaustive search. However, both reference projects also use tree methods; estimator choice alone is not the main demonstrated difference.

The observed high-biomass underprediction is compatible with limited predictive information, averaging, saturation and noisy/misaligned references. It does not prove which mechanism dominates. Our overall R² of 0.418 demonstrates predictive skill, while RMSE 72.97 Mg/ha remains inadequate for precise local carbon accounting.

## Comparisons that would mislead us

- In [2_model_get_shap_of_soc.R](https://github.com/ecozihaochen/Forest-SOC-Biomass/blob/main/2_model_get_shap_of_soc.R), the exported observed/predicted biomass CSV uses the final model on its training matrix. CV tuning also exists, but that particular CSV is not independent-test accuracy. This observation does not invalidate the entire paper or its other analyses.
- Across-model percentile maps or confidence intervals for mean predictions are not equivalent to prediction intervals for new noisy footprint observations. Narrower reported uncertainty can concern a different quantity.
- Log-target R², raw-biomass R² and between-map R² are different statistics. Different spatial scales and target variances also prevent direct RMSE comparisons.
- Averaging biased, sparse GEDI samples is not automatically a valid kilometre-scale reference. Coarser-scale evaluation requires a defined target and representative support.
- SHAP and causal forests do not automatically improve prediction or establish causality. Adding GEDI height from the same waveform would change input availability and reference dependence; independent height products need provenance checks.

## Recommended next experiment

1. Keep footprint-scale EO prediction as the primary task; define any coarser-scale experiment separately.
2. Obtain reference-quality/date metadata or independent European field/LiDAR-supported validation. Separate product agreement from field accuracy.
3. Test 3×3, 9×9 and 25×25 context, seasonal imagery and independent structural predictors. Add forest type and environmental covariates in controlled ablations.
4. Compare original-scale/log-target models and XGBoost/CatBoost with current ensembles under nested spatial tuning. Check retransformation bias, high-biomass errors, MAE/RMSE and interval coverage/width together.
5. Freeze development before testing a fresh landscape. The existing European test has now been examined diagnostically and must not become a tuning set for a new independent-accuracy claim.

No new accuracy improvement is claimed by this review. These changes need to be tested; a target R² or error threshold cannot be promised in advance.
