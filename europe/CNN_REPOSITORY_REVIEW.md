# CNN biomass repository review

**Research clarification:** the parent AGBD paper documents upstream GEDI and Sentinel screening. Missing Lite flags limit verification, and do not prove unfiltered inputs. See [the research notes](research/RESEARCH_NOTES.md).

Reviewed [CNN_Global_Biomass_Estimation](https://github.com/pinkychow1010/CNN_Global_Biomass_Estimation) at commit e009e399266e3b1e044abc0ecdf3e79b896b2bd3. This is relevant to Project 2, not Sentinel-2 super-resolution. The training pipeline and checkpoints were not executed. Two public numeric prediction archives were loaded with NumPy using allow_pickle=False to independently recompute summary metrics.

## What is useful

- The residual fully convolutional network preserves image layout rather than reducing patches to tabular summary statistics. The baseline has eight residual blocks using depthwise-separable convolutions and optional mean/variance outputs. Dataset generation extracts 32×32 patches; one supplied configuration uses 16×16 random crops. Our 25×25 source patches require an appropriate original implementation and footprint-aware readout/loss.
- GEDI filtering explicitly checks l2_quality_flag, l4_quality_flag and surface_flag and retains relative AGB standard error below 50%. Sentinel-2 matching uses a ±10-day window, scene cloud-cover threshold below 25%, and footprint-centre SCL validity checks. Terrain screening rejects a centre window exceeding 15 degrees slope in the implementation. These are stronger independently auditable checks than our finite-value filter; our packaged subset lacks several required fields.
- The HDF5 schema preserves shot identifiers, GEDI dates, AGB standard errors, source-product names and footprint masks. This is useful provenance to emulate when rebuilding raw-data pairs.
- Training options include biomass/location/land-cover sampling, masked MSE/RMSE or Gaussian NLL, and Monte Carlo dropout variants. These are experimental choices, not automatic solutions to biomass saturation or interval calibration.

## Recomputed saved-array results

Source: results/exp1_test_data.npz and results/exp2_test_data.npz at the pinned commit. Each contains 332,544 paired ground_truth and predicted float32 values. All values were finite. Calculations below use float64 accumulation.

| Saved experiment | README-described inputs | RMSE (Mg/ha) | MAE (Mg/ha) | R² |
|---|---|---:|---:|---:|
| 1 | Sentinel-2 | 82.4298 | 37.7677 | 0.2685 |
| 2 | Sentinel-2, DEM, coordinates | 80.8286 | 35.1247 | 0.2966 |

Experiment 1 RMSE matches the README's rounded 82.4. Experiment 2's stored-array metrics do not exactly reproduce its README row (81.1 RMSE, 35.9 MAE); checkpoint/aggregation provenance would need verification before treating those values as identical results.

The reference range in both files is 6.0054–3968.8079 Mg/ha. Our source subset's labels are bounded near 500 Mg/ha, and our European study areas, forest filtering and spatial validation differ. Neither lower RMSE nor higher R² in our experiment demonstrates that our method outperforms their global CNN.

## Evaluation and implementation cautions

1. Main training code assigns shuffled sample indices to subsets, not geographic blocks. Its loader also constructs weighted samplers for validation and testing. No geographic independence guarantee follows from the label “test” in this path. Other dataset-generation documentation describes a 2020/2021 division; its relationship to every saved experiment is not fully established by this review.
2. The main split helper documents a 70/20/10 train/validation/test ratio but uses n_test to end the validation slice. That implementation yields approximately 70/10/20. This is a documentation/allocation discrepancy, not by itself proof of leakage or invalidity of all results.
3. README preprocessing text contains a contradictory relative-error example using >50; the implemented GEDI filter uses <50. README slope wording uses percent, whereas the inspected implementation computes degrees and thresholds at 15. Consult and validate code instead of copying prose thresholds.
4. Footprint masks supervise labelled locations inside patches. They do not provide independently measured biomass truth at every 10 m pixel. The README's assertion of eliminating field-survey reliance is too strong: this review establishes neither field-independent reference calibration nor replacement of field validation.
5. Weighted test sampling changes the target evaluation distribution. Random geographic sampling and use of coordinates can also change apparent performance. Our primary evaluation should use complete, fixed, geographically excluded observations, with any balanced metrics separately labelled.
6. Gaussian output variance and dropout variation are not automatically calibrated prediction intervals. Coverage must be checked against held-out observations, with reference uncertainty acknowledged.
7. The GitHub API reports no repository license and no license file appears in the inspected tree. Treat architectural ideas and citations separately from permission to redistribute their source/checkpoints. Implement an original baseline or resolve applicable permissions before importing code into the MIT project.

## Recommendation for our next model experiment

Add an original compact residual CNN as a candidate alongside the context-aware tree baseline. Use actual multispectral patches and a central footprint-aware scalar readout or masked loss. Begin with Sentinel-2 only for a clean architecture comparison, then add radar/terrain in a separate ablation. Use training-only normalization, deterministic augmentation that preserves footprint alignment, and the same development spatial folds. Compare original-scale MSE first; test alternative losses or biomass-balanced training separately. Preserve the natural validation/test distribution.

Use our existing development results as the motivation: wider context improved four-fold country-balanced RMSE from 73.87 to 70.67 Mg/ha, but this did not test learned spatial representations. A CNN directly tests that remaining hypothesis. It may or may not improve the score with the available regional sample size.

Before any new independent-accuracy claim, fix choices on development folds and evaluate a fresh landscape. The previously inspected European test must not guide tuning. Rebuilding quality-controlled raw GEDI/Sentinel pairs and obtaining independent field/LiDAR validation remain separate priorities. Do not simply exclude steep terrain to improve scores without explicitly narrowing the study's target population.

## Files inspected

Repository README; src/models/baseline.py; src/configs/dev_config_basemodel_87k.toml; src/dataset_generation/README.md and dataset_generation_utils.py; src/main.py; src/utils/data.py, datasets.py, losses.py, training.py and test_model.py; saved experiment 1/2 numeric prediction files.

No new CNN accuracy result is claimed here. The European model files and reported assessments remain unchanged.
