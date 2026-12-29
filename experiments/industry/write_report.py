from pathlib import Path
import json,numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[2];out=root/'europe/industry'
g=pd.read_csv(out/'geometry_summary.csv');q=pd.read_csv(out/'quality_summary.csv');comparison=pd.read_csv(out/'correction_comparison.csv');demo=pd.read_csv(out/'inventory_simulation_summary.csv')
lookup=dict(zip(g.model,g.mean_macro_rmse));lookup.update(dict(zip(q.model,q.mean_macro_rmse)))
chosen=demo[(demo.sample_per_stratum==60)&(demo.method=='Difference estimator')].iloc[0];direct=demo[(demo.sample_per_stratum==60)&(demo.method=='Sample mean')].iloc[0]
fig,ax=plt.subplots(figsize=(9,4.2));labels=['Circular footprint','Small-offset mixture','Repeated-reference weights','Uncertainty + lag weights'];x=np.arange(len(comparison));means=comparison.baseline_minus_candidate_macro_rmse.to_numpy();low=comparison.block_bootstrap_95_low.to_numpy();high=comparison.block_bootstrap_95_high.to_numpy()
ax.errorbar(means,x,xerr=np.array([means-low,high-means]),fmt='o',color='#077f85',capsize=4);ax.axvline(0,color='#667085',ls='--');ax.set_yticks(x,labels);ax.invert_yaxis();ax.set_xlabel('Baseline minus candidate development RMSE (Mg/ha)\nPositive means improvement; 95% spatial-block bootstrap intervals');ax.grid(axis='x',alpha=.2);ax.set_title('No clear accuracy gain from the four correction candidates');fig.tight_layout();fig.savefig(out/'correction_comparison.png',dpi=170);fig.savefig(out/'correction_comparison.pdf');plt.close(fig)
report=f'''# Industry and data-quality review — European biomass project

Decision: retain the v0.2 hybrid predictor. The new tests do not establish a useful footprint-accuracy improvement. Build the next release around independently calibrated biomass mapping and probability-based inventory estimation, with explicit measurement support and uncertainty. Do not present this as a carbon-credit calculator.

This phase concerns project 2. Project 1's super-resolution benchmark remains separate; generated 1 m texture is not a new independent biomass measurement.

## What was actually tested

All four candidates use the same 25,588 development observations, four country-stratified spatial folds, unchanged GEDI targets, CatBoost settings and fixed 50:50 blend with the existing out-of-fold CNN. Existing calibration and assessment observations were excluded from fitting and selection. No new assessment score is claimed: the old assessment has already been examined, and rerunning it would be retrospective.

| Development candidate | Mean country/fold RMSE, Mg/ha |
|---|---:|
| Existing hybrid | {lookup['baseline_blend']:.4f} |
| Area-weighted 25 m circular footprint | {lookup['circle25_blend']:.4f} |
| 25 m circle mixed over ±5 m offsets | {lookup['jitter5_blend']:.4f} |
| Training weights for likely repeated references | {lookup['reference_duplicate_weight_blend']:.4f} |
| Training weights for uncertainty and acquisition lag | {lookup['quality_weight_blend']:.4f} |

The largest apparent gain is only 0.026 Mg/ha. Every paired spatial-block bootstrap interval includes zero. These are exploratory comparisons of existing OOF predictions, not a fresh independent performance certificate. Geometry variants assume a centred source pixel because exact shot-to-image subpixel phase is unavailable; they are sensitivity tests, not verified registration fixes. Hard cases stayed in every validation fold.

![Correction comparison](correction_comparison.png)

## Data correction: evidence, actions and limits

I recovered scalar metadata from 272 geographically targeted public Parquet shards at pinned AGBD_raw revision `4cdb0d2a6b82574dd0db060d09a966438b66b18c`. No imagery arrays were retrieved in this recovery. Metadata matched 33,380/36,642 Lite observations (91.1%): all 14,083 Austria-box observations and 19,297/22,559 Greece-box observations. Match candidates had to lie within 3 m, have the same S2 acquisition date and agree in AGB within 0.001 Mg/ha. All accepted quality/date/height vectors were consistent; actual maximum match distance was 0.23 m. Lite lacks original shot IDs, so this is a consistent metadata match rather than an independently verified shot-ID join.

The host began rate limiting retrieval; it was stopped. The remaining 3,262 records retain missing metadata. Missingness is not random geographically and must not be interpreted as poor observation quality.

| Audit finding | Interpretation and action |
|---|---|
| Every matched sensitivity is ≥0.95 | Supports documented upstream screening. We did not discover an unfiltered GEDI dataset. |
| No documented leaf-off=1 records; 202 raw values are 255 | **Corrected metadata decoding:** accept only documented 0/1 values; retain 255 as unknown, preserving the raw value. Counting every nonzero value as leaf-off would be wrong. This does not change predictor inputs or targets. |
| Median S2–GEDI lag: Austria 53 days; Greece 58 days | About 25% of matched records exceed 90 days. Timing is a credible data limitation, not proof that lag caused the observed error. Conservative training weights did not resolve it. Need genuinely contemporaneous imagery to test that change. |
| Median recovered AGB SE ≈7.68 Mg/ha | An uncertainty field, not a corrected target, complete field-error budget or justification for subtracting noise from RMSE. Shared GEDI model errors may be correlated. |
| Multiple raw records sometimes match a Lite reference | Consistent duplicate vectors are accepted; training-fold reference weighting was tested. No cross-fold reference values determined weights. |
| Recovered regional source labels extend to about 500 Mg/ha, with none above 500 | Observed source response coverage, not proof of an undocumented clipping rule. Do not extrapolate the current product to arbitrary dense forests or manufacture a missing high-biomass tail. |
| Source surface-elevation provenance differs between documentation sources | Treat supplied elevation and slope as proxies. Do not claim verified bare-earth slope or apply another terrain correction without checking original product processing. |

NASA documents the binary phenology flag, footprint predictions and associated SE in the [GEDI L4A guide](https://daac.ornl.gov/GEDI/guides/GEDI_L4A_AGB_Density_V2.html). The parent AGBD publication already documents quality/beam/sensitivity and image screening: [AGBD paper](https://doi.org/10.5194/isprs-annals-X-G-2025-829-2025). Our existing reflectance offset, radar dB conversion, missing-data masks, spatial buffering and reference-height leakage controls remain in force.

We did **not** delete high-error dense-forest observations, shift each image until it best fitted its target, smooth labels with neighbours, substitute another predicted biomass map as ground truth or use GEDI height from the target shot as a predictor. Those changes can inflate a score without establishing better biomass measurement.

## Comparison with operational practice

There is no universal industry rule saying a 25 m footprint regressor must have RMSE below a single percentage. Validation support, independent references, reporting unit and uncertainty definition determine whether a comparison is meaningful.

| Reference/practice | What it requires or demonstrates | Implication for this project |
|---|---|---|
| [CEOS biomass validation protocol](https://doi.org/10.5067/doc/ceoswgcv/lpv/agb.001) | Appropriate independent field/airborne references, matching scale and time, and uncertainty accounting. | Spatial holdouts are useful; GEDI-reference holdouts are not independent field validation. Obtain contemporaneous plot/ALS references. |
| [FAO forest inventory guidance](https://www.fao.org/sustainable-forest-management-toolbox/modules/forest-inventory/1/en?tabInx=1) | Field measurements and a sampling design alongside remote sensing. | An area stock estimate needs a forest sampling frame, plot inclusion probabilities and suitable inference. |
| [PathFinder pan-European product](https://zenodo.org/records/13143235) | Roughly 151,000 NFI plots, 10 m maps and reported AGB relative RMSE of 53–73% by processing region; maps intended primarily as auxiliary information for model-assisted estimation. | Large plot-level errors also occur in serious operational mapping. Its authors warn about high-biomass underestimation and biased totals from simply summing map pixels. |
| [JRC biomass mapping](https://forest.jrc.ec.europa.eu/en/activities/forestbioeconomy/biomassmapping/) | Integrates inventory/statistical information and discusses bias, sensor insensitivity and spatial-support mismatch. | Regional totals and definitions need independent harmonization/calibration; pixel fit alone is insufficient. |
| [GCOS biomass requirements](https://gcos.wmo.int/site/global-climate-observing-system-gcos/essential-climate-variables/above-ground-biomass) | Goal/breakthrough/threshold resolutions of 10/100/1000 m and 2-sigma uncertainty of 10/20/30%. | These are climate-product requirements, not equivalent to footprint RMSE. We cannot claim compliance by comparing a GEDI holdout RMSE with a 2-sigma target. |
| [Verra VM0047 v1.1](https://verra.org/methodologies/vm0047-afforestation-reforestation-and-revegetation-v1-1/) | Its area-based ARR approach combines remote sensing and plot sampling, with a dynamic baseline/additionality assessment and applicable leakage accounting. | An AGB stock model and a fixed carbon fraction do not establish additional removals or verified credits. This is one methodology example, not a universal carbon-market standard. |

Our retained assessment RMSE is **60.72 Mg/ha**, versus **66.55** for the matched earlier baseline; RMSE/mean GEDI reference is about **59.0%** overall (49.8% Austria, 62.9% Greece). These percentages are numerically in the range reported by PathFinder, but the references, supports, regions and validation designs differ. They do not demonstrate parity or superiority. The average 90% interval coverage also hides severe high-biomass undercoverage, including 0/14 covered Greek assessment records above 400 Mg/ha. Keep that limitation visible.

## A tested solution for the estimation task

I implemented a stratified finite-population difference estimator:

`estimated mean = map-predicted population mean + probability-sampled mean residual`, separately by stratum and combined with population weights.

This retains measured residuals to correct map-related mean bias. The implementation includes finite-population correction and approximate Welch–Satterthwaite t intervals. It requires fixed predictions, equal-area population units (or an equal-weight record frame), and SRS without replacement within strata. Clustered or unequal-probability inventories require corresponding estimators and variance calculations.

**Test:** 1,000 repeated stratified probability samples from the fixed collection of 8,233 existing assessment records, with predictions held fixed. The records and their existing GEDI reference values are real; the sample selections are simulated. At 60 sampled records per region (120 total):

- Direct sample mean RMSE: **{direct.rmse_mean_mg_ha:.2f} Mg/ha**.
- Prediction-assisted difference estimate RMSE: **{chosen.rmse_mean_mg_ha:.2f} Mg/ha**, a **{100*(1-chosen.rmse_mean_mg_ha/direct.rmse_mean_mg_ha):.1f}% reduction**.
- Mean 95% interval width: **{direct.mean_interval_width:.2f} → {chosen.mean_interval_width:.2f} Mg/ha**.
- Empirical coverage of the known record mean: **{100*chosen.coverage95:.1f}%**.

![Inventory estimation demonstration](inventory_demo.png)

This is evidence that the existing predictions can improve sampling precision for this finite record collection. It is **not** a new footprint-model accuracy result, a measured country/project forest-area stock or an independently validated field inventory. GEDI label uncertainty is excluded from these sampling intervals; the original convenience/track sample cannot represent every forest hectare merely because it is large. The uncorrected predicted record mean is 101.44 versus 102.90 Mg/ha reference; its small aggregate bias does not resolve conditional dense-forest bias.

## External-reference check

I downloaded and inspected the 2020 500 m table from [AGBref v2](https://zenodo.org/records/20793072), verified its archive MD5 and examined its quality flags. In our Austria study box there are 3,733 cells but zero passing all strict quality flags; the nearest reference centroid to any modelled footprint is about 675 m away. The Greece box has no reference cells. There are no valid direct validation pairs here. Centroid proximity alone would not establish polygon overlap or matching support in any case. Do not compare a single 25 m GEDI footprint against a 500 m cell average or average a few sparse shots and call it complete cell biomass.

## Concrete next implementation

1. **Define the operational quantity:** biomass density for a chosen reference year plus project/stand mean and stock from a documented forest-area frame. Use an equal-area projection such as EPSG:3035 for area calculations. Treat footprint, 100 m reporting cell and project mean as different supports.
2. **Acquire a small independent European calibration/validation site:** exact-position inventory plots with species, DBH/height, allometry and measurement uncertainty; contemporaneous independent ALS covering the same area. Public modelled canopy-height/biomass products can share GEDI training lineage and are not automatically independent truth. Obfuscated plot coordinates are not suitable for precise footprint matching.
3. **Build analysis-ready inputs:** season/year-matched Sentinel-2 composites with original cloud/shadow masks, documented radar acquisition years and processing, independent ALS structural features and verified terrain data. Check co-registration against independent image/terrain structure before fitting, record the transformation and verify it on separate data. Never optimize a separate spatial shift against every biomass target. Resampling native 20/60 m bands or super-resolving imagery does not create 10/1 m physical information.
4. **Fit and compare controlled models:** retain the current hybrid as a baseline; compare a local/hierarchical structural model using independent canopy height/cover, species/ecoregion and calibrated spectral/radar features. Preserve high-biomass coverage and report bias, RMSE and uncertainty by forest type, biomass range, slope, lag and distance to training. Use spatial/site/year holdouts with independent final validation.
5. **Estimate stock using the actual sampling design:** combine the wall-to-wall auxiliary map with probability-sampled residuals. Estimate sampling and reference/allometric/model uncertainty appropriately, retaining shared-error and cluster structure. Do not replace this with independent pixel-error summation or blanket national rescaling.
6. **Release only what has been validated:** footprint research estimates now; operational area/stock estimates only after the independent reference and sampling requirements are met. Add carbon-change accounting, baseline, other required pools and verification only when the selected application/methodology supports them.

The next useful data investment is exact, independent structural and inventory reference data. A larger CNN trained on the same single-date inputs and GEDI targets is not yet supported as the highest-value step.

## Reproducibility

Numerical plans, OOF predictions, comparison intervals, recovered metadata provenance, external-reference gate and sampling simulation outputs are stored beside this report. Scripts are in `experiments/industry/`; statistical and geometry helpers are in `biomass_carbon/inventory.py`, `footprint.py` and `quality.py`. The v0.2 deployed models and frozen results are unchanged. Original code remains MIT; AGBD-derived data/results retain CC BY-NC 4.0 restrictions. See `../../DATA_LICENSE.md`.
'''
(out/'README.md').write_text(report)
(out/'decision.json').write_text(json.dumps({'point_model_action':'retain v0.2 hybrid; do not replace with an indistinguishable correction variant','new_assessment_performed':False,'new_development_training_runs':16,'development_rows':25588,'folds':4,'correction_candidates':4,'blending':'fixed 0.5 existing OOF CNN + 0.5 candidate CatBoost','metadata_matched':33380,'metadata_total':36642,'metadata_flag_unknown_255':202,'precision_demo_sample_total':120,'precision_demo_rmse_direct':float(direct.rmse_mean_mg_ha),'precision_demo_rmse_assisted':float(chosen.rmse_mean_mg_ha),'precision_demo_coverage95':float(chosen.coverage95),'next_data':'Contemporaneous exact-position independent field plots and ALS; probability sampling frame.'},indent=2))
print('Wrote industry report and figures')
