# European biomass improvement experiment

The study covers **Austria and Greece study areas**, not all of Europe. All observations are real AGBD-Lite satellite/GEDI pairs. The reference is model-derived GEDI biomass, not direct field truth. Data and derivatives retain [CC BY-NC 4.0](../DATA_LICENSE.md).

![Comparison](comparison.png)

## What changed

We expanded development to the published source **training and validation files**, retaining only European forest samples. We compared eight fixed configurations: two Ridge penalties, three histogram-boosting complexities, two ExtraTrees leaf sizes and random forest. We selected **extra_trees_5** using the mean of the two country tuning RMSE values, before evaluating the fresh published source **test file**.

The original global boosting configuration was refitted using its original development table after removing test cells and observations within 2 km of test locations and evaluated on exactly the same fresh European test observations. Thus the primary comparison measures the combined effect of regional training, new training data and model choice; it does not isolate architecture alone.

No GEDI height, target-derived canopy height, coordinates or country names enter the regression features. The 35 optical/radar/terrain features are unchanged. A final audit found near-duplicate coordinates across published files. Both the European experiment and global comparator exclude test cells and nearby test observations; global calibration is filtered too. Source-file names alone do not guarantee geographic independence. Development cells overlapping test cells are removed, as are development observations within 2 km of any test observation. Remaining cells are assigned to training/tuning/calibration with seed 147, plus the existing 1 km grid-edge buffers. The measured minimum separation between any subsets is 2035 m.

## Results

| Study area | Original RMSE | Europe RMSE | Europe R² |
|---|---:|---:|---:|
| all | 80.46 | 72.97 | 0.418 |
| Austria | 100.12 | 89.79 | 0.223 |
| Greece | 58.10 | 54.18 | 0.370 |

All RMSE values are Mg dry aboveground biomass/ha. The paired spatial-block bootstrap 95% interval for original-minus-European RMSE is **[6.01, 8.90] Mg/ha**. It is conditional on the fitted models and available test blocks, not a Europe-wide guarantee.

## Uncertainty

| Interval method | Empirical coverage | Mean width (Mg/ha) |
|---|---:|---:|
| Original global | 88.1% | 211.8 |
| European symmetric | 87.0% | 192.8 |
| European regional CQR | 88.3% | 205.3 |

The symmetric method calibrates absolute residuals of the selected point model. The regional conformalized quantile regression (CQR) method fits separate 5th/95th percentile models on training observations, then calibrates their bounds separately using Austria/Greece calibration observations. Both methods target nominal 90% coverage. CQR is the prespecified adaptive interval, not selected after looking at test results. The point model and quantile models are distinct, so interval bounds need not be centred on the point prediction.

Regional CQR coverage: Austria 89.4%; Greece 87.4%. Spatial dependence and regional shifts mean nominal coverage is not guaranteed. Narrower intervals alone do not demonstrate improvement.

## Data and reproducibility

Counts by country and subset:

```csv
,calibrate,test,train,tune
Austria,2150,6068,9364,2569
Greece,6083,6953,12430,4046
```

The source revision is 45e8b8738bd7f4b6275e49d074af18c7c1df5607. All three raw HDF5 files were verified against publisher SHA-256 checksums. See [source manifest](data.csv.sources.json), [model selection scores](results/tuning.csv), [full results](results/summary.json), [predictions](results/predictions.csv.gz) and [calibration observations](results/calibration.csv.gz).

From the repository root, rerun the model experiment using the bundled European feature table:

```bash
python -m biomass_carbon.europe --data europe/data.csv.gz --results europe/results
python -m biomass_carbon.europe_report
python -m pytest -q
```

To rebuild the table from original data, download the pinned AGBD-Lite train/val/test HDF5 files and supply their local paths:

```bash
python -m biomass_carbon.europe --train cache/AGBD-Lite-train.h5 --val cache/AGBD-Lite-val.h5 --test cache/AGBD-Lite-test.h5 --data europe/data.csv.gz --results europe/results
```

## Interpretation limits

These scores use additional geographic exclusions and a European subset; they are not the official AGBD benchmark scores. The earlier Nepal result cannot be compared directly with European RMSE because the geography and target distributions changed. Only the same-test original-versus-European comparison above measures improvement here.

GEDI label noise, incomplete quality metadata, footprint/grid mismatch, forest-class uncertainty and temporal alignment limits remain. We cannot independently verify patch geolocation from this packaged HDF5 beyond its provided coordinates and centre-window convention. This work does not validate biomass outside Austria/Greece, high biomass beyond the dataset range, temporal carbon change or credit eligibility. Carbon density remains conditional on the assumed 0.47 fraction; field validation is still needed.
