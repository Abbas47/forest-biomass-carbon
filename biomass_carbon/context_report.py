"""Render the development-only image-context experiment."""
import json
from pathlib import Path
import pandas as pd
from .report import plt

def render():
    root=Path('europe/context');results=root/'results'
    summary=pd.read_csv(results/'summary.csv');protocol=json.loads((results/'protocol.json').read_text())
    labels={'centre_extra_trees':'Centre window · ExtraTrees','context_extra_trees':'Wider context · ExtraTrees','context_forest_type_extra_trees':'Context + forest type · ExtraTrees','context_forest_type_boosting':'Context + forest type · Boosting'}
    fig,ax=plt.subplots(figsize=(10,4.8))
    bars=ax.barh(range(len(summary)),summary.mean_country_macro_rmse,color=['#087e8b','#298b94','#6ea1a5','#98a2ab'],height=.65)
    ax.set_yticks(range(len(summary)),[labels[n] for n in summary.model]);ax.invert_yaxis()
    ax.bar_label(bars,fmt='%.2f',padding=5)
    ax.set(xlim=(0,85),xlabel='Mean country-balanced RMSE across 4 spatial folds (Mg/ha)',title='Project 2 · richer image context helps in development validation')
    ax.spines[['top','right']].set_visible(False)
    fig.text(.01,-.01,'28,409 development observations; existing test/calibration excluded. These are not new independent-test scores.',fontsize=9)
    fig.tight_layout();fig.savefig(root/'comparison.png',dpi=180,bbox_inches='tight');fig.savefig(root/'comparison.pdf',bbox_inches='tight');plt.close(fig)
    baseline=summary.set_index('model').loc['centre_extra_trees','mean_country_macro_rmse']
    best=summary.iloc[0]
    rows='\n'.join(f"| {labels[r.model]} | {r.mean_country_macro_rmse:.2f} | {r.fold_sd:.2f} |" for r in summary.itertuples())
    text=f"""# Project 2: image-context development experiment

**Scope:** forest biomass and conditional carbon stock estimation. Project 1, Sentinel-2 super-resolution, was not modified.

This experiment tests the repository audit's hypothesis that our small centre window discards useful context. It uses **28,409 real development observations** from Austria and Greece. The existing 13,021 European test observations and 8,233 calibration observations are excluded.

![Development comparison](comparison.png)

## Results

| Inputs and model | Mean country-balanced RMSE (Mg/ha) | Fold standard deviation |
|---|---:|---:|
{rows}

The leading configuration reduces this development metric from {baseline:.2f} to {best.mean_country_macro_rmse:.2f} Mg/ha ({100*(baseline-best.mean_country_macro_rmse)/baseline:.1f}%). Among matched ExtraTrees models, wider context provides the main gain; forest type adds a small further reduction. This supports richer predictors as a development direction. It does not establish a new independent-test accuracy or improved carbon-credit suitability.

Fold standard deviation is variability across four spatial allocations, not a confidence interval for future accuracy. Do not compare these country-balanced cross-validation numbers directly with the earlier pooled test RMSE of 72.97.

## What changed

- Retained the original 35 centre-window features.
- Added 9×9 (90 m) and 25×25 (250 m) optical/radar/terrain context summaries, valid-value fractions and forest-cover fractions.
- Added one-hot centre forest classes from the independently mapped source land cover. No GEDI height, coordinates, country names or biomass-derived layer enters the regressors.
- Used four country-stratified, spatially grouped folds, seed 247. A complete grid cell remains in one validation fold; original 1 km cell-interior buffers remain. The measured minimum separation across fold train/validation pairs is {min(a['minimum_m'] for a in protocol['folds']):.0f} m.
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
"""
    (root/'README.md').write_text(text)

if __name__=='__main__':render()
