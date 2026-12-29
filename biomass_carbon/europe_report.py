"""Render the European follow-up using saved predictions only."""
import json,os,tempfile
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'biomass-carbon-mpl'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

def render(base='europe'):
    base=Path(base);root=base/'results';s=json.loads((root/'summary.json').read_text())
    scores=pd.read_csv(root/'scores.csv');pred=pd.read_csv(root/'predictions.csv.gz')
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.5))
    for name,color,label,offset in [('original_global','#8895a1','Original global model',-.19),('europe_model','#087e8b','Europe-focused model',.19)]:
        x=scores[scores.model==name].set_index('region').loc[['all','Austria','Greece']]
        bars=axes[0].bar(np.arange(3)+offset,x.rmse_mg_ha,width=.36,color=color,label=label)
        axes[0].bar_label(bars,fmt='%.1f',padding=3)
    axes[0].set_xticks(range(3),['Combined','Austria','Greece'])
    axes[0].set_ylabel('RMSE against GEDI estimate (Mg/ha)')
    axes[0].set_title('Same fresh test observations')
    axes[0].legend(frameon=False,fontsize=8)
    vals=[s['original_interval'],s['symmetric_interval'],s['regional_cqr_interval']]
    names=['Original\ninterval','Europe\nsymmetric','Europe\nregional CQR']
    b=axes[1].bar(range(3),[v['coverage']*100 for v in vals],color=['#8895a1','#4d9197','#087e8b'])
    axes[1].bar_label(b,fmt='%.1f%%',padding=3)
    axes[1].axhline(90,color='black',ls='--',lw=1)
    axes[1].set_xticks(range(3),names)
    axes[1].set(ylabel='Empirical coverage (%)',ylim=(0,106),title='Nominal 90% prediction intervals')
    for ax in axes:ax.spines[['top','right']].set_visible(False)
    fig.suptitle('European biomass follow-up · Austria and Greece',fontweight='bold')
    fig.tight_layout()
    fig.savefig(base/'comparison.png',dpi=180,bbox_inches='tight');fig.savefig(base/'comparison.pdf',bbox_inches='tight');plt.close(fig)
    table='| Study area | Original RMSE | Europe RMSE | Europe R² |\n|---|---:|---:|---:|\n'
    for r in ['all','Austria','Greece']:
        a=scores[(scores.region==r)&(scores.model=='original_global')].iloc[0];b=scores[(scores.region==r)&(scores.model=='europe_model')].iloc[0]
        table+=f'| {r} | {a.rmse_mg_ha:.2f} | {b.rmse_mg_ha:.2f} | {b.r2:.3f} |\n'
    interval_table='| Interval method | Empirical coverage | Mean width (Mg/ha) |\n|---|---:|---:|\n'
    for label,v in zip(['Original global','European symmetric','European regional CQR'],vals):
        interval_table+=f"| {label} | {v['coverage']*100:.1f}% | {v['mean_width_mg_ha']:.1f} |\n"
    ci=s['bootstrap']['baseline_minus_selected_rmse_95_interval_mg_ha']
    text=f"""# European biomass improvement experiment

The study covers **Austria and Greece study areas**, not all of Europe. All observations are real AGBD-Lite satellite/GEDI pairs. The reference is model-derived GEDI biomass, not direct field truth. Data and derivatives retain [CC BY-NC 4.0](../DATA_LICENSE.md).

![Comparison](comparison.png)

## What changed

We expanded development to the published source **training and validation files**, retaining only European forest samples. We compared eight fixed configurations: two Ridge penalties, three histogram-boosting complexities, two ExtraTrees leaf sizes and random forest. We selected **{s['selected_model']}** using the mean of the two country tuning RMSE values, before evaluating the fresh published source **test file**.

The original global boosting configuration was refitted using its original development table after removing test cells and observations within 2 km of test locations and evaluated on exactly the same fresh European test observations. Thus the primary comparison measures the combined effect of regional training, new training data and model choice; it does not isolate architecture alone.

No GEDI height, target-derived canopy height, coordinates or country names enter the regression features. The 35 optical/radar/terrain features are unchanged. A final audit found near-duplicate coordinates across published files. Both the European experiment and global comparator exclude test cells and nearby test observations; global calibration is filtered too. Source-file names alone do not guarantee geographic independence. Development cells overlapping test cells are removed, as are development observations within 2 km of any test observation. Remaining cells are assigned to training/tuning/calibration with seed 147, plus the existing 1 km grid-edge buffers. The measured minimum separation between any subsets is {min(a['minimum_m'] for a in s['separation']):.0f} m.

## Results

{table}
All RMSE values are Mg dry aboveground biomass/ha. The paired spatial-block bootstrap 95% interval for original-minus-European RMSE is **[{ci[0]:.2f}, {ci[1]:.2f}] Mg/ha**. It is conditional on the fitted models and available test blocks, not a Europe-wide guarantee.

## Uncertainty

{interval_table}
The symmetric method calibrates absolute residuals of the selected point model. The regional conformalized quantile regression (CQR) method fits separate 5th/95th percentile models on training observations, then calibrates their bounds separately using Austria/Greece calibration observations. Both methods target nominal 90% coverage. CQR is the prespecified adaptive interval, not selected after looking at test results. The point model and quantile models are distinct, so interval bounds need not be centred on the point prediction.

Regional CQR coverage: Austria {s['cqr_by_region']['Austria']['coverage']*100:.1f}%; Greece {s['cqr_by_region']['Greece']['coverage']*100:.1f}%. Spatial dependence and regional shifts mean nominal coverage is not guaranteed. Narrower intervals alone do not demonstrate improvement.

## Data and reproducibility

Counts by country and subset:

{pd.DataFrame(s['counts']).to_markdown() if False else pd.DataFrame(s['counts']).to_csv()}

The source revision is {__import__('biomass_carbon.protocol',fromlist=['REVISION']).REVISION}. All three raw HDF5 files were verified against publisher SHA-256 checksums. See [source manifest](data.csv.sources.json), [model selection scores](results/tuning.csv), [full results](results/summary.json), [predictions](results/predictions.csv.gz) and [calibration observations](results/calibration.csv.gz).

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
"""
    # Keep CSV-shaped count text readable in Markdown.
    counts=pd.DataFrame(s['counts']).to_csv()
    text=text.replace(counts,'```csv\n'+counts+'```')
    (base/'README.md').write_text(text)
if __name__=='__main__':render()
