"""Scientific report for the frozen-selection reserved spatial assessment."""
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.neighbors import BallTree
from .report import plt
from .research_run import assign_roles
from .experiment import metrics

def render(root='europe/research',features=None):
    root=Path(root);out=root/'results'
    summary=json.loads((out/'assessment.json').read_text());plan=json.loads((out/'plan.json').read_text());selection=json.loads((out/'frozen_selection.json').read_text())
    cv=pd.read_csv(out/'development_summary.csv');scores=pd.read_csv(out/'reserved_scores.csv');bins=pd.read_csv(out/'biomass_bin_scores.csv');pred=pd.read_csv(out/'reserved_predictions.csv.gz')
    pred['biomass_bin']=pd.cut(pred.agb_mg_ha,[0,50,100,200,300,400,501],right=False)
    pred['covered']=(pred.agb_mg_ha>=pred.lower90)&(pred.agb_mg_ha<=pred.upper90)
    pred['interval_width']=pred.upper90-pred.lower90
    coverage_bins=pred.groupby(['region','biomass_bin'],observed=True).agg(n=('covered','size'),coverage=('covered','mean'),mean_width_mg_ha=('interval_width','mean')).reset_index()
    coverage_bins.to_csv(out/'interval_bin_scores.csv',index=False)
    cnnfit=summary.get('assessment_extra',{}).get('cnn')
    training_note=(f"The final CNN uses {cnnfit['inner_training_rows']:,} gradient-training rows and {cnnfit['inner_stopping_rows']:,} inner stopping rows; tree components use the full development pool." if cnnfit else '')
    greek_pred=bins[(bins.region=='Greece')&(bins['bin']=='400-501')&(bins.model=='prediction')].iloc[0]
    greek_prior=bins[(bins.region=='Greece')&(bins['bin']=='400-501')&(bins.model=='prior_extra_trees400')].iloc[0]
    high_greek=pred[(pred.region=='Greece')&(pred.agb_mg_ha>=400)]
    high_austrian=pred[(pred.region=='Austria')&(pred.agb_mg_ha>=400)]
    selected=summary['selected_model'];label='CNN + CatBoost blend' if selected.startswith('blend:') else selected
    def save(fig,name):
        fig.savefig(root/f'{name}.png',dpi=180,bbox_inches='tight');fig.savefig(root/f'{name}.pdf',bbox_inches='tight');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12.5,5))
    for name,color,title,offset in [('prior_extra_trees400','#9da7af','Prior 400-tree configuration',-.27),('context_boosting','#b67a52','Context boosting',0), (selected,'#087e8b',label,.27)]:
        ss=scores[scores.model==name].set_index('region').loc[['all','Austria','Greece']]
        bars=axes[0].bar(np.arange(3)+offset,ss.rmse_mg_ha,width=.25,color=color,label=title)
        axes[0].bar_label(bars,fmt='%.1f',padding=3,fontsize=8)
    axes[0].set_xticks(range(3),['Combined','Austria','Greece']);axes[0].set_ylabel('RMSE against GEDI reference (Mg/ha)');axes[0].set_title('Same reserved spatial observations');axes[0].legend(frameon=False,fontsize=8)
    variants=[summary['baseline_prior_symmetric_interval'],summary['symmetric_interval'],summary['adaptive_interval']]
    bars=axes[1].bar(range(3),[100*v['coverage'] for v in variants],color=['#9da7af','#6fa2a4','#087e8b'])
    axes[1].bar_label(bars,fmt='%.1f%%',padding=3)
    axes[1].axhline(90,color='#34434a',ls='--',lw=1);axes[1].set_xticks(range(3),['Prior\nsymmetric','Selected\nsymmetric','Adaptive\nregional CQR']);axes[1].set(ylim=(0,106),ylabel='Empirical coverage (%)',title='Nominal 90% intervals')
    fig.suptitle('Research-backed biomass model · Austria and Greece',fontsize=16,fontweight='bold')
    fig.text(.01,-.025,'Reserved assessment n=8,233; these rows were used for uncertainty calibration in an earlier experiment. Not pristine external validation.',fontsize=8)
    fig.tight_layout();save(fig,'comparison')

    fig,axes=plt.subplots(1,2,figsize=(11.5,4.5),sharey=True)
    for ax,country in zip(axes,['Austria','Greece']):
        for name,color,title in [('prior_extra_trees400','#9da7af','Prior 400-tree'),('prediction','#087e8b',label)]:
            g=bins[(bins.region==country)&(bins.model==name)]
            ax.plot(range(len(g)),g.bias_mg_ha,marker='o',color=color,label=title)
        ax.axhline(0,color='#34434a',ls='--',lw=1);ax.set_xticks(range(6),['0–50','50–100','100–200','200–300','300–400','400+'],rotation=20)
        ax.set(xlabel='Reference biomass bin (Mg/ha)',title=country)
    axes[0].set_ylabel('Mean prediction − reference (Mg/ha)');axes[1].legend(frameon=False)
    fig.suptitle('Check both low-biomass overprediction and high-biomass underprediction',fontweight='bold')
    fig.tight_layout();save(fig,'biomass_bias')

    fig,axes=plt.subplots(1,2,figsize=(10.5,4.5))
    for ax,country in zip(axes,['Austria','Greece']):
        g=pred[pred.region==country]
        h=ax.hexbin(g.agb_mg_ha,g.prediction,gridsize=35,mincnt=1,cmap='viridis',bins='log',extent=(0,500,0,500))
        ax.plot([0,500],[0,500],'--',color='#b67a52');ax.set(xlim=(0,500),ylim=(0,500),xlabel='GEDI reference estimate (Mg/ha)',ylabel='Selected prediction (Mg/ha)',title=country);ax.set_aspect('equal')
        fig.colorbar(h,ax=ax,label='Footprint count (log colour)',shrink=.8)
    fig.tight_layout();save(fig,'prediction_agreement')
    distances=[]
    if features:
        data=assign_roles(pd.read_csv(features));train=data[data.role=='development']
        d,_=BallTree(np.radians(train[['lat','lon']]),metric='haversine').query(np.radians(pred[['lat','lon']]))
        pred['nearest_development_km']=d[:,0]*6371
        for low,high in [(0,5),(5,10),(10,25),(25,float('inf'))]:
            g=pred[(pred.nearest_development_km>=low)&(pred.nearest_development_km<high)]
            if len(g)>1:
                distances.append({'nearest_km_bin':f'{low}-{high}','n':len(g),**metrics(g.agb_mg_ha,g.prediction)})
        pd.DataFrame(distances).to_csv(out/'distance_scores.csv',index=False)
    r=scores.set_index(['region','model'])
    before=r.loc[('all','prior_extra_trees400'),'rmse_mg_ha'];after=r.loc[('all',selected),'rmse_mg_ha'];context=r.loc[('all','context_boosting'),'rmse_mg_ha']
    table='| Study area | Prior 400-tree RMSE | Context boosting RMSE | Selected RMSE | Selected MAE | Selected R² |\n|---|---:|---:|---:|---:|---:|\n'
    for region in ['all','Austria','Greece']:
        a,b,c=[r.loc[(region,m)] for m in ['prior_extra_trees400','context_boosting',selected]]
        table+=f'| {region} | {a.rmse_mg_ha:.2f} | {b.rmse_mg_ha:.2f} | {c.rmse_mg_ha:.2f} | {c.mae_mg_ha:.2f} | {c.r2:.3f} |\n'
    interval_table='| Method | Coverage | Mean width (Mg/ha) |\n|---|---:|---:|\n'
    for name,v in zip(['Prior configuration, symmetric','Selected model, symmetric','Regional adaptive CQR'],variants):
        interval_table+=f"| {name} | {100*v['coverage']:.1f}% | {v['mean_width_mg_ha']:.1f} |\n"
    base=cv.set_index('model').loc['centre_extra_trees','mean_macro_rmse']
    selected_cv=cv.set_index('model').loc[selected,'mean_macro_rmse']
    ctable='| Development candidate | Four-fold country-balanced RMSE |\n|---|---:|\n'
    for name in ['geography_only','centre_extra_trees','context_boosting','catboost_context','catboost_geo_season','catboost_geo_balanced','patch_cnn','patch_cnn_balanced',selected]:
        ctable+=f"| {name} | {cv.set_index('model').loc[name,'mean_macro_rmse']:.2f} |\n"
    ci=summary['bootstrap_vs_prior']['baseline_minus_selected_rmse_95_interval_mg_ha'];ci_context=summary['bootstrap_vs_context']['baseline_minus_selected_rmse_95_interval_mg_ha']
    text=f"""# Research-backed improvement: patch CNN and geographic/seasonal fusion

**Outcome:** the frozen development selection is **{selected}**. On the same 8,233 reserved spatial observations, RMSE changes from **{before:.2f} to {after:.2f} Mg/ha** relative to the prior 400-tree configuration, a **{100*(before-after)/before:.1f}%** reduction. Relative to the context-aware boosting baseline ({context:.2f}), the change is **{100*(context-after)/context:.1f}%**.

**Assessment disclosure:** these rows were used for uncertainty calibration in the earlier European experiment. They were excluded from this experiment's model selection, training and interval calibration. This is a new matched reserved point assessment, **not pristine external validation**. It does not replace independent field validation.

![Reserved results](comparison.png)

## What was implemented

An original, compact residual CNN learns local multispectral/radar/land-cover structure, combining a footprint-centre readout with wider context and tabular summaries. It is trained from scratch on CPU. CatBoost learns nonlinear relationships in contextual features plus location and annual acquisition-phase covariates. A fixed blend grid tests whether their errors complement one another.

The selected blend, where applicable, uses its development-selected coefficient without adjustment after assessment. {training_note} Geographic covariates are available priors, not biomass labels; they support regional interpolation and do not establish geographic extrapolation. Independent canopy height, GEDI height, new field plots, seasonal image stacks and super-resolution outputs are not introduced.

See [research notes and primary sources](RESEARCH_NOTES.md), [frozen protocol](results/plan.json) and [selection record](results/frozen_selection.json). Architectural ideas are credited; the CNN code and weights are original to this experiment, not copied from the reference repository.

## Development evidence

{ctable}
The selected configuration improves this development metric from {base:.2f} to {selected_cv:.2f} Mg/ha. CNN stopping epochs are chosen on inner geographic cells; outer labels score the candidate. Four-fold results are model-selection evidence, not a separate external test.

The location-only control checks whether gains merely reflect geographic interpolation. Balancing experiments are retained even when they worsen overall error. We did not replace the selected model after looking at assessment results.

## Reserved assessment

{table}
All error units are Mg dry aboveground biomass/ha. Baselines are refitted on the same development observations, so this comparison does not attribute gains solely to architecture or compare unmatched countries. The prior configuration uses 400 ExtraTrees with its previous settings; the centre development ablation uses 150 trees and is reported separately.

Paired spatial-block bootstrap 95% interval for prior-minus-selected RMSE: **[{ci[0]:.2f}, {ci[1]:.2f}] Mg/ha**. For context-minus-selected: **[{ci_context[0]:.2f}, {ci_context[1]:.2f}]**. These intervals are conditional on the sampled test blocks and fitted models, not guarantees across Europe.

![Biomass-bin errors](biomass_bias.png)

**Remaining failure:** the selected model worsens RMSE in the Greek 300–400 and 400+ bins, despite its lower overall error. In the 400+ bin, RMSE changes from {greek_prior.rmse_mg_ha:.2f} to {greek_pred.rmse_mg_ha:.2f} Mg/ha ({int(greek_pred.n)} observations). Austrian high-biomass error improves but remains large. Lower overall RMSE does not establish precise local carbon accounting. See [all biomass-bin errors](results/biomass_bin_scores.csv), [prediction agreement](prediction_agreement.png) and [assessment scores](results/reserved_scores.csv).

## Uncertainty

{interval_table}
All three methods target 90% nominal coverage against GEDI estimates. Adaptive intervals use two quantile CatBoost models and separate country calibration. Their point predictor differs from the selected point-estimate blend, so the intervals need not be centred on that blend. Spatial dependence weakens exchangeability; the observed coverage is an empirical audit.

Country-specific adaptive coverage: Austria **{summary['adaptive_by_country']['Austria']['coverage']*100:.1f}%**, Greece **{summary['adaptive_by_country']['Greece']['coverage']*100:.1f}%**. Width must be considered together with coverage; narrow intervals that miss references are not a success. **Marginal coverage is not high-biomass coverage:** among the {len(high_greek)} Greek assessment observations above 400 Mg/ha, {int(high_greek.covered.sum())} fall inside the adaptive interval. Coverage in the Austrian 400+ bin is {100*high_austrian.covered.mean():.1f}% (n={len(high_austrian)}). These small reference-defined strata are diagnostic, not new calibration groups available at prediction time. See [conditional coverage](results/interval_bin_scores.csv). Missing per-shot reference uncertainty and field-validation error remain outside these claims.

## Separation and provenance

Counts by country/role:

```csv
{pd.DataFrame(plan['roles']).to_csv()}```

Complete geographic cells stay in one role. The minimum measured separation between roles is **{min(a['minimum_m'] for a in plan['geographic_audits']):.0f} m**. Raster normalization, tabular preprocessing and frequency weights fit training observations only. The source-test HDF5 used in earlier assessments is not opened.

The parent dataset's upstream quality screening is acknowledged. Absence of flags in Lite does not demonstrate absent screening. The source has 10 m grids but native resolutions differ; the supplied elevation layer has a parent-source provenance discrepancy described in the research notes. This is not independently measured 10 m biomass truth.

[Role assignments](results/roles.csv.gz), [development fold predictions](results/development_oof.csv.gz), [interval calibration](results/interval_calibration.csv.gz), [reserved predictions](results/reserved_predictions.csv.gz), and [distance-stratified diagnostics](results/distance_scores.csv) make the evaluation auditable.

## Reproduce

Install the project and research dependencies in a suitable Python environment:

```bash
python -m pip install '.[dev,research]'
```

Rebuild the memory-mapped imagery cache from the pinned, checksum-verified AGBD-Lite training/validation HDF5 files and bundled European table:

```bash
python -m biomass_carbon.research_data --train cache/AGBD-Lite-train.h5 --val cache/AGBD-Lite-val.h5 --output cache/research
python -m biomass_carbon.research_run develop --cache cache/research --output run-output/research
python -m biomass_carbon.research_run assess --cache cache/research --output run-output/research
python -m pytest -q
```

The train file is approximately 5.4 GB and validation approximately 1.5 GB; use the revision in [the cache manifest](cache_manifest.json) when downloading from the source dataset. The generated image cache is approximately 1.5 GB and is excluded from the project archive. CPU execution was tested; this is a compact-model experiment, not a replication of a large GPU model's training budget.

The delivered [model bundle](results/model_bundle.json) includes the trained point components and quantile models. The small example is provided for inference replay:

```bash
python -m biomass_carbon.research_predict --features europe/research/example_features.csv --patches europe/research/example_patches.npy --output run-output/example_predictions.csv
```

Use correctly prepared inputs with the documented channel order and units. The bundle covers Austria/Greece study areas; it is not an operational wall-to-wall inventory service.

## Carbon interpretation

Predicted AGB × 0.47 yields conditional aboveground C density in Mg C/ha. Multiplication by 44/12 yields stored CO₂ mass equivalent. These are stock-density conversions, not annual removals, avoided emissions or verified credits. Field data, independent new landscapes and temporal validation are still needed.

Original software is MIT. Source data, derived features/results and this research release's data-derived trained artifacts retain the attribution/noncommercial terms stated in [DATA_LICENSE.md](../../DATA_LICENSE.md).
"""
    (root/'README.md').write_text(text)
    print(f'Rendered report: {before:.2f} -> {after:.2f} Mg/ha',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--root',default='europe/research');ap.add_argument('--features');a=ap.parse_args();render(a.root,a.features)
