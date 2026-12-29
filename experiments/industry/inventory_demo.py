from pathlib import Path
import os
PROJECT=Path(__file__).resolve().parents[2]
AUDIT_WORK=Path(os.environ.get('BIOMASS_AUDIT_WORK','work/industry-audit'))
CACHE=Path(os.environ.get('BIOMASS_PATCH_CACHE','work/biomass-research-v3/cache'))
import sys,pathlib,json,numpy as np,pandas as pd
sys.path.insert(0,str(PROJECT))
from biomass_carbon.inventory import difference_estimate
from scipy.stats import t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
out=pathlib.Path(PROJECT/'europe/industry')
f=pd.read_csv(PROJECT/'europe/research/results/reserved_predictions.csv.gz')
y=f.agb_mg_ha.to_numpy();p=f.prediction.to_numpy();strata=f.region.to_numpy();truth=y.mean();rng=np.random.default_rng(347)
rows=[]
for budget in [30,60,120]:
 for rep in range(1000):
    idx=np.concatenate([rng.choice(np.flatnonzero(strata==h),budget,replace=False) for h in np.unique(strata)])
    adjusted=difference_estimate(p,idx,y[idx],strata=strata)
    direct=difference_estimate(np.zeros(len(p)),idx,y[idx],strata=strata)
    for name,r in [('Difference estimator',adjusted),('Sample mean',direct)]:
        rows.append({'sample_per_stratum':budget,'replicate':rep,'method':name,'mean':r['mean'],'sampling_se':r['sampling_se'],'lower':r['lower'],'upper':r['upper'],'covered':r['lower']<=truth<=r['upper']})
res=pd.DataFrame(rows);res['error']=res['mean']-truth;res['squared_error']=res.error**2;res['width']=res.upper-res.lower
summary=res.groupby(['sample_per_stratum','method']).agg(empirical_bias=('error','mean'),rmse_squared=('squared_error','mean'),coverage95=('covered','mean'),mean_interval_width=('width','mean'),mean_sampling_se=('sampling_se','mean')).reset_index();summary['rmse_mean_mg_ha']=np.sqrt(summary.pop('rmse_squared'))
summary.to_csv(out/'inventory_simulation_summary.csv',index=False)
res.to_csv(out/'inventory_simulation.csv.gz',index=False)
report={'scope':'Design-based demonstration over the finite collection of 8,233 existing GEDI-reference records, not a probability sample of European forest area. Equal-weight record mean, not an area total. No new field measurements.','replicates':1000,'sampling':'SRS without replacement separately in each region; fixed predictions, equal record weights; finite-population correction and Welch t intervals.','population_n':len(f),'reference_mean':truth,'uncorrected_prediction_mean':float(p.mean()),'uncorrected_map_bias':float(p.mean()-truth),'reference_uncertainty':'GEDI label uncertainty is not included in these sampling intervals; cannot be used as stock-certification intervals.'}
(out/'inventory_scope.json').write_text(json.dumps(report,indent=2))
fig,axs=plt.subplots(1,2,figsize=(11,4.2))
for name,color in [('Sample mean','#667085'),('Difference estimator','#077f85')]:
 s=summary[summary.method==name];axs[0].plot(s.sample_per_stratum*2,s.rmse_mean_mg_ha,'o-',label=name,color=color);axs[1].plot(s.sample_per_stratum*2,s.coverage95*100,'o-',label=name,color=color)
axs[0].set_ylabel('RMSE of estimated record mean (Mg/ha)');axs[1].set_ylabel('Empirical 95% sampling interval coverage (%)');axs[1].axhline(95,ls='--',color='black',lw=1);axs[1].set_ylim(90,100)
for ax in axs:ax.set_xlabel('Total sampled records');ax.set_xticks([60,120,240]);ax.grid(alpha=.2)
axs[0].legend();fig.suptitle('Industry-style estimation demonstration on existing GEDI records\nSampling precision only; this is not independent forest-inventory validation',fontsize=11)
fig.tight_layout();fig.savefig(out/'inventory_demo.png',dpi=170);fig.savefig(out/'inventory_demo.pdf');plt.close(fig)
print(json.dumps(report,indent=2));print(summary.to_string(index=False))
