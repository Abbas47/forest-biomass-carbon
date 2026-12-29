from pathlib import Path
import os
PROJECT=Path(__file__).resolve().parents[2]
AUDIT_WORK=Path(os.environ.get('BIOMASS_AUDIT_WORK','work/industry-audit'))
CACHE=Path(os.environ.get('BIOMASS_PATCH_CACHE','work/biomass-research-v3/cache'))
import pathlib,json,numpy as np,pandas as pd
out=pathlib.Path(PROJECT/'europe/industry')
rows=[];bins=[];rng=np.random.default_rng(347)
for phase in ['geometry','quality']:
 path=out/f'{phase}_oof.csv.gz'
 if not path.exists():continue
 f=pd.read_csv(path);base=.5*(f.catboost_geo_season+f.patch_cnn)
 candidates=[c for c in f if c not in ['source_id','region','block','agb_mg_ha','fold','patch_cnn','catboost_geo_season']]
 for c in candidates:
  if f[c].isna().any():continue
  estimate=.5*(f[c]+f.patch_cnn)
  table=f[['region','block','fold','agb_mg_ha']].copy();table['base_se']=(base-f.agb_mg_ha)**2;table['candidate_se']=(estimate-f.agb_mg_ha)**2
  delta=[];strata=[]
  for key,g in table.groupby(['fold','region']):
   a=g.groupby('block').agg(n=('agb_mg_ha','size'),base_se=('base_se','sum'),candidate_se=('candidate_se','sum')).to_numpy();strata.append(a)
  for rep in range(1000):
   d=[]
   for a in strata:
    sample=a[rng.integers(0,len(a),size=len(a))].sum(axis=0);d.append(np.sqrt(sample[1]/sample[0])-np.sqrt(sample[2]/sample[0]))
   delta.append(np.mean(d))
  # Mean of the same country/fold RMSE differences used for selection.
  point=np.mean([np.sqrt(g.base_se.mean())-np.sqrt(g.candidate_se.mean()) for _,g in table.groupby(['fold','region'])])
  lo,hi=np.quantile(delta,[.025,.975]);rows.append({'phase':phase,'candidate_blend':c,'baseline_minus_candidate_macro_rmse':point,'block_bootstrap_95_low':lo,'block_bootstrap_95_high':hi,'bootstrap_reps':1000})
  for region,g in table.groupby('region'):
   for low,high in [(0,100),(100,300),(300,10000)]:
    gg=g[(g.agb_mg_ha>=low)&(g.agb_mg_ha<high)]
    bins.append({'phase':phase,'candidate_blend':c,'region':region,'reference_bin':f'{low}–{high}','n':len(gg),'baseline_rmse':np.sqrt(gg.base_se.mean()),'candidate_rmse':np.sqrt(gg.candidate_se.mean())})
pd.DataFrame(rows).to_csv(out/'correction_comparison.csv',index=False);pd.DataFrame(bins).to_csv(out/'correction_biomass_bins.csv',index=False)
print(pd.DataFrame(rows).to_string(index=False))
