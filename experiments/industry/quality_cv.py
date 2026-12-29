from pathlib import Path
import os
PROJECT=Path(__file__).resolve().parents[2]
AUDIT_WORK=Path(os.environ.get('BIOMASS_AUDIT_WORK','work/industry-audit'))
CACHE=Path(os.environ.get('BIOMASS_PATCH_CACHE','work/biomass-research-v3/cache'))
import sys,pathlib,json,numpy as np,pandas as pd
sys.path.insert(0,str(PROJECT))
from biomass_carbon.research_run import assign_roles,feature_sets,country_score,SEED
from biomass_carbon.experiment import metrics
from biomass_carbon.quality import training_weights
from catboost import CatBoostRegressor
out=pathlib.Path(PROJECT/'europe/industry')
f=assign_roles(pd.read_csv(PROJECT/'europe/research/features.csv.gz'))
m=pd.read_csv(out/'recovered_metadata.csv.gz')
f=f.merge(m.drop(columns=['region','lat','lon','agb_mg_ha','s2_offset_days']),on='source_id',validate='one_to_one')
# Duplicate weighting is computed inside each training fold. Rounded coordinate
# plus unchanged target plus acquisition dates identifies likely repeated views.
# No target corrections or validation exclusions are made.
dev=f[f.role=='development'].copy().reset_index(drop=True)
old=pd.read_csv(PROJECT/'europe/research/results/development_oof.csv.gz')
pred=dev[['source_id','region','block','agb_mg_ha']].merge(old[['source_id','fold','patch_cnn','catboost_geo_season']],on='source_id',validate='one_to_one')
cols=feature_sets(f)['geo']
plan={'seed':SEED,'train_weight_candidates':{'reference_duplicate_weight':'Inverse multiplicity of coordinate rounded to 4 decimals + unchanged target rounded 0.001 Mg/ha + GEDI acquisition date, within training fold only. Missing dates keep distinct source IDs.','quality_weight':'clip(exp(-max(lag,0)/180)/(1+(agbd_se/30)^2),0.25,1); unmatched gets 1; normalise weights to mean 1 within each training country.'},'label_policy':'Preserve original AGB, including high values. No GEDI height, SE, dates or quality metadata in predictor features.','validation':'Same unchanged four spatial development folds. Assessment not used; any future assessment is retrospective.','metadata_status':pd.crosstab(f.region,f.metadata_status).to_dict()}
(out/'quality_plan.json').write_text(json.dumps(plan,indent=2));rows=[]
for fold in range(4):
 tr=np.flatnonzero(pred.fold!=fold);va=np.flatnonzero(pred.fold==fold);train=dev.iloc[tr].copy()
 for name in ['reference_duplicate_weight','quality_weight']:
  weights=training_weights(train,name)
  model=CatBoostRegressor(iterations=1200,depth=6,learning_rate=.04,l2_leaf_reg=10,loss_function='RMSE',thread_count=4,random_seed=SEED,verbose=False,allow_writing_files=False)
  model.fit(train[cols],train.agb_mg_ha,sample_weight=weights/weights.mean())
  pp=np.maximum(0,model.predict(dev.iloc[va][cols]));pred.loc[va,name]=pp
  for label,value in [(name,pp),(name+'_blend',.5*pp+.5*pred.iloc[va].patch_cnn.to_numpy())]:rows.append({'fold':fold,'model':label,'macro_rmse':country_score(dev.iloc[va],value),**metrics(dev.iloc[va].agb_mg_ha,value)})
  print(fold,name,rows[-2]['macro_rmse'],rows[-1]['macro_rmse'],'weight_min',weights.min(),'downweighted',int((weights<.999).sum()),flush=True)
 pred.to_csv(out/'quality_oof.csv.gz',index=False);pd.DataFrame(rows).to_csv(out/'quality_scores.csv',index=False)
for fold,g in pred.groupby('fold'):
 for name,pp in [('baseline_tree',g.catboost_geo_season),('baseline_blend',.5*g.catboost_geo_season+.5*g.patch_cnn)]:rows.append({'fold':int(fold),'model':name,'macro_rmse':country_score(g,pp),**metrics(g.agb_mg_ha,pp)})
scores=pd.DataFrame(rows);scores.to_csv(out/'quality_scores.csv',index=False)
summary=scores.groupby('model').agg(mean_macro_rmse=('macro_rmse','mean'),fold_sd=('macro_rmse','std')).sort_values('mean_macro_rmse');summary.to_csv(out/'quality_summary.csv');print(summary.to_string(),flush=True)
