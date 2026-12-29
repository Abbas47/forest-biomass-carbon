from pathlib import Path
import os
PROJECT=Path(__file__).resolve().parents[2]
AUDIT_WORK=Path(os.environ.get('BIOMASS_AUDIT_WORK','work/industry-audit'))
CACHE=Path(os.environ.get('BIOMASS_PATCH_CACHE','work/biomass-research-v3/cache'))
import sys,pathlib,json,time,numpy as np,pandas as pd
sys.path.insert(0,str(PROJECT))
from biomass_carbon.footprint import circle_weights,footprint_features
from biomass_carbon.research_run import assign_roles,feature_sets,country_score,SEED
from biomass_carbon.experiment import metrics
from catboost import CatBoostRegressor
from sklearn.model_selection import StratifiedGroupKFold
out=pathlib.Path(PROJECT/'europe/industry');out.mkdir(exist_ok=True)
f=assign_roles(pd.read_csv(PROJECT/'europe/research/features.csv.gz'));images=np.load(CACHE/'patches.npy',mmap_mode='r')
extra=out/'geometry_features.csv.gz'
if not extra.exists():
    a=footprint_features(images,circle_weights(),prefix='circle25')
    b=footprint_features(images,circle_weights(offsets=((-5.,0.),(5.,0.),(0.,-5.),(0.,5.),(0.,0.))),prefix='jitter5')
    a=pd.concat([f[['source_id']].reset_index(drop=True),a,b],axis=1);a.to_csv(extra,index=False)
f=f.merge(pd.read_csv(extra),on='source_id',validate='one_to_one')
dev=f[f.role=='development'].copy().reset_index(drop=True)
old=pd.read_csv(PROJECT/'europe/research/results/development_oof.csv.gz')
pred=dev[['source_id','region','block','agb_mg_ha']].merge(old[['source_id','fold','patch_cnn','catboost_geo_season']],on='source_id',validate='one_to_one')
cols=feature_sets(f)['geo'];specs={name:cols+[c for c in f if c.startswith(prefix)] for name,prefix in [('circle25','circle25'),('jitter5','jitter5')]}
plan={'seed':SEED,'base_parameters':{'iterations':1200,'depth':6,'learning_rate':.04,'l2_leaf_reg':10},'candidates':specs,'support_assumption':'Centred 25m disk; 5m offset mixture is sensitivity test, not recovered registration. No target-dependent shifts.','selection':'Same four development spatial folds; do not use assessment to select. Keep original labels and full validation support.','metadata':'No GEDI quality or height values used as predictors.'}
(out/'geometry_plan.json').write_text(json.dumps(plan,indent=2))
rows=[]
for fold in range(4):
    tr=np.flatnonzero(pred.fold!=fold);va=np.flatnonzero(pred.fold==fold)
    for name,features in specs.items():
        model=CatBoostRegressor(iterations=1200,depth=6,learning_rate=.04,l2_leaf_reg=10,loss_function='RMSE',thread_count=4,random_seed=SEED,verbose=False,allow_writing_files=False)
        model.fit(dev.iloc[tr][features],dev.iloc[tr].agb_mg_ha)
        pp=np.maximum(0,model.predict(dev.iloc[va][features]));pred.loc[va,name]=pp
        for label,value in [(name,pp),(name+'_blend',.5*pp+.5*pred.iloc[va].patch_cnn.to_numpy())]:
            rows.append({'fold':fold,'model':label,'macro_rmse':country_score(dev.iloc[va],value),**metrics(dev.iloc[va].agb_mg_ha,value)})
        print(fold,name,rows[-2]['macro_rmse'],rows[-1]['macro_rmse'],flush=True)
    pred.to_csv(out/'geometry_oof.csv.gz',index=False);pd.DataFrame(rows).to_csv(out/'geometry_scores.csv',index=False)
for fold,g in pred.groupby('fold'):
    for name,pp in [('baseline_tree',g.catboost_geo_season),('baseline_blend',.5*g.catboost_geo_season+.5*g.patch_cnn)]:rows.append({'fold':int(fold),'model':name,'macro_rmse':country_score(g,pp),**metrics(g.agb_mg_ha,pp)})
scores=pd.DataFrame(rows);scores.to_csv(out/'geometry_scores.csv',index=False)
summary=scores.groupby('model').agg(mean_macro_rmse=('macro_rmse','mean'),fold_sd=('macro_rmse','std')).sort_values('mean_macro_rmse')
summary.to_csv(out/'geometry_summary.csv');print(summary.to_string(),flush=True)
