"""Research experiment: fixed candidates, spatial CV selection, then reserved assessment."""
import argparse,json,importlib.metadata,time
from pathlib import Path
import numpy as np,pandas as pd
from catboost import CatBoostRegressor
from sklearn.ensemble import HistGradientBoostingRegressor,ExtraTreesRegressor
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import BallTree
from threadpoolctl import threadpool_limits
from . import protocol as p
from .research_model import cell_holdout,soft_frequency_weights,fit_cnn
from .experiment import metrics,block_bootstrap
from .data import sha256
from .uncertainty import conformal_radius,intervals,interval_metrics
from .europe import cqr_radius
SEED=347

def assign_roles(df):
    out=df.copy()
    previous=out.research_role=='reserved_assessment'
    calibration=cell_holdout(out.block,.12,SEED)&~previous
    out['role']=np.where(previous,'assessment',np.where(calibration,'interval_calibration','development'))
    if out.source_id.duplicated().any() or out.groupby('block').role.nunique().max()>1:raise ValueError('Cross-role leakage')
    return out

def feature_sets(df):
    context=p.FEATURES+[c for c in df if c.startswith('context') or c.startswith('forest_fraction') or c.startswith('forest_class_')]+['source_lc_confidence']
    geo=[c for c in df if c.startswith('geo_') or c.startswith('s2_annual_')]
    return {'context':context,'geo':context+geo}

def tabular_candidates(df):
    sets=feature_sets(df)
    def cb():return CatBoostRegressor(iterations=1200,depth=6,learning_rate=.04,l2_leaf_reg=10,loss_function='RMSE',thread_count=4,random_seed=SEED,verbose=False,allow_writing_files=False)
    def hgb():return make_pipeline(SimpleImputer(add_indicator=True),HistGradientBoostingRegressor(max_iter=300,max_leaf_nodes=15,min_samples_leaf=30,l2_regularization=30,learning_rate=.04,early_stopping=False,random_state=247))
    return {'geography_only':([c for c in sets['geo'] if c.startswith('geo_') or c.startswith('s2_annual_')],cb(),False),'centre_extra_trees':(p.FEATURES,make_pipeline(SimpleImputer(add_indicator=True),ExtraTreesRegressor(n_estimators=150,min_samples_leaf=5,max_features=.8,n_jobs=4,random_state=247)),False),'context_boosting':([c for c in sets['context'] if c!='source_lc_confidence'],hgb(),False),'catboost_context':(sets['context'],cb(),False),'catboost_geo_season':(sets['geo'],cb(),False),'catboost_geo_balanced':(sets['geo'],cb(),True)}

def fit_tabular(model,cols,balanced,df,train):
    kwargs={'sample_weight':soft_frequency_weights(df.iloc[train].agb_mg_ha)} if balanced else {}
    model.fit(df.iloc[train][cols],df.iloc[train].agb_mg_ha,**kwargs)
    return model

def country_score(df,pred):
    return float(np.mean([metrics(df.loc[df.region==r,'agb_mg_ha'],np.asarray(pred)[df.region.to_numpy()==r])['rmse_mg_ha'] for r in ['Austria','Greece']]))

def audit_roles(df):
    rows=[]
    import itertools
    for a,b in itertools.combinations(sorted(df.role.unique()),2):
        x=df[df.role==a];y=df[df.role==b]
        d,_=BallTree(np.radians(x[['lat','lon']]),metric='haversine').query(np.radians(y[['lat','lon']]))
        rows.append({'a':a,'b':b,'minimum_m':float(d.min()*6371000)})
    if min(x['minimum_m'] for x in rows)<1800:raise ValueError('Insufficient geographic separation')
    return rows

def develop(cache,output):
    cache,output=Path(cache),Path(output);output.mkdir(parents=True,exist_ok=True)
    df=assign_roles(pd.read_csv(cache/'features.csv.gz'));images=np.load(cache/'patches.npy',mmap_mode='r')
    audits=audit_roles(df)
    dev=df[df.role=='development'].copy().reset_index(drop=True)
    if len(df[df.role=='interval_calibration'])<500:raise ValueError('Insufficient interval calibration')
    roles=df[['source_id','block','region','role']];roles.to_csv(output/'roles.csv.gz',index=False)
    # All choices are recorded before assessment target values are used.
    plan={'seed':SEED,'candidate_specs':{name:{'features':cols,'balanced':balanced,'parameters':model.steps[-1][1].get_params() if hasattr(model,'steps') else model.get_params()} for name,(cols,model,balanced) in tabular_candidates(df).items()},'cnn':{'epochs_max':24,'patience':7,'inner_stopping_cells':.15,'seed':SEED,'fine_tune_head_epochs':4,'crop':15,'channels':16,'width':16,'residual_dilations':[1,2,3]},'blends':[0,.25,.5,.75,1],'selection':'Mean Austria/Greece RMSE averaged over 4 spatial development folds. No assessment selection.','assessment_disclosure':'Old conformal-calibration rows; not a pristine external test. Old European source-test file unused.','geographic_audits':audits,'roles':pd.crosstab(df.region,df.role).to_dict(),'input_sha256':sha256(cache/'features.csv.gz')}
    (output/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    folds=StratifiedGroupKFold(n_splits=4,shuffle=True,random_state=SEED)
    pred=dev[['source_id','cache_index','region','block','agb_mg_ha']].copy();pred['fold']=-1
    fit_info=[]
    with threadpool_limits(limits=4):
        for fold,(tr,va) in enumerate(folds.split(dev,dev.region,dev.block)):
            pred.loc[va,'fold']=fold
            # CV grouping enforces the original cell-interior buffers.
            for name,(cols,model,balanced) in tabular_candidates(df).items():
                start=time.monotonic();fit_tabular(model,cols,balanced,dev,tr)
                pp=np.maximum(0,model.predict(dev.iloc[va][cols]));pred.loc[va,name]=pp
                print(f'fold {fold} {name}: macro RMSE {country_score(dev.iloc[va],pp):.2f}, {time.monotonic()-start:.1f}s',flush=True)
            pp,pb,info=fit_cnn(dev,tr,va,images,feature_sets(df)['geo'],log=lambda msg:print(f'fold {fold} {msg}',flush=True))
            pred.loc[va,'patch_cnn']=pp;pred.loc[va,'patch_cnn_balanced']=pb
            info['fold']=fold;fit_info.append(info)
            print(f'fold {fold} CNN ordinary={country_score(dev.iloc[va],pp):.2f}, balanced={country_score(dev.iloc[va],pb):.2f}',flush=True)
            pred.to_csv(output/'oof_partial.csv.gz',index=False)
    names=list(tabular_candidates(df))+['patch_cnn','patch_cnn_balanced']
    rows=[]
    for name in names:
        for fold,g in pred.groupby('fold'):
            rows.append({'model':name,'fold':int(fold),'macro_rmse':country_score(g,g[name]),**metrics(g.agb_mg_ha,g[name])})
    # Convex blends selected only from development OOF predictions.
    for tree in ['context_boosting','catboost_geo_season','catboost_geo_balanced']:
        for cnn in ['patch_cnn','patch_cnn_balanced']:
            for alpha in [.25,.5,.75]:
                name=f'blend:{tree}:{cnn}:{alpha}'
                pred[name]=(1-alpha)*pred[tree]+alpha*pred[cnn]
                for fold,g in pred.groupby('fold'):rows.append({'model':name,'fold':int(fold),'macro_rmse':country_score(g,g[name]),**metrics(g.agb_mg_ha,g[name])})
    scores=pd.DataFrame(rows);summary=scores.groupby('model').agg(mean_macro_rmse=('macro_rmse','mean'),fold_sd=('macro_rmse','std'),mean_pooled_rmse=('rmse_mg_ha','mean')).sort_values('mean_macro_rmse').reset_index()
    selected=str(summary.iloc[0].model)
    pred.to_csv(output/'development_oof.csv.gz',index=False);scores.to_csv(output/'development_fold_scores.csv',index=False);summary.to_csv(output/'development_summary.csv',index=False)
    selection={'selected':selected,'selection_metric':float(summary.iloc[0].mean_macro_rmse),'input_sha256':plan['input_sha256'],'plan_sha256':sha256(output/'plan.json'),'cnn_fits':fit_info,'versions':{k:importlib.metadata.version(k) for k in ['numpy','pandas','scikit-learn','torch','catboost']},'assessment_opened_for_metrics':False}
    (output/'frozen_selection.json').write_text(json.dumps(selection,indent=2)+'\n')
    print('FROZEN SELECTION',selected,flush=True);print(summary.head(12).to_string(index=False),flush=True)

def assess(cache,output):
    cache,output=Path(cache),Path(output)
    selection=json.loads((output/'frozen_selection.json').read_text())
    if selection['input_sha256']!=sha256(cache/'features.csv.gz') or selection['plan_sha256']!=sha256(output/'plan.json'):raise ValueError('Frozen selection input mismatch')
    df=assign_roles(pd.read_csv(cache/'features.csv.gz'));images=np.load(cache/'patches.npy',mmap_mode='r')
    tr=np.flatnonzero(df.role=='development');ca=np.flatnonzero(df.role=='interval_calibration');te=np.flatnonzero(df.role=='assessment')
    predict_ids=np.concatenate([ca,te]);selected=selection['selected']
    wanted={'centre_extra_trees','context_boosting','prior_extra_trees400','geography_only'}
    if selected.startswith('blend:'):
        _,tree,cnn,alpha=selected.split(':');wanted.add(tree);needs_cnn=True
    else:
        wanted.add(selected);needs_cnn=selected.startswith('patch_cnn')
    preds={};artifacts={}
    with threadpool_limits(limits=4):
        candidates=tabular_candidates(df)
        candidates['prior_extra_trees400']=(p.FEATURES,make_pipeline(SimpleImputer(add_indicator=True),ExtraTreesRegressor(n_estimators=400,min_samples_leaf=5,max_features=.8,n_jobs=4,random_state=147)),False)
        for name,(cols,model,balanced) in candidates.items():
            if name not in wanted:continue
            fit_tabular(model,cols,balanced,df,tr);preds[name]=np.maximum(0,model.predict(df.iloc[predict_ids][cols]))
            if name==selected or (selected.startswith('blend:') and name==tree):
                if hasattr(model,'save_model'):model.save_model(str(output/'selected_model.cbm'))
                else:
                    import joblib
                    joblib.dump(model,output/'selected_model.joblib')
        if needs_cnn:
            a,b,info=fit_cnn(df,tr,predict_ids,images,feature_sets(df)['geo'],log=lambda m:print('final '+m,flush=True),checkpoint_dir=output/'models')
            preds['patch_cnn']=a;preds['patch_cnn_balanced']=b;artifacts['cnn']=info
        if selected.startswith('blend:'):
            preds[selected]=(1-float(alpha))*preds[tree]+float(alpha)*preds[cnn]
        point=preds[selected]
        radius=conformal_radius(df.iloc[ca].agb_mg_ha,point[:len(ca)])
        lo,hi=intervals(point[len(ca):],radius)
        # Prespecified adaptive interval model; point-model selection is unaffected.
        quantiles=[]
        cols=feature_sets(df)['geo']
        for q in [.05,.95]:
            qm=CatBoostRegressor(iterations=1200,depth=6,learning_rate=.04,l2_leaf_reg=10,loss_function=f'Quantile:alpha={q}',thread_count=4,random_seed=SEED,verbose=False,allow_writing_files=False)
            qm.fit(df.iloc[tr][cols],df.iloc[tr].agb_mg_ha)
            qm.save_model(str(output/f'quantile_{q:.2f}.cbm'))
            quantiles.append(np.maximum(0,qm.predict(df.iloc[predict_ids][cols])))
        qlow=np.minimum(*quantiles);qhigh=np.maximum(*quantiles)
        corrections={}
        for country in ['Austria','Greece']:
            mask=df.iloc[ca].region.to_numpy()==country
            if mask.sum()<100:raise ValueError('Insufficient regional interval calibration')
            corrections[country]=cqr_radius(df.iloc[ca].agb_mg_ha.to_numpy()[mask],qlow[:len(ca)][mask],qhigh[:len(ca)][mask])
        corr=df.iloc[te].region.map(corrections).to_numpy()
        ql=np.maximum(0,qlow[len(ca):]-corr);qh=qhigh[len(ca):]+corr
    point_name=tree if selected.startswith('blend:') else selected
    point_cols=tabular_candidates(df)[point_name][0] if point_name in tabular_candidates(df) else None
    bundle={'format':1,'selected':selected,'point_model':point_name,'point_features':point_cols,'point_file':None if point_cols is None else 'selected_model.cbm' if point_name.startswith('catboost') or point_name=='geography_only' else 'selected_model.joblib','cnn_weight':float(alpha) if selected.startswith('blend:') else 1. if needs_cnn else 0.,'cnn_variant':cnn if selected.startswith('blend:') else selected if needs_cnn else None,'quantile_features':cols,'regional_cqr_corrections':corrections,'regions':['Austria','Greece'],'carbon_fraction':.47,'scope':'Footprint AGB estimates for the studied regional domain; no field-truth, wall-to-wall or credit certification.'}
    (output/'model_bundle.json').write_text(json.dumps(bundle,indent=2)+'\n')
    test=df.iloc[te][['source_id','region','block','lat','lon','agb_mg_ha']].copy()
    for name,pp in preds.items():test[name]=pp[len(ca):]
    test['prediction']=point[len(ca):];test['lower90']=ql;test['upper90']=qh;test['symmetric_lower90']=lo;test['symmetric_upper90']=hi
    test['carbon_mg_c_ha_cf047']=test.prediction*.47
    test.to_csv(output/'reserved_predictions.csv.gz',index=False)
    calibration=df.iloc[ca][['source_id','region','block','agb_mg_ha']].copy();calibration['prediction']=point[:len(ca)];calibration['quantile_low']=qlow[:len(ca)];calibration['quantile_high']=qhigh[:len(ca)]
    calibration.to_csv(output/'interval_calibration.csv.gz',index=False)
    rows=[]
    for region in ['all','Austria','Greece']:
        mask=np.ones(len(test),bool) if region=='all' else (test.region==region).to_numpy()
        for name in sorted({'centre_extra_trees','context_boosting','prior_extra_trees400','geography_only',selected}):
            rows.append({'region':region,'model':name,'n':int(mask.sum()),**metrics(test.agb_mg_ha[mask],test[name][mask])})
    pd.DataFrame(rows).to_csv(output/'reserved_scores.csv',index=False)
    bins=[]
    for region,g in test.groupby('region'):
        for low,high in [(0,50),(50,100),(100,200),(200,300),(300,400),(400,501)]:
            gg=g[(g.agb_mg_ha>=low)&(g.agb_mg_ha<high)]
            if len(gg)>1:
                for name in ['centre_extra_trees','context_boosting','prior_extra_trees400','prediction']:
                    bins.append({'region':region,'bin':f'{low}-{high}','model':name,'n':len(gg),**metrics(gg.agb_mg_ha,gg[name])})
    pd.DataFrame(bins).to_csv(output/'biomass_bin_scores.csv',index=False)
    baseline_radius=conformal_radius(df.iloc[ca].agb_mg_ha,preds['prior_extra_trees400'][:len(ca)])
    baseline_bounds=intervals(test.prior_extra_trees400.to_numpy(),baseline_radius)
    result={'baseline_prior_symmetric_interval':interval_metrics(test.agb_mg_ha,*baseline_bounds),'selected_model':selected,'scores':rows,'symmetric_interval':interval_metrics(test.agb_mg_ha,lo,hi),'adaptive_interval':interval_metrics(test.agb_mg_ha,ql,qh),'adaptive_by_country':{r:interval_metrics(g.agb_mg_ha,g.lower90,g.upper90) for r,g in test.groupby('region')},'symmetric_radius':radius,'regional_cqr_corrections':corrections,'bootstrap_vs_centre':block_bootstrap(test.agb_mg_ha.to_numpy(),test.prediction.to_numpy(),test.centre_extra_trees.to_numpy(),test.block),'bootstrap_vs_prior':block_bootstrap(test.agb_mg_ha.to_numpy(),test.prediction.to_numpy(),test.prior_extra_trees400.to_numpy(),test.block),'bootstrap_vs_context':block_bootstrap(test.agb_mg_ha.to_numpy(),test.prediction.to_numpy(),test.context_boosting.to_numpy(),test.block),'assessment_disclosure':'Previously used for uncertainty calibration in the earlier European experiment; never part of current development or interval calibration. Not pristine external validation. This is a new matched reserved spatial point assessment.','frozen_selection_sha256':sha256(output/'frozen_selection.json'),'plan_sha256':sha256(output/'plan.json'),'assessment_extra':artifacts}
    (output/'assessment.json').write_text(json.dumps(result,indent=2)+'\n')
    print(pd.DataFrame(rows).to_string(index=False),flush=True);print(json.dumps({k:v for k,v in result.items() if 'interval' in k or 'bootstrap' in k},indent=2),flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['develop','assess']);ap.add_argument('--cache',required=True);ap.add_argument('--output',default='europe/research/results');a=ap.parse_args()
    (develop if a.stage=='develop' else assess)(a.cache,a.output)
if __name__=='__main__':main()
