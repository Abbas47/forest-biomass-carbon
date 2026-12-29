"""European follow-up: fresh source test file, spatial buffers, fixed candidate grid."""
import argparse, hashlib, json, os
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.neighbors import BallTree
from threadpoolctl import threadpool_limits
from . import protocol as p
from .data import sha256, decode_coordinates, study_regions, feature_frame
from .spatial import partition
from .experiment import metrics, models, block_bootstrap
from .uncertainty import conformal_radius, intervals, interval_metrics

SOURCES={
 'train':('5dae9e2c4a25f1ed4b6a1a246d47dfe04612902b7246e7075394d0e049ceffc0',5438162186),
 'val':(p.SHA256,p.SIZE),
 'test':('650968472e36537dec2f26b233d8914e83de2c2e7e50d56360adff08f0bc45a8',1658519554)}
EU=['Austria','Greece']

def extract(path, name):
    expected,size=SOURCES[name]
    if Path(path).stat().st_size!=size or sha256(path)!=expected:raise ValueError('Source integrity failure '+name)
    parts=[]
    with h5py.File(path) as f:
        lat=decode_coordinates(f['GEDI/lat_decimal'][:],f['GEDI/lat_offset'][:])
        lon=decode_coordinates(f['GEDI/lon_decimal'][:],f['GEDI/lon_offset'][:])
        region=study_regions(lat,lon);y=f['GEDI/agbd'][:];lc=f['LC'][:,12,12,0]
        grid=partition(lat,lon,region)
        keep=np.isin(region,EU)&np.isin(lc,list(range(111,117))+list(range(121,127)))&np.isfinite(y)&(y>=0)&grid.in_block_core.to_numpy()
        for a in range(0,len(y),1024):
            b=min(a+1024,len(y))
            if not keep[a:b].any():continue
            features,q=feature_frame(f['S2_bands'][a:b,11:14,11:14,:],f['Sentinel_metadata/S2_boa_offset'][a:b],f['ALOS_bands'][a:b,11:14,11:14,:],f['DEM'][a:b,11:14,11:14])
            metadata=pd.DataFrame({'source_id':[f'{name}:{i}' for i in range(a,b)],'source_file':name,'lat':lat[a:b],'lon':lon[a:b],'region':region[a:b],'agb_mg_ha':y[a:b],'block':grid.block.iloc[a:b].to_numpy()})
            parts.append(pd.concat([metadata,features],axis=1).loc[keep[a:b]&(q>=.8)])
    result=pd.concat(parts,ignore_index=True)
    print(name,len(result),result.region.value_counts().to_dict(),flush=True)
    return result

def make_splits(development,test):
    # Test geography only is used to enforce separation; test targets do not select models.
    development=development[~development.block.isin(test.block)].copy()
    distance,_=BallTree(np.radians(test[['lat','lon']]),metric='haversine').query(np.radians(development[['lat','lon']]),k=1)
    development=development.loc[distance[:,0]*6371000>=2000].copy()
    def group(b):
        u=int.from_bytes(hashlib.sha256(f'147:{b}'.encode()).digest()[:8],'big')/2**64
        return 'train' if u<.6 else 'tune' if u<.8 else 'calibrate'
    development['split']=development.block.map(group)
    test=test.copy();test['split']='test'
    return pd.concat([development,test],ignore_index=True)

def candidates():
    out={}
    for alpha in [10.,100.]:
        out[f'ridge_{alpha:g}']=make_pipeline(SimpleImputer(),StandardScaler(),Ridge(alpha=alpha))
    for leaf,l2 in [(7,30),(15,30),(31,50)]:
        out[f'boosting_{leaf}']=make_pipeline(SimpleImputer(),HistGradientBoostingRegressor(max_iter=400,max_leaf_nodes=leaf,l2_regularization=l2,learning_rate=.04,min_samples_leaf=30,early_stopping=False,random_state=147))
    for leaf in [5,15]:
        out[f'extra_trees_{leaf}']=make_pipeline(SimpleImputer(),ExtraTreesRegressor(n_estimators=400,min_samples_leaf=leaf,max_features=.8,n_jobs=4,random_state=147))
    out['random_forest']=make_pipeline(SimpleImputer(),RandomForestRegressor(n_estimators=300,min_samples_leaf=5,max_features=.8,n_jobs=4,random_state=147))
    return out

def quantile_pair(df,models_pair):
    raw=np.column_stack([m.predict(df[p.FEATURES]) for m in models_pair])
    return np.maximum(0,raw.min(axis=1)),np.maximum(0,raw.max(axis=1))

def cqr_radius(y,low,high):
    # Nonnegative correction is conservative if the empirical quantile is negative.
    scores=np.maximum(low-y,y-high);rank=int(np.ceil((len(scores)+1)*.9))
    return max(0.,float(np.partition(scores,rank-1)[rank-1])) if rank<=len(scores) else float('inf')

def global_comparator(data_path,test):
    old=pd.read_csv(Path(data_path).parents[1]/'data/biomass_features.csv.gz')
    old_cal=old[old.split=='calibrate'].copy()
    old=old[old.split=='train'].copy()
    def exclude_test(frame):
        grid=partition(frame.lat,frame.lon,frame.region).block
        frame=frame.loc[~grid.isin(test.block).to_numpy()].copy()
        dd,_=BallTree(np.radians(test[['lat','lon']]),metric='haversine').query(np.radians(frame[['lat','lon']]))
        return frame.loc[dd[:,0]*6371000>=2000].copy()
    old=exclude_test(old);old_cal=exclude_test(old_cal)
    _,original=models()['boosting_fusion'];original.fit(old[p.FEATURES],old.agb_mg_ha)
    baseline=np.maximum(0,original.predict(test[p.FEATURES]))
    old_cal_pred=np.maximum(0,original.predict(old_cal[p.FEATURES]))
    old_radius=conformal_radius(old_cal.agb_mg_ha,old_cal_pred)
    dd,_=BallTree(np.radians(test[['lat','lon']]),metric='haversine').query(np.radians(old[['lat','lon']]))
    return baseline,old_radius,float(dd.min()*6371000),len(old),len(old_cal)


def run(data_path,root):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(data_path);train,tune,cal,test=[df[df.split==s].copy() for s in ['train','tune','calibrate','test']]
    if df.source_id.duplicated().any() or df.groupby('block').split.nunique().max()>1:raise ValueError('Leakage')
    audits=[]
    import itertools
    for a,b in itertools.combinations(['train','tune','calibrate','test'],2):
        aa=df[df.split==a];bb=df[df.split==b]
        distances,_=BallTree(np.radians(bb[['lat','lon']]),metric='haversine').query(np.radians(aa[['lat','lon']]),k=1)
        audits.append({'a':a,'b':b,'minimum_m':float(distances.min()*6371000)})
    if min(a['minimum_m'] for a in audits)<1800:raise ValueError('Geographic separation failure')
    scores=[];fitted={}
    with threadpool_limits(limits=4):
        for name,model in candidates().items():
            model.fit(train[p.FEATURES],train.agb_mg_ha)
            pred=np.maximum(0,model.predict(tune[p.FEATURES]))
            scores.append({'model':name,'country_macro_rmse':float(np.mean([metrics(tune.loc[tune.region==r,'agb_mg_ha'],pred[tune.region==r])['rmse_mg_ha'] for r in EU])),**metrics(tune.agb_mg_ha,pred)})
            fitted[name]=model;print(name,scores[-1]['rmse_mg_ha'],flush=True)
        winner=min(scores,key=lambda r:r['country_macro_rmse'])['model'];model=fitted[winner]
        pred=np.maximum(0,model.predict(test[p.FEATURES]));cp=np.maximum(0,model.predict(cal[p.FEATURES]))
        radius=conformal_radius(cal.agb_mg_ha,cp)
        lo,hi=intervals(pred,radius)
        baseline,old_radius,old_minimum_m,old_n,old_cal_n=global_comparator(data_path,test)
        qmodels=[]
        for q in [.05,.95]:
            qm=make_pipeline(SimpleImputer(),HistGradientBoostingRegressor(loss='quantile',quantile=q,max_iter=400,max_leaf_nodes=15,l2_regularization=30,learning_rate=.04,min_samples_leaf=30,early_stopping=False,random_state=147))
            qm.fit(train[p.FEATURES],train.agb_mg_ha);qmodels.append(qm)
        cl,ch=quantile_pair(cal,qmodels);tl,th=quantile_pair(test,qmodels)
        radii={}
        for region in EU:
            mask=cal.region==region
            if mask.sum()<50:raise ValueError('Insufficient regional calibration')
            radii[region]=cqr_radius(cal.agb_mg_ha.to_numpy()[mask],cl[mask],ch[mask])
        corrections=test.region.map(radii).to_numpy();ql=np.maximum(0,tl-corrections);qh=th+corrections
    test['original_global']=baseline;test['europe_model']=pred;test['symmetric_low']=lo;test['symmetric_high']=hi;test['cqr_low']=ql;test['cqr_high']=qh
    test['carbon_mg_c_ha_cf047']=pred*.47
    cal['prediction']=cp;cal['quantile_low']=cl;cal['quantile_high']=ch
    rows=[]
    for region in ['all']+EU:
        m=np.ones(len(test),bool) if region=='all' else (test.region==region).to_numpy()
        for name,pp in [('original_global',baseline),('europe_model',pred),('europe_training_mean',np.repeat(train.agb_mg_ha.mean(),len(test)))]:
            rows.append({'region':region,'model':name,'n':int(m.sum()),**metrics(test.agb_mg_ha[m],pp[m])})
    old_lo,old_hi=intervals(baseline,old_radius)
    summary={'original_training_test_minimum_m':old_minimum_m,'original_retained_training_rows':old_n,'original_retained_calibration_rows':old_cal_n,'original_interval':interval_metrics(test.agb_mg_ha,old_lo,old_hi),'selected_model':winner,'selection':'lowest mean Austria/Greece tuning RMSE; test excluded from selection; fixed protocol rerun for audit correction','point_metrics':rows,'symmetric_interval':interval_metrics(test.agb_mg_ha,lo,hi),'regional_cqr_interval':interval_metrics(test.agb_mg_ha,ql,qh),'cqr_by_region':{r:interval_metrics(test.loc[test.region==r,'agb_mg_ha'],ql[test.region==r],qh[test.region==r]) for r in EU},'cqr_corrections':radii,'symmetric_radius':radius,'separation':audits,'counts':pd.crosstab(df.region,df.split).to_dict(),'bootstrap':block_bootstrap(test.agb_mg_ha.to_numpy(),pred,baseline,test.block),'feature_sha256':sha256(data_path),'protocol':'Official source train+val used for development, fresh source test used for assessment; additional spatial exclusions; European forest subset only; not official benchmark scores. Global configuration refitted with test-cell and 2 km test-distance exclusions; global calibration similarly filtered to handle cross-file coordinate duplicates.','limits':'Austria/Greece study boxes only; noisy GEDI reference, missing per-shot errors; spatial dependence; no field validation or credits.'}
    pd.DataFrame(scores).to_csv(root/'tuning.csv',index=False);pd.DataFrame(rows).to_csv(root/'scores.csv',index=False)
    test.to_csv(root/'predictions.csv.gz',index=False);cal.to_csv(root/'calibration.csv.gz',index=False)
    (root/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2),flush=True)
    return summary

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--train');ap.add_argument('--val');ap.add_argument('--test');ap.add_argument('--data',default='europe/data.csv.gz');ap.add_argument('--results',default='europe/results');args=ap.parse_args()
    if args.train:
        development=pd.concat([extract(args.train,'train'),extract(args.val,'val')],ignore_index=True)
        df=make_splits(development,extract(args.test,'test'));Path(args.data).parent.mkdir(parents=True,exist_ok=True);df.to_csv(args.data,index=False)
        Path(args.data).with_suffix('.sources.json').write_text(json.dumps({'revision':p.REVISION,'sources':SOURCES,'features':p.FEATURES,'split_seed':147,'block_degrees':.25,'edge_buffer_m':1000,'test_distance_exclusion_m':2000},indent=2))
    run(args.data,args.results)
if __name__=='__main__':main()
