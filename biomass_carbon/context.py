"""Development-only spatial ablations of context and independently mapped forest class."""
import argparse,json,warnings
from pathlib import Path
import h5py,numpy as np,pandas as pd
from sklearn.ensemble import ExtraTreesRegressor,HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import BallTree
from threadpoolctl import threadpool_limits
from . import protocol as p
from .data import feature_frame,sha256
from .europe import SOURCES
from .experiment import metrics

FOREST_CLASSES=list(range(111,117))+list(range(121,127))

def context_features(s2,offset,radar,dem,lc):
    if s2.shape[1:3]!=(25,25):raise ValueError('Expected centred 25x25 source patches')
    result={}
    for window in [9,25]:
        a=(25-window)//2;b=a+window
        feats,valid=feature_frame(s2[:,a:b,a:b],offset,radar[:,a:b,a:b],dem[:,a:b,a:b])
        result.update({f'context{window}_{c}':feats[c].to_numpy() for c in p.FEATURES})
        result[f'context{window}_valid_fraction']=valid
        cover=lc[:,a:b,a:b,0]
        result[f'forest_fraction{window}']=np.mean(np.isin(cover,FOREST_CLASSES),axis=(1,2))
    for code in FOREST_CLASSES:result[f'forest_class_{code}']=(lc[:,12,12,0]==code).astype(float)
    return pd.DataFrame(result)

def prepare(train_path,val_path,base_path,output):
    base=pd.read_csv(base_path)
    # Only development observations contribute extracted features and model fitting.
    development=base.loc[base.split.isin(['train','tune'])].copy().reset_index(drop=True)
    pieces=[];audit={}
    for name,path in [('train',train_path),('val',val_path)]:
        if sha256(path)!=SOURCES[name][0]:raise ValueError('Source checksum mismatch')
        selected=development[development.source_file==name].copy()
        selected['row']=selected.source_id.str.split(':').str[-1].astype(int)
        with h5py.File(path) as f:
            keys=[];f.visit(keys.append)
            audit[name]={'available_fields':keys,'source_sha256':SOURCES[name][0]}
            for start in sorted(set((selected.row//512)*512)):
                end=min(start+512,len(f['GEDI/agbd']))
                wanted=selected[(selected.row>=start)&(selected.row<end)].copy()
                local=(wanted.row-start).to_numpy()
                extra=context_features(f['S2_bands'][start:end][local],f['Sentinel_metadata/S2_boa_offset'][start:end][local],f['ALOS_bands'][start:end][local],f['DEM'][start:end][local],f['LC'][start:end][local])
                extra['source_id']=wanted.source_id.to_numpy()
                pieces.append(extra)
        print('extracted context',name,len(selected),flush=True)
    result=development.merge(pd.concat(pieces,ignore_index=True),on='source_id',validate='one_to_one')
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True);result.to_csv(output,index=False)
    audit.update(development_rows=len(result),excluded_subsets=['calibrate','test'],source_revision=p.REVISION,base_sha256=sha256(base_path),features_sha256=sha256(output),caution='Finite-value filters are not cloud masks; no new cloud/quality flags or field references were obtained. Context is not an increase in target resolution. Forest classes come from independent source land cover, not GEDI height.')
    output.with_suffix('.audit.json').write_text(json.dumps(audit,indent=2)+'\n')

def configs(df):
    contexts=[c for c in df if c.startswith('context') or c.startswith('forest_fraction')]
    cover=[c for c in df if c.startswith('forest_class_')]
    # Matched tree counts isolate input changes; these are not the earlier 400-tree test scores.
    def et():return make_pipeline(SimpleImputer(add_indicator=True),ExtraTreesRegressor(n_estimators=150,min_samples_leaf=5,max_features=.8,n_jobs=4,random_state=247))
    return {'centre_extra_trees':(p.FEATURES,et()),'context_extra_trees':(p.FEATURES+contexts,et()),'context_forest_type_extra_trees':(p.FEATURES+contexts+cover,et()),'context_forest_type_boosting':(p.FEATURES+contexts+cover,make_pipeline(SimpleImputer(add_indicator=True),HistGradientBoostingRegressor(max_iter=300,max_leaf_nodes=15,min_samples_leaf=30,l2_regularization=30,learning_rate=.04,early_stopping=False,random_state=247)))}

def run(path,output):
    df=pd.read_csv(path)
    if not set(df.split)<= {'train','tune'} or (df.source_file=='test').any():raise ValueError('Assessment/calibration contamination')
    if df.source_id.duplicated().any():raise ValueError('Duplicate observations')
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    folds=StratifiedGroupKFold(n_splits=4,shuffle=True,random_state=247)
    rows=[];predictions=[];audit=[]
    with threadpool_limits(limits=4):
        for fold,(tr,va) in enumerate(folds.split(df,df.region,groups=df.block)):
            train,val=df.iloc[tr],df.iloc[va]
            distance,_=BallTree(np.radians(train[['lat','lon']]),metric='haversine').query(np.radians(val[['lat','lon']]))
            minimum=float(distance.min()*6371000)
            if minimum<1800:raise ValueError('Geographic separation failed')
            audit.append({'fold':fold,'train_rows':len(tr),'validation_rows':len(va),'minimum_m':minimum})
            for name,(cols,model) in configs(df).items():
                model.fit(train[cols],train.agb_mg_ha)
                pred=np.maximum(0,model.predict(val[cols]))
                held=val[['source_id','region','block','agb_mg_ha']].copy();held['prediction']=pred;held['fold']=fold;held['model']=name;predictions.append(held)
                row={'fold':fold,'model':name,**metrics(val.agb_mg_ha,pred)}
                row['country_macro_rmse']=float(np.mean([metrics(val.loc[val.region==r,'agb_mg_ha'],pred[val.region==r])['rmse_mg_ha'] for r in ['Austria','Greece']]))
                rows.append(row);print(fold,name,round(row['country_macro_rmse'],3),flush=True)
    scores=pd.DataFrame(rows);held=pd.concat(predictions,ignore_index=True)
    summary=scores.groupby('model').agg(mean_country_macro_rmse=('country_macro_rmse','mean'),fold_sd=('country_macro_rmse','std'),mean_pooled_rmse=('rmse_mg_ha','mean')).sort_values('mean_country_macro_rmse').reset_index()
    scores.to_csv(output/'fold_scores.csv',index=False);summary.to_csv(output/'summary.csv',index=False);held.to_csv(output/'oof_predictions.csv.gz',index=False)
    details={'seed':247,'folds':audit,'features_sha256':sha256(path),'feature_sets':{k:v[0] for k,v in configs(df).items()},'model_parameters':{k:v[1].steps[-1][1].get_params() for k,v in configs(df).items()},'interpretation':'Development-only spatial cross-validation, not a new independent-test result. Existing European test and calibration observations excluded. Different tree budget from earlier assessment; compare only matched candidates here.'}
    (output/'protocol.json').write_text(json.dumps(details,indent=2)+'\n')
    print(summary.to_string(index=False),flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--train');ap.add_argument('--val');ap.add_argument('--base',default='europe/data.csv.gz');ap.add_argument('--data',default='europe/context/development.csv.gz');ap.add_argument('--results',default='europe/context/results');a=ap.parse_args()
    if a.train:prepare(a.train,a.val,a.base,a.data)
    run(a.data,a.results)
if __name__=='__main__':main()
