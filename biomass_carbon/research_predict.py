"""Apply the locally trained bundle to correctly prepared, paired footprint inputs."""
import argparse,json
from pathlib import Path
import joblib,numpy as np,pandas as pd
from catboost import CatBoostRegressor
from .research_model import PatchFusion,predict
from .carbon import carbon_density,co2_stock_equivalent

def apply_bundle(bundle_dir,features,patches=None):
    root=Path(bundle_dir);bundle=json.loads((root/'model_bundle.json').read_text())
    if not set(features.region)<=set(bundle['regions']):raise ValueError('Region outside the validated study-domain labels')
    point=np.zeros(len(features))
    if bundle['point_file']:
        path=root/bundle['point_file']
        if path.suffix=='.cbm':
            model=CatBoostRegressor();model.load_model(str(path))
        else:model=joblib.load(path)
        point=np.maximum(0,model.predict(features[bundle['point_features']]))
    if bundle['cnn_weight']:
        import torch
        if patches is None:raise ValueError('Paired image patches required by the selected CNN blend')
        prep=joblib.load(root/'models/cnn_preprocessing.joblib')
        model=PatchFusion(prep['channels'],prep['tabular_dimensions']).to(memory_format=torch.channels_last)
        variant='cnn_balanced.pt' if bundle['cnn_variant'].endswith('balanced') else 'cnn_ordinary.pt'
        model.load_state_dict(torch.load(root/'models'/variant,map_location='cpu',weights_only=True))
        tab=prep['scaler'].transform(prep['imputer'].transform(features[prep['features']])).astype('float32')
        ids=features.cache_index.to_numpy().astype(int) if 'cache_index' in features else np.arange(len(features))
        cnn=predict(model,patches,ids,tab,prep['image_mean'],prep['image_std'],prep['target_mean'])
        point=(1-bundle['cnn_weight'])*point+bundle['cnn_weight']*cnn
    raw=[]
    for q in [.05,.95]:
        model=CatBoostRegressor();model.load_model(str(root/f'quantile_{q:.2f}.cbm'))
        raw.append(np.maximum(0,model.predict(features[bundle['quantile_features']])))
    correction=features.region.map(bundle['regional_cqr_corrections']).to_numpy()
    result=features[[c for c in ['source_id','region','lat','lon'] if c in features]].copy()
    result['predicted_agb_mg_ha']=point
    result['lower90_agb_mg_ha']=np.maximum(0,np.minimum(*raw)-correction)
    result['upper90_agb_mg_ha']=np.maximum(*raw)+correction
    result['carbon_mg_c_ha_cf047']=carbon_density(point)
    result['co2_stock_equivalent_mg_ha_cf047']=co2_stock_equivalent(point)
    return result

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--bundle',default='europe/research/results');ap.add_argument('--features',required=True);ap.add_argument('--patches');ap.add_argument('--output',required=True);a=ap.parse_args()
    features=pd.read_csv(a.features);patches=np.load(a.patches,mmap_mode='r') if a.patches else None
    output=Path(a.output);output.parent.mkdir(parents=True,exist_ok=True)
    apply_bundle(a.bundle,features,patches).to_csv(output,index=False)

if __name__=='__main__':main()
