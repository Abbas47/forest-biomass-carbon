"""Cache paired imagery and contextual features without opening the old assessment file."""
import argparse,json
from pathlib import Path
import h5py,numpy as np,pandas as pd
from . import protocol as p
from .context import context_features
from .data import reflectance,radar_db,sha256
from .europe import SOURCES

def geographic_features(df,date):
    # Known location/acquisition covariates, explicitly audited under spatial holdouts.
    return pd.DataFrame({'geo_lat_sin':np.sin(np.radians(df.lat)),'geo_lat_cos':np.cos(np.radians(df.lat)),'geo_lon_sin':np.sin(np.radians(df.lon)),'geo_lon_cos':np.cos(np.radians(df.lon)),'s2_annual_sin':np.sin(2*np.pi*np.asarray(date)/365.25),'s2_annual_cos':np.cos(2*np.pi*np.asarray(date)/365.25)})

def prepare(train,val,base,output):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(base)
    df=df[df.split.isin(['train','tune','calibrate'])].reset_index(drop=True)
    df['research_role']=np.where(df.split=='calibrate','reserved_assessment','development')
    df['cache_index']=np.arange(len(df))
    image=np.lib.format.open_memmap(output/'patches.npy',mode='w+',dtype='float32',shape=(len(df),16,25,25))
    frames=[];dates=np.zeros(len(df));quality={}
    for name,path in [('train',train),('val',val)]:
        if sha256(path)!=SOURCES[name][0]:raise ValueError('Source integrity failure')
        sub=df[df.source_file==name].copy();sub['row']=sub.source_id.str.split(':').str[-1].astype(int)
        with h5py.File(path) as f:
            fields=[];f.visit(fields.append);quality[name]={'fields':fields,'sha256':SOURCES[name][0]}
            for a in sorted(set((sub.row//512)*512)):
                b=min(a+512,len(f['GEDI/agbd']));wanted=sub[(sub.row>=a)&(sub.row<b)]
                local=(wanted.row-a).to_numpy();idx=wanted.cache_index.to_numpy()
                s2=f['S2_bands'][a:b][local];offs=f['Sentinel_metadata/S2_boa_offset'][a:b][local]
                alos=f['ALOS_bands'][a:b][local];dem=f['DEM'][a:b][local];lc=f['LC'][a:b][local]
                optical=reflectance(s2,offs).astype('float32');radar=radar_db(alos).astype('float32')
                terrain=np.where(dem==-9999,np.nan,dem).astype('float32')/1000
                forest=np.isin(lc[...,0],list(range(111,117))+list(range(121,127))).astype('float32')
                image[idx]=np.concatenate([optical,radar,terrain[...,None],forest[...,None]],axis=-1).transpose(0,3,1,2)
                features=context_features(s2,offs,alos,dem,lc);features['source_id']=wanted.source_id.to_numpy();frames.append(features)
                dates[idx]=f['Sentinel_metadata/S2_date'][a:b][local]
                df.loc[idx,'source_lc_confidence']=np.where(lc[:,12,12,1]==255,np.nan,lc[:,12,12,1]/100)
                df.loc[idx,'s2_offset_days']=dates[idx]
        image.flush();print('cached',name,len(sub),flush=True)
    df=df.merge(pd.concat(frames,ignore_index=True),on='source_id',validate='one_to_one')
    df=pd.concat([df.reset_index(drop=True),geographic_features(df,df.s2_offset_days)],axis=1)
    df.to_csv(output/'features.csv.gz',index=False)
    info={'source_revision':p.REVISION,'source_files':quality,'channels':p.BANDS+['ALOS_HH_dB','ALOS_HV_dB','elevation_km','forest_mask'],'rows':len(df),'roles':df.research_role.value_counts().to_dict(),'features_sha256':sha256(output/'features.csv.gz'),'patches_sha256':sha256(output/'patches.npy'),'assessment_disclosure':'Reserved rows were previously used for conformal uncertainty calibration, not new point-model selection. This is not a pristine external geographic test. Old source test HDF5 was not opened.','quality_correction':'AGBD paper documents upstream GEDI sensitivity, quality and beam filtering and SCL-based patch selection. Missing Lite quality fields do not imply absent upstream filtering.','geography':'Coordinates and acquisition-season covariates are available inputs, not reference labels. Geographic extrapolation must be separately evaluated.'}
    (output/'manifest.json').write_text(json.dumps(info,indent=2)+'\n')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--train',required=True);ap.add_argument('--val',required=True);ap.add_argument('--base',default='europe/data.csv.gz');ap.add_argument('--output',required=True);a=ap.parse_args();prepare(a.train,a.val,a.base,a.output)
