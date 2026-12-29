from pathlib import Path
import os
PROJECT=Path(__file__).resolve().parents[2]
AUDIT_WORK=Path(os.environ.get('BIOMASS_AUDIT_WORK','work/industry-audit'))
CACHE=Path(os.environ.get('BIOMASS_PATCH_CACHE','work/biomass-research-v3/cache'))
import json,pathlib,numpy as np,pandas as pd
from sklearn.neighbors import BallTree
root=pathlib.Path(str(AUDIT_WORK));out=pathlib.Path(PROJECT/'europe/industry')
raw=pd.concat([pd.read_parquet(p) for p in sorted((root/'metadata').glob('*.parquet'))],ignore_index=True)
raw=raw.drop_duplicates().reset_index(drop=True)
f=pd.read_csv(PROJECT/'europe/research/features.csv.gz')
tree=BallTree(np.radians(raw[['lat','lon']]),metric='haversine')
ids,dist=tree.query_radius(np.radians(f[['lat','lon']]),r=3/6371000,return_distance=True,sort_results=True)
cols=['agbd_se','gedi_num_days','s2_num_days','leaf_off_f','pft_class','region_cla','sensitivity','solar_elev','urban_prop','rh98']
rows=[]
for i,(near,distance) in enumerate(zip(ids,dist)):
    r=f.iloc[i];d=raw.iloc[near].copy();d['match_distance_m']=distance*6371000
    d=d[np.isclose(d.label,r.agb_mg_ha,rtol=0,atol=.001)&(d.s2_num_days==r.s2_offset_days)]
    unique=d[cols].drop_duplicates()
    row={'source_id':r.source_id,'metadata_matches':len(d),'metadata_status':'unmatched' if len(d)==0 else 'ambiguous' if len(unique)!=1 else 'matched'}
    if row['metadata_status']=='matched':row.update(unique.iloc[0].to_dict());row['match_distance_m']=float(d.match_distance_m.min())
    rows.append(row)
joined=f[['source_id','region','lat','lon','agb_mg_ha','s2_offset_days']].merge(pd.DataFrame(rows),on='source_id',validate='one_to_one')
joined['leaf_off_decoded']=np.where(joined.leaf_off_f.isin([0,1]),joined.leaf_off_f,np.nan)
joined['s2_gedi_lag_days']=joined.gedi_num_days-joined.s2_num_days
joined.to_csv(out/'recovered_metadata.csv.gz',index=False)
print('RAW',len(raw),'MATCH',pd.crosstab(joined.region,joined.metadata_status).to_string(),flush=True)
print(joined[cols+['s2_gedi_lag_days']].describe().to_string(),flush=True)
(root/'join-summary.json').write_text(json.dumps({'raw_records':len(raw),'status':pd.crosstab(joined.region,joined.metadata_status).to_dict(),'revision':(root/'raw-revision.txt').read_text().strip()},indent=2))
