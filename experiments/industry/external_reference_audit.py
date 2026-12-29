from pathlib import Path
import os
PROJECT=Path(__file__).resolve().parents[2]
AUDIT_WORK=Path(os.environ.get('BIOMASS_AUDIT_WORK','work/industry-audit'))
CACHE=Path(os.environ.get('BIOMASS_PATCH_CACHE','work/biomass-research-v3/cache'))
import json,pathlib,numpy as np,pandas as pd
from sklearn.neighbors import BallTree
root=pathlib.Path(str(AUDIT_WORK));out=pathlib.Path(PROJECT/'europe/industry')
f=pd.read_csv(PROJECT/'europe/research/features.csv.gz');ref=pd.read_parquet(root/'agbref2020_500m.parquet');rows=[]
for name,box in [('Austria',(9,45,18,50)),('Greece',(19,34,30,42))]:
 w,s,e,n=box;g=ref[(ref.POINT_X>=w)&(ref.POINT_X<=e)&(ref.POINT_Y>=s)&(ref.POINT_Y<=n)].copy();shots=f[f.region==name]
 row={'study_box':name,'reference_year':2020,'reference_support_m':500,'reference_cells_in_box':len(g),'strict_quality_cells_in_box':int(g.QUALITY_STRICT_FILTER.sum())}
 if len(g):
  tree=BallTree(np.radians(g[['POINT_Y','POINT_X']]),metric='haversine');d,_=tree.query(np.radians(shots[['lat','lon']]))
  row.update(nearest_centroid_m=float(d.min()*6371000),footprints_with_centroid_within_350m=int((d[:,0]*6371000<=350).sum()))
  for c in [c for c in g if c.startswith('QUALITY')]:row[c]=int(g[c].sum())
 else:row.update(nearest_centroid_m=None,footprints_with_centroid_within_350m=0)
 row['valid_external_validation_pairs']=0;rows.append(row)
record=json.load(open(root/'agbref-record.json'))
report={'reference':'AGBref v2, 2020 500m table','source':'https://zenodo.org/records/20793072','license':'CC BY 4.0','download_md5':'c96bd1aba832f3ea0db3f9eb2c62751c','reference_archive_bytes':50273714,'audit':rows,'decision':'No valid direct footprint comparison or target replacement. Study boxes are not country boundaries. Centroid proximity alone is not a footprint-polygon intersection test; coarse support and absence of strict quality cells independently prevent footprint validation.','next_step':'Validate a wall-to-wall map aggregated to the actual 500m equal-area reference grid, with contemporaneous strict quality references and known independent calibration lineage. Do not average sparse GEDI shots as if they covered a reference cell.'}
(out/'external_reference_audit.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
