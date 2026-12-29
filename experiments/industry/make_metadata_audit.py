from pathlib import Path
import os
PROJECT=Path(__file__).resolve().parents[2]
AUDIT_WORK=Path(os.environ.get('BIOMASS_AUDIT_WORK','work/industry-audit'))
CACHE=Path(os.environ.get('BIOMASS_PATCH_CACHE','work/biomass-research-v3/cache'))
import json,pathlib,numpy as np,pandas as pd
root=pathlib.Path(str(AUDIT_WORK));out=pathlib.Path(PROJECT/'europe/industry')
f=pd.read_csv(out/'recovered_metadata.csv.gz');matched=f[f.metadata_status=='matched'].copy()
matched['relative_se']=matched.agbd_se/np.maximum(matched.agb_mg_ha,1)
rows=[]
for region,g in matched.groupby('region'):
 rows.append({'region':region,'matched_n':len(g),'all_n':int((f.region==region).sum()),'coverage':len(g)/(f.region==region).sum(),'median_match_distance_m':g.match_distance_m.median(),'max_match_distance_m':g.match_distance_m.max(),'median_lag_days':g.s2_gedi_lag_days.median(),'lag_90pct_days':g.s2_gedi_lag_days.quantile(.9),'lag_over_90_fraction':(g.s2_gedi_lag_days>90).mean(),'negative_lag_n':int((g.s2_gedi_lag_days<0).sum()),'max_lag_days':g.s2_gedi_lag_days.max(),'median_agbd_se':g.agbd_se.median(),'rms_agbd_se':float(np.sqrt(np.mean(g.agbd_se**2))),'median_relative_se':g.relative_se.median(),'leaf_off_n':int((g.leaf_off_f==1).sum()),'leaf_flag_unknown_n':int((~g.leaf_off_f.isin([0,1])).sum()),'sensitivity_min':g.sensitivity.min(),'sensitivity_max':g.sensitivity.max(),'sensitivity_below_095_n':int((g.sensitivity<.95).sum()),'multiple_consistent_matches_n':int((g.metadata_matches>1).sum())})
pd.DataFrame(rows).to_csv(out/'metadata_quality_summary.csv',index=False)
# Preserve missing/ambiguous records; no fabricated metadata.
base=pd.read_csv(PROJECT/'europe/research/features.csv.gz')[['source_id','research_role']];f=f.merge(base,on='source_id',validate='one_to_one')
old=pd.read_csv(PROJECT/'europe/research/results/reserved_predictions.csv.gz')[['source_id','prediction']];a=f.merge(old,on='source_id',how='inner');a['squared_error']=(a.prediction-a.agb_mg_ha)**2;a['bias']=a.prediction-a.agb_mg_ha
a['lag_bin']=pd.cut(a.s2_gedi_lag_days,[-1,30,90,180,9999],labels=['0–30','31–90','91–180','181+'])
s=a.groupby(['region','lag_bin'],observed=True).agg(n=('source_id','size'),reference_mean=('agb_mg_ha','mean'),mean_squared_error=('squared_error','mean'),bias=('bias','mean')).reset_index();s['rmse']=np.sqrt(s.pop('mean_squared_error'));s.to_csv(out/'retrospective_lag_diagnostics.csv',index=False)
# The parent raw dataset may have a wider response range than the Lite source.
raw=pd.concat([pd.read_parquet(p,columns=['lat','lon','label','s2_num_days','gedi_num_days']) for p in sorted((root/'metadata').glob('*.parquet'))],ignore_index=True).drop_duplicates()
records=[]
for region,box in [('Austria',(9,45,18,50)),('Greece',(19,34,30,42))]:
 w,so,e,no=box;g=raw[(raw.lon>=w)&(raw.lon<=e)&(raw.lat>=so)&(raw.lat<=no)]
 records.append({'region_box':region,'recovered_raw_unique_records':len(g),'agb_over_500_n':int((g.label>500).sum()),'agb_over_500_fraction':float((g.label>500).mean()),'max_agb':float(g.label.max())})
pd.DataFrame(records).to_csv(out/'raw_response_range_audit.csv',index=False)
files=list((root/'metadata').glob('*.parquet'))
info={'raw_revision':(root/'raw-revision.txt').read_text().strip(),'raw_source':'https://huggingface.co/datasets/prs-eth/AGBD_raw','raw_metadata_shards':len(files),'lite_revision':'45e8b8738bd7f4b6275e49d074af18c7c1df5607','match_rule':'Nearest candidates within 3m, AGB agreement within 0.001 Mg/ha, identical S2 date; accept only one distinct quality/date/height metadata vector across all candidates. No shot IDs in Lite; these are consistent matches, not verified original shot-ID joins.','status':pd.crosstab(f.region,f.metadata_status).to_dict(),'scope':'Geographically targeted shard scan; host rate limiting stopped retrieval. Unmatched records remain missing; no inference that missing metadata means poor quality. No imagery arrays downloaded. Original targets unchanged.','quality_summary':rows,'metadata_predictor_policy':'GEDI height, SE, sensitivity, leaf flag and acquisition date excluded from point predictors. SE/lag only used in explicit training-weight experiment.','uncertainty_caution':'AGB prediction SE is not the full uncertainty of a field inventory, and shared GEDI model errors need not be independent. No noise-floor subtraction, no label replacement, no coverage certification.'}
(out/'metadata_provenance.json').write_text(json.dumps(info,indent=2))
print(pd.DataFrame(rows).to_string(index=False));print(pd.DataFrame(records).to_string(index=False))
