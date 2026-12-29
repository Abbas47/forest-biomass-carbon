from pathlib import Path
import os
PROJECT=Path(__file__).resolve().parents[2]
AUDIT_WORK=Path(os.environ.get('BIOMASS_AUDIT_WORK','work/industry-audit'))
CACHE=Path(os.environ.get('BIOMASS_PATCH_CACHE','work/biomass-research-v3/cache'))
import sys,json,pathlib,time
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np,pandas as pd,pyarrow.parquet as pq
sys.path.insert(0,str(AUDIT_WORK))
from scan_footers import footer,europe,RangeFile
root=pathlib.Path(str(AUDIT_WORK));out=root/'metadata';out.mkdir(exist_ok=True)
coarse=json.load(open(root/'coarse_footers.json'))
jobs=set()
for f in coarse:
 if any(europe(b) for b in f['boxes']):
  limit=1659 if f['split']=='train' else 448
  jobs.update((f['split'],i) for i in range(max(0,f['index']-32),min(limit,f['index']+33)))
def recover(job):
 split,index=job;target=out/f'{split}-{index}.parquet'
 if target.exists():return {'split':split,'index':index,'cached':True,'rows':len(pd.read_parquet(target))}
 info=footer(split,index);groups=[i for i,b in enumerate(info['boxes']) if europe(b)]
 if not groups:return {'split':split,'index':index,'rows':0}
 source=RangeFile(info['url'],info['size']);payload=(root/'footers'/f'{split}-{index}.bin').read_bytes();source.cache[(info['size']-len(payload),len(payload))]=payload
 f=pq.ParquetFile(source)
 for i in groups:
  g=f.metadata.row_group(i);chunks=[g.column(j) for j in range(1,g.num_columns)]
  spans=[(min(c.dictionary_page_offset or c.data_page_offset,c.data_page_offset),c.total_compressed_size) for c in chunks]
  start=min(a for a,n in spans);end=max(a+n for a,n in spans)
  source.seek(start);source.read(end-start)
 table=f.read_row_groups(groups,columns=['label','metadata'],use_threads=False)
 df=pd.json_normalize(table.to_pylist());df.columns=[x.replace('metadata.','') for x in df]
 df=df[(df.lon>=9)&(df.lon<=30)&(df.lat>=34)&(df.lat<=50)].copy();df['raw_split']=split;df['raw_shard']=index
 df.to_parquet(target,index=False)
 return {'split':split,'index':index,'rows':len(df),'downloaded':source.total}
print('JOBS',len(jobs),flush=True)
results=[]
with ThreadPoolExecutor(max_workers=2) as pool:
 futures={pool.submit(recover,j):j for j in sorted(jobs)}
 for future in as_completed(futures):
  try:v=future.result();results.append(v);print(v,flush=True)
  except Exception as e:print('ERROR',futures[future],str(e),flush=True)
(root/'recovery-index.json').write_text(json.dumps(results,indent=2))
print('DONE',len(results),'rows',sum(v['rows'] for v in results),flush=True)
