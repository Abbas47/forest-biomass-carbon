from pathlib import Path
import os
PROJECT=Path(__file__).resolve().parents[2]
AUDIT_WORK=Path(os.environ.get('BIOMASS_AUDIT_WORK','work/industry-audit'))
CACHE=Path(os.environ.get('BIOMASS_PATCH_CACHE','work/biomass-research-v3/cache'))
import sys,json,pathlib,re,requests,time
from concurrent.futures import ThreadPoolExecutor,as_completed
import pyarrow.parquet as pq
sys.path.insert(0,str(AUDIT_WORK))
from parquet_metadata import RangeFile,NETWORK_STOP
root=pathlib.Path(str(AUDIT_WORK));rev=(root/'raw-revision.txt').read_text().strip()
urls=json.load(open(root/'parquet-urls.json'))['default']
cache=root/'footers';cache.mkdir(exist_ok=True)
def footer(split,index):
 if NETWORK_STOP.is_set():raise RuntimeError("Network recovery stopped after rate limiting")
 count=len(urls[split]);path=f'data/{split}-{index:05d}-of-{count:05d}.parquet'
 url=f'https://huggingface.co/datasets/prs-eth/AGBD_raw/resolve/{rev}/{path}'
 local=cache/f'{split}-{index}.bin';meta=local.with_suffix('.json')
 for retry in range(4):
  try:
   if local.exists():
    payload=local.read_bytes();info=json.load(open(meta));size=info['size']
   else:
    r=requests.get(url,headers={'Range':'bytes=-65536'},params={'audit_footer':'1'},timeout=(30,120))
    if r.status_code==429:NETWORK_STOP.set()
    r.raise_for_status()
    if r.status_code!=206:raise ValueError('Range not honored')
    size=int(r.headers['content-range'].split('/')[-1]);payload=r.content
    if len(payload)!=min(65536,size):raise ValueError('Wrong footer length')
    info={'size':size,'url':url,'path':path,'split':split,'index':index}
    local.write_bytes(payload);meta.write_text(json.dumps(info))
   source=RangeFile(url,size);source.cache[(size-len(payload),len(payload))]=payload
   f=pq.ParquetFile(source)
   boxes=[]
   for i in range(f.metadata.num_row_groups):
    g=f.metadata.row_group(i);columns={g.column(j).path_in_schema:g.column(j) for j in range(g.num_columns)}
    la=columns['metadata.lat'].statistics;lo=columns['metadata.lon'].statistics
    boxes.append([float(lo.min),float(la.min),float(lo.max),float(la.max)])
   info['boxes']=boxes
   return info
  except Exception:
   if retry==3 or NETWORK_STOP.is_set():raise
   time.sleep(2*(retry+1))
def europe(box):
 west,south,east,north=box
 return east>=9 and west<=30 and north>=34 and south<=50
if __name__=='__main__':
 jobs=[(split,i) for split in ['train','validation'] for i in sorted(set(list(range(0,len(urls[split]),32))+[len(urls[split])-1]))]
 results=[]
 with ThreadPoolExecutor(max_workers=2) as pool:
  for future in as_completed([pool.submit(footer,*j) for j in jobs]):
   v=future.result();results.append(v)
   print(v['split'],v['index'],v['boxes'][0], 'EU' if any(europe(b) for b in v['boxes']) else '',flush=True)
 (root/'coarse_footers.json').write_text(json.dumps(results))
 print('COUNTS',{k:len(v) for k,v in urls.items()},flush=True)
