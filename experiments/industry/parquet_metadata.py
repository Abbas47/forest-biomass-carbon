from pathlib import Path
import os
PROJECT=Path(__file__).resolve().parents[2]
AUDIT_WORK=Path(os.environ.get('BIOMASS_AUDIT_WORK','work/industry-audit'))
CACHE=Path(os.environ.get('BIOMASS_PATCH_CACHE','work/biomass-research-v3/cache'))
import io,requests,pyarrow.parquet as pq,json,pathlib,threading
NETWORK_STOP=threading.Event()
class RangeFile(io.RawIOBase):
 def __init__(self,url,size):self.url=url;self.size=size;self.pos=0;self.session=requests.Session();self.cache={};self.total=0
 def readable(self):return True
 def seekable(self):return True
 def tell(self):return self.pos
 def seek(self,offset,whence=0):
  self.pos=offset if whence==0 else self.pos+offset if whence==1 else self.size+offset
  return self.pos
 def read(self,n=-1):
  if n<0:n=self.size-self.pos
  n=min(n,self.size-self.pos)
  if n==0:return b''
  if n>16*1024**2 or self.total+n>64*1024**2:raise ValueError('Metadata-only byte budget exceeded')
  a=self.pos;b=a+n-1;key=(a,n)
  if key not in self.cache:
   for (start,length),payload in list(self.cache.items()):
    if start<=a and a+n<=start+length:
     self.pos+=n;return payload[a-start:a-start+n]
   if NETWORK_STOP.is_set():raise RuntimeError('Network recovery stopped after rate limiting')
   r=self.session.get(self.url,headers={'Range':f'bytes={a}-{b}'},params={'audit_range':f'{a}-{b}'},timeout=(30,120))
   if r.status_code==429:NETWORK_STOP.set()
   r.raise_for_status()
   if r.status_code!=206 or not r.headers.get('content-range','').startswith(f'bytes {a}-{b}/') or len(r.content)!=n:raise ValueError('Server did not respect bounded range')
   self.cache[key]=r.content;self.total+=n
  self.pos+=n;return self.cache[key]
 def readinto(self,b):
  data=self.read(len(b));b[:len(data)]=data;return len(data)
