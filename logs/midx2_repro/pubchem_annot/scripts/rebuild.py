"""Memory-bounded orchestration of the published build_pop/build_annot rules.
All writes are task-local; stages have durable per-chunk caches.
"""
import os,sys,json,time,gzip,re,hashlib,multiprocessing as mp
from pathlib import Path
import numpy as np,pandas as pd,pyarrow.parquet as pq
import pyarrow as pa
pa.set_cpu_count(1); pa.set_io_thread_count(1)
R=Path(__file__).resolve().parent.parent
os.chdir(R)
C=R.parent.parent
T=C/'public_backup/datasets/dmitriigluzdov__casmi26-pubchem-popularity-prior'
POOL=C/'public_backup/datasets/dmitriigluzdov__casmi26-attributed-v4g-reproduction-assets/casmi26-v2-pool/pool_meta.parquet'
TIER=T/'casmi26-pubchem-tier'
SMI=Path('/home/ri/Dev/CASMI/data/external/pubchem/CID-SMILES.gz')
LOT=C/'external/lotus/260413_frozen_metadata.csv.gz'
NPA=R.parent/'fr3to25/raw/NPAtlas_download.tsv'
W=R/'work'; O=R/'out'; D=R/'downloads'; NC=250_000_000; CH=250_000; SHARDS=64
os.environ['POP_RAW']=str(R/'raw')
from build_pop import strip_stereo,_canon_chunk
from build_annot import _h14,_np_bits,_table

def log(*a): print(time.strftime('%F %T'),*a,flush=True)
def save(p,obj): Path(p).write_text(json.dumps(obj,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else str(x)))
def mm(p,dtype,shape): return np.lib.format.open_memmap(p,mode='w+',dtype=dtype,shape=shape)
def hashed(x): return pd.util.hash_pandas_object(pd.Series(x),index=False).to_numpy()
def count_records(path,columns,name,dedup=False):
 dest=W/f'cid_{name}.npy'
 if dest.exists(): return
 arr=mm(str(dest)+'.part','uint32',(NC,)); n=0; previous=None
 for df in pd.read_csv(path,sep='\t',header=None,usecols=columns,dtype={0:'int64',1:'int64'} if len(columns)==2 else {0:'int64'},chunksize=2_000_000,quoting=3):
  if dedup:
   df=df.drop_duplicates()
   if previous is not None and tuple(df.iloc[0])==previous: df=df.iloc[1:]
   previous=tuple(df.iloc[-1])
  c=df.iloc[:,0].to_numpy(); assert c.max()<NC
  u,nc=np.unique(c,return_counts=True); arr[u]+=nc.astype('uint32'); n+=len(c)
  if n//20_000_000!=(n-len(c))//20_000_000: log(name,n)
 arr.flush(); del arr; Path(str(dest)+'.part').replace(dest); save(W/f'{name}_counts.json',dict(rows=n))

def counts():
 count_records(R/'raw/CID-SID.gz',[0,1],'sid',True)
 count_records(R/'raw/CID-Synonym-filtered.gz',[0],'synonyms')
 if (W/'cid_pmid.npy').exists(): return
 # PCLIDs are not PMIDs. Expand all PMIDs in metadata, then globally deduplicate CID,PMID pairs.
 parts=[]; multi=0
 for ch in pd.read_csv(D/'literature_linked_to_cid.tsv.gz',sep='\t',usecols=['pclid','pmids'],dtype=str,keep_default_na=False,chunksize=CH,quoting=3):
  ch=ch[ch.pmids!='']; ch['pmid']=ch.pmids.map(lambda s: re.findall(r'\d+',s)); multi+=int((ch.pmid.map(len)>1).sum())
  ch=ch[['pclid','pmid']].explode('pmid').dropna(); ch=ch.astype('int64'); parts.append(ch)
 meta=pd.concat(parts,ignore_index=True).drop_duplicates(); del parts
 log('literature metadata',len(meta),'multi PMID PCLIDs',multi)
 pairs=[]
 for ch in pd.read_csv(D/'cid_literature.tsv.gz',sep='\t',dtype='int64',chunksize=2_000_000):
  q=ch.merge(meta,on='pclid',how='inner')[['cid','pmid']]; pairs.append(q.to_numpy(dtype='uint64')); log('literature pairs',sum(len(x) for x in pairs))
 pairs=np.concatenate(pairs); del meta
 # np.unique axis uses bounded ~2 GB for the present 276 MB compressed link table.
 pairs=np.unique(pairs,axis=0); c,n=np.unique(pairs[:,0],return_counts=True)
 save(W/'literature_cid_range.json',dict(max_cid=int(c.max()),outside_dense_range_cids=int((c>=NC).sum()),outside_dense_range_pairs=int(n[c>=NC].sum()),dense_limit=NC)); np.savez(W/'literature_high_cids.npz',cid=c[c>=NC],count=n[c>=NC]); ar=mm(str(W/'cid_pmid.npy')+'.part','uint32',(NC,)); ok=c<NC; ar[c[ok]]=n[ok]; ar.flush(); del ar; Path(str(W/'cid_pmid.npy')+'.part').replace(W/'cid_pmid.npy')
 save(W/'pmid_adapter.json',dict(distinct_cid_pmid_pairs=len(pairs),cids=len(c),multi_pmid_pclids=multi,metadata='literature_linked_to_cid.tsv.gz',links='cid_literature.tsv.gz',rule='join on PCLID, expand PMIDs, discard metadata without PMID, globally deduplicate (CID,PMID)'))

def structures():
 dest=W/'structures'; dest.mkdir(exist_ok=True)
 with mp.get_context('spawn').Pool(int(os.environ.get('REBUILD_WORKERS','7'))) as p:
  for k,ch in enumerate(pd.read_csv(SMI,sep='\t',header=None,names=['cid','smi'],dtype={'cid':'int32','smi':str},quoting=3,na_filter=False,chunksize=CH)):
   fn=dest/f'{k:04d}.parquet'
   if fn.exists(): continue
   smis=ch.smi.tolist(); h1=hashed(strip_stereo(ch.smi)); can=[]
   for result in p.imap(_canon_chunk,[smis[i:i+1000] for i in range(0,len(smis),1000)],chunksize=1): can.extend(result)
   df=pd.DataFrame({'cid':ch.cid,'h1':h1,'h2':hashed(can)})
   df.to_parquet(str(fn)+'.part',index=False); Path(str(fn)+'.part').replace(fn); log('structure chunk',k,'through',int(ch.cid.iloc[-1]))

def official_keys():
 path=W/'cid_ik14.npy'
 if path.exists(): return
 a=mm(str(path)+'.part','S14',(NC,)); n=0
 for ch in pd.read_csv(D/'CID-InChI-Key.gz',sep='\t',header=None,usecols=[0,2],names=['cid','ik'],dtype={'cid':'int32','ik':str},quoting=3,na_filter=False,chunksize=CH):
  assert ch.cid.max()<NC; a[ch.cid.to_numpy()]=ch.ik.str[:14].to_numpy().astype('S14'); n+=len(ch)
  if n%5_000_000==0: log('official keys',n)
 a.flush(); del a; Path(str(path)+'.part').replace(path)

def pool_chem(block):
 from rdkit import Chem,RDLogger
 RDLogger.DisableLog('rdApp.*')
 return [Chem.MolToInchiKey(m)[:14] if (m:=Chem.MolFromSmiles(s)) is not None else '' for s in block]

def queries():
 dest=W/'queries'; dest.mkdir(exist_ok=True)
 # Keep the published tier order: fresh bins have extra rows and different offsets.
 # Both its strings and their canonicalizations are queried against freshly derived tables.
 off=np.load(TIER/'pc_off.npy',mmap_mode='r'); buf=np.load(TIER/'pc_smiles.npy',mmap_mode='r')
 with mp.get_context('spawn').Pool(int(os.environ.get('REBUILD_WORKERS','7'))) as p:
  for k,a in enumerate(range(0,len(off)-1,CH)):
   fn=dest/f'{k:04d}.parquet'
   if fn.exists(): continue
   b=min(len(off)-1,a+CH); o=off[a:b+1]; raw=bytes(buf[o[0]:o[-1]]); base=int(o[0]); smis=[raw[int(x)-base:int(y)-base].decode('ascii') for x,y in zip(o[:-1],o[1:])]
   can=[]
   for result in p.imap(_canon_chunk,[smis[i:i+1000] for i in range(0,len(smis),1000)],chunksize=1): can.extend(result)
   pd.DataFrame({'row':np.arange(a,b,dtype='int32'),'h1':hashed(smis),'h2':hashed(can)}).to_parquet(str(fn)+'.part',index=False)
   Path(str(fn)+'.part').replace(fn); log('tier query chunk',k,b)
 pm=pd.read_parquet(POOL)
 assert np.array_equal(pm.pid.to_numpy(),np.arange(len(pm)))
 if not (W/'pool_std.npy').exists():
  with mp.get_context('spawn').Pool(int(os.environ.get('REBUILD_WORKERS','7'))) as p: std=[x for b in p.imap(pool_chem,[pm.smiles.tolist()[i:i+1000] for i in range(0,len(pm),1000)]) for x in b]
  np.save(W/'pool_std.npy',np.asarray(std,'S14'))

def shard():
 root=W/'shards'; root.mkdir(exist_ok=True)
 for kind in ('h1','h2'):
  for k in range(SHARDS): (root/f'{kind}_{k:02d}').mkdir(exist_ok=True)
 for f in sorted((W/'structures').glob('*.parquet')):
  if (root/(f.stem+'.done')).exists(): continue
  df=pd.read_parquet(f)
  for kind in ('h1','h2'):
   sub=df[['cid',kind]].rename(columns={kind:'h'}); sh=sub.h.to_numpy()%SHARDS
   for k in range(SHARDS): sub.loc[sh==k].to_parquet(root/f'{kind}_{k:02d}'/f.name,index=False)
  (root/(f.stem+'.done')).touch()
  log('partition',f.stem)

def tables():
 sid=np.load(W/'cid_sid.npy',mmap_mode='r'); pm=np.load(W/'cid_pmid.npy',mmap_mode='r')
 root=W/'tables'; root.mkdir(exist_ok=True)
 for kind in ('h1','h2'):
  for k in range(SHARDS):
   path=root/f'{kind}_{k:02d}.parquet'
   if path.exists(): continue
   df=pd.read_parquet(W/'shards'/f'{kind}_{k:02d}'); c=df.cid.to_numpy()
   # Published representative-CID function; patents argument is substituted with PMIDs.
   h,rep,psum=_table(df.h.to_numpy(),c,sid,pm)
   df['sid']=sid[c]; ssum=df.groupby('h',sort=True).sid.sum().to_numpy()
   pd.DataFrame({'h':h,'cid':rep,'sid':ssum,'pmid':psum}).to_parquet(str(path)+'.part',index=False)
   Path(str(path)+'.part').replace(path); log('group table',kind,k,len(h)); del df,h,rep,psum,ssum

def map_tier():
 n=len(np.load(T/'pc_cid.npy',mmap_mode='r')); dest=W/'mapped'; dest.mkdir(exist_ok=True)
 # Each query chunk fits comfortably in memory; sorted global tables avoid 64 reads per query.
 # Load one shard at a time and fill indexed rows from all query chunks.
 for kind in ('h1','h2'):
  cp=dest/f'{kind}_cid.npy'; sp=dest/f'{kind}_sid.npy'; pp=dest/f'{kind}_pmid.npy'
  if (dest/f'{kind}.done').exists(): continue
  cid=mm(cp,'int32',(n,)); sid=mm(sp,'uint64',(n,)); pm=mm(pp,'uint64',(n,))
  qs=[pd.read_parquet(f,columns=['row',kind]) for f in sorted((W/'queries').glob('*.parquet'))]
  query=pd.concat(qs,ignore_index=True); del qs
  hv=query[kind].to_numpy(); rows=query.row.to_numpy(); shards=hv%SHARDS
  for k in range(SHARDS):
   df=pd.read_parquet(W/'tables'/f'{kind}_{k:02d}.parquet'); h=df.h.to_numpy(); ix=np.flatnonzero(shards==k); q=hv[ix]
   j=np.minimum(np.searchsorted(h,q),len(h)-1); ok=h[j]==q; ix=ix[ok]; j=j[ok]; r=rows[ix]
   cid[r]=df.cid.to_numpy()[j]; sid[r]=df.sid.to_numpy()[j]; pm[r]=df.pmid.to_numpy()[j]; log('map tier',kind,k,len(r))
  cid.flush();sid.flush();pm.flush();(dest/f'{kind}.done').touch();del query,hv,rows,shards,cid,sid,pm
 c1=np.load(dest/'h1_cid.npy',mmap_mode='r');c2=np.load(dest/'h2_cid.npy',mmap_mode='r')
 co=mm(W/'derived_pc_cid.npy','int32',(n,)); so=mm(O/'pc_lsid.npy','float16',(n,));po=mm(O/'pc_lpmid.npy','float16',(n,))
 ss=[np.load(dest/f'h{k}_sid.npy',mmap_mode='r') for k in (1,2)];pp=[np.load(dest/f'h{k}_pmid.npy',mmap_mode='r') for k in (1,2)]
 rep=dict(rows=n,string=0,canonical=0,unmatched=0)
 for a in range(0,n,CH):
  b=min(n,a+CH); ok=c1[a:b]>0; co[a:b]=np.where(ok,c1[a:b],c2[a:b]); popok=(ss[0][a:b]>0)|(c2[a:b]==0); so[a:b]=np.log1p(np.where(popok,ss[0][a:b],ss[1][a:b]).astype('float64')); po[a:b]=np.log1p(np.where(popok,pp[0][a:b],pp[1][a:b]).astype('float64'))
  rep['string']+=int(ok.sum());rep['canonical']+=int((~ok&(c2[a:b]>0)).sum());rep['unmatched']+=int((co[a:b]==0).sum())
 co.flush();so.flush();po.flush();save(W/'tier_matching.json',rep)

def map_pool():
 pm=pd.read_parquet(POOL); std=np.load(W/'pool_std.npy');stored=pm.key.to_numpy().astype('S14')
 want=np.unique(np.concatenate([_h14(std),_h14(stored)]));ik=np.load(W/'cid_ik14.npy',mmap_mode='r');sid=np.load(W/'cid_sid.npy',mmap_mode='r');pub=np.load(W/'cid_pmid.npy',mmap_mode='r')
 parts=[]
 for a in range(1,NC,1_000_000):
  h=_h14(ik[a:a+1_000_000]); j=np.minimum(np.searchsorted(want,h),len(want)-1);ok=(want[j]==h)&(ik[a:a+1_000_000]!=b'');c=np.flatnonzero(ok)+a
  if len(c): parts.append(pd.DataFrame({'h':h[ok],'cid':c.astype('int32')}))
  if a%20_000_000==1: log('pool matching CIDs',a)
 df=pd.concat(parts,ignore_index=True);c=df.cid.to_numpy();h,rep,p=_table(df.h.to_numpy(),c,sid,pub);df['sid']=sid[c];s=df.groupby('h',sort=True).sid.sum().to_numpy()
 cc=np.zeros(len(pm),'int32');sc=np.zeros(len(pm),'uint64');pc=np.zeros(len(pm),'uint64')
 for keys in (stored,std):
  q=_h14(keys);j=np.minimum(np.searchsorted(h,q),len(h)-1);ok=(h[j]==q)&(keys!=b'');cc[ok]=rep[j[ok]];sc[ok]=s[j[ok]];pc[ok]=p[j[ok]]
 np.save(W/'derived_pool_cid.npy',cc);np.save(O/'pool_lsid.npy',np.log1p(sc.astype('float64')).astype('float16'));np.save(O/'pool_lpmid.npy',np.log1p(pc.astype('float64')).astype('float16'))
 save(W/'pool_matching.json',dict(rows=len(pm),matched=int((cc>0).sum()),matched_variant_cids=len(df)))

def cid_check():
 report={}
 for prefix in ('pc','pool'):
  a=np.load(W/f'derived_{prefix}_cid.npy',mmap_mode='r');b=np.load(T/f'{prefix}_cid.npy',mmap_mode='r'); same=unmatched=new=0
  for i in range(0,len(a),CH):
   aa=a[i:i+CH];bb=b[i:i+CH];same+=int((aa==bb).sum());unmatched+=int((aa==0).sum());new+=int(((aa!=bb)&(aa>0)&(bb>0)).sum())
  report[prefix]=dict(rows=len(a),equal=same,exact_equal_fraction=same/len(a),unmatched=unmatched,changed_nonzero_representative=new,derived_from='public CID-SMILES/CID-SID and official CID-InChI-Key; published tier strings/pool meta define row identities; no target representative CID used to choose rebuilt CID')
 save(W/'representative_agreement.json',report);log('representative CID agreement',report)

if __name__=='__main__': globals()[sys.argv[1]]()
