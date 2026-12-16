"""Additional bounded stages; see REPORT.md for changes from the published code."""
from rebuild import *
from rebuild import _canon_chunk, _h14, _np_bits, _table
import pyarrow as pa
pa.set_cpu_count(1); pa.set_io_thread_count(1)

def queries_bins():
 # Reuse canonicalization only for identical stereo-stripped input strings.
 # Every target (mass, flat string) is checked against the independently built public bins.
 path=W/'cid_h2.npy'
 if not path.exists():
  ar=mm(str(path)+'.part','uint64',(NC,))
  for f in sorted((W/'structures').glob('*.parquet')):
   d=pd.read_parquet(f); ar[d.cid.to_numpy()]=d.h2.to_numpy()
  ar.flush();del ar;Path(str(path)+'.part').replace(path)
 ar=np.load(path,mmap_mode='r')
 # Published _canon_chunk returns '!'+original_string on parse failure.
 # For invalid stereo-bearing source strings this cannot be reused for a flat query.
 badpath=W/'invalid_stereo_source_cids.npy'
 if not badpath.exists():
  bad=[]
  for ch in pd.read_csv(SMI,sep='\t',header=None,names=['cid','smi'],dtype={'cid':'int32','smi':str},quoting=3,na_filter=False,chunksize=CH):
   sub=ch[ch.smi.str.contains(r'[@/\\]',regex=True)]
   h=hashed('!'+sub.smi);c=sub.cid.to_numpy();bad.extend(c[ar[c]==h].tolist())
  np.save(badpath,np.asarray(sorted(bad),'int32'));log('invalid stereo source strings excluded from canonical reuse',len(bad))
 bad=np.load(badpath)
 mass=np.load(TIER/'pc_mass.npy',mmap_mode='r');off=np.load(TIER/'pc_off.npy',mmap_mode='r');buf=np.load(TIER/'pc_smiles.npy',mmap_mode='r')
 dest=W/'queries';dest.mkdir(exist_ok=True);edges=np.linspace(150.,1250.,65);stats=[]
 for f in sorted((R.parent/'pubchem_tier/build/bins').glob('*.parquet')):
  k=int(f.stem[1:])
  fn=dest/f'{k:04d}.parquet'; meta=dest/f'{k:04d}.json'
  if fn.exists() and meta.exists(): stats.append(json.loads(meta.read_text()));continue
  d=pd.read_parquet(f);d['h']=hashed(d.flat);d['h2']=ar[d.cid.to_numpy()]
  assert (d.h2!=0).all()
  if len(bad):
   j=np.minimum(np.searchsorted(bad,d.cid.to_numpy()),len(bad)-1);d.loc[bad[j]==d.cid.to_numpy(),'h2']=np.uint64(0)
  lookup=d[['h','h2']].drop_duplicates('h').set_index('h').h2
  a=int(np.searchsorted(mass,edges[k]));b=int(np.searchsorted(mass,edges[k+1],side='right' if k==63 else 'left'))
  chunks=[];found=0;fallback=0;checked=0
  pairs=pd.MultiIndex.from_frame(d[['mass','h']].drop_duplicates())
  for start in range(a,b,CH):
   stop=min(start+CH,b);o=off[start:stop+1];base=int(o[0]);raw=bytes(buf[o[0]:o[-1]]);smis=[raw[int(x)-base:int(y)-base].decode('ascii') for x,y in zip(o[:-1],o[1:])]
   h=hashed(smis);j=lookup.index.get_indexer(h);ok=j>=0;h2=np.zeros(len(h),'uint64');h2[ok]=lookup.to_numpy()[j[ok]];ok&=h2!=0
   miss=np.flatnonzero(~ok)
   if len(miss): h2[miss]=hashed(_canon_chunk([smis[i] for i in miss]))
   # Check the optimization itself on a deterministic sample per bin.
   ix=np.arange(0,len(smis),max(1,len(smis)//160))
   expected=hashed(_canon_chunk([smis[i] for i in ix]));assert np.array_equal(expected,h2[ix]),'canonical reuse validation failed'
   checked+=len(ix);fallback+=len(miss)
   found+=int(pd.MultiIndex.from_arrays([mass[start:stop],h]).isin(pairs).sum())
   chunks.append(pd.DataFrame({'row':np.arange(start,stop,dtype='int32'),'h1':h,'h2':h2}))
  pd.concat(chunks,ignore_index=True).to_parquet(str(fn)+'.part',index=False);Path(str(fn)+'.part').replace(fn)
  s=dict(bin=k,rows=b-a,public_mass_flat_matches=found,canonicalized_missing=fallback,canonical_reuse_checks=checked)
  save(meta,s);stats.append(s);log('public tier bin alignment',s)
 assert sum(s['rows'] for s in stats)==len(mass),'public-bin query ranges must cover every target row'
 save(W/'tier_public_derivation.json',dict(bins=stats,rows=sum(s['rows'] for s in stats),public_mass_flat_matches=sum(s['public_mass_flat_matches'] for s in stats),canonical_reuse_checks=sum(s['canonical_reuse_checks'] for s in stats)))
 pm=pd.read_parquet(POOL);assert np.array_equal(pm.pid.to_numpy(),np.arange(len(pm)))
 if not (W/'pool_std.npy').exists():
  with mp.get_context('spawn').Pool(7) as p:
   smis=pm.smiles.tolist();std=[x for b in p.imap(pool_chem,[smis[i:i+1000] for i in range(0,len(smis),1000)]) for x in b]
  np.save(W/'pool_std.npy',np.asarray(std,'S14'))

if __name__=='__main__':globals()[sys.argv[1]]()
