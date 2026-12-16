"""Apply documented LOTUS/NP and representative-CID synonym joins."""
from extend import *
from rebuild import _np_bits

def np_sources():
 L=pd.read_csv(LOT,usecols=['structure_inchikey','reference_doi'],low_memory=False).dropna(subset=['structure_inchikey'])
 L['ik14']=L.structure_inchikey.str[:14];refs=L.groupby('ik14').reference_doi.nunique()
 refs.index=pd.Index(refs.index.to_numpy().astype('S14'),dtype=object);assert refs.max()<=65535
 N=pd.read_csv(NPA,sep='\t',usecols=['compound_inchikey']).compound_inchikey.dropna().str[:14].to_numpy().astype('S14')
 pm=pd.read_parquet(POOL,columns=['src','key']);std=np.load(W/'pool_std.npy')
 # Published COCONUT membership is the COCONUT-derived pool, not a later full release.
 coco=set(std[pm.src.to_numpy()>=2]);coco.discard(b'')
 sets={1:coco,2:set(L.ik14.to_numpy().astype('S14')),4:set(N)}
 save(W/'np_sources.json',dict(coconut_pool_keys=len(coco),lotus_keys=len(sets[2]),npatlas_keys=len(sets[4]),max_lotus_refs=int(refs.max()),lotus_reference_rule='distinct non-null DOI cells per raw InChIKey14; packed DOI cells are not split',coconut_rule='published build_annot._np_sets: raw standard connectivity of pool rows src >= 2'))
 return sets,refs

def annotations():
 assert (W/'representative_agreement.json').exists(),'base CID verification must precede use'
 sets,refs=np_sources();ik=np.load(W/'cid_ik14.npy',mmap_mode='r');syn=np.load(W/'cid_synonyms.npy',mmap_mode='r')
 for prefix in ('pc','pool'):
  # Fixed historical representative CID, as explicitly required by published source/synonym builds.
  cid=np.load(T/f'{prefix}_cid.npy',mmap_mode='r');n=len(cid)
  so=mm(O/f'{prefix}_lsynonyms.npy','float16',(n,));no=mm(O/f'{prefix}_np.npy','uint8',(n,));ro=mm(O/f'{prefix}_lotus_refs.npy','uint16',(n,))
  ko=mm(W/f'base_{prefix}_ik14.npy','S14',(n,))
  pm=pd.read_parquet(POOL,columns=['src','key']) if prefix=='pool' else None
  for a in range(0,n,CH):
   b=min(a+CH,n);c=cid[a:b];keys=np.asarray(ik[c]);keys[c==0]=b'';ko[a:b]=keys
   so[a:b]=np.log1p(syn[c].astype('float64')).astype('float16')
   if prefix=='pc': bits=_np_bits(keys,sets); refkeys=keys
   else:
    std=np.load(W/'pool_std.npy',mmap_mode='r')[a:b];stored=pm.key.to_numpy()[a:b].astype('S14')
    bits=_np_bits(std,sets)|_np_bits(stored,{2:sets[2],4:sets[4]});bits|=(pm.src.to_numpy()[a:b]>=2).astype('uint8');refkeys=stored
   no[a:b]=bits;ro[a:b]=refs.reindex(refkeys,fill_value=0).to_numpy(dtype='uint16')
  for arr in (so,no,ro,ko):arr.flush()
  log('annotations complete',prefix,n)

if __name__=='__main__':globals()[sys.argv[1]]()
