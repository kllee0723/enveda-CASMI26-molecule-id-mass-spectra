"""Rebuild supplementary fixed cohorts from public structures, plus audit current gap selection."""
from annotations import *
from rebuild import strip_stereo, _h14, _np_bits
from rdkit import Chem, RDLogger
from rdkit.Chem.Descriptors import ExactMolWt
RDLogger.DisableLog('rdApp.*')

def supplement_inputs():
 # Target strings are row identities, never annotation values. Only actual public records enter the rebuild.
 wanted={}
 for prefix in ('delta_pc','growth_pc'):
  off=np.load(T/f'{prefix}_off.npy');buf=np.load(T/f'{prefix}_smiles.npy')
  smis=[bytes(buf[a:b]).decode('ascii') for a,b in zip(off[:-1],off[1:])]
  wanted[prefix]=set(smis)
 allwant=wanted['delta_pc']|wanted['growth_pc'];parts=[]
 for ch in pd.read_csv(SMI,sep='\t',header=None,names=['cid','smi'],dtype={'cid':'int32','smi':str},quoting=3,na_filter=False,chunksize=CH):
  flat=strip_stereo(ch.smi);ok=flat.isin(allwant)
  if ok.any():parts.append(pd.DataFrame({'cid':ch.cid[ok],'smiles':flat[ok]}))
 d=pd.concat(parts,ignore_index=True);d.to_parquet(W/'supplement_variants.parquet',index=False)
 for prefix,st in wanted.items():
  sub=d[d.smiles.isin(st)];gap=W/prefix;gap.mkdir(exist_ok=True)
  np.save(gap/'clean_missing_cids.npy',sub.cid.to_numpy(dtype='int64'))
  save(gap/'fixed_cohort.json',dict(target_rows=len(st),public_strings=int(sub.smiles.nunique()),public_cids=len(sub),missing_strings=sorted(st-set(sub.smiles)),scope='fixed published row-cohort identity; full historical cohort selection cannot be recovered from later snapshots'))
 log('public supplementary variants',len(d))

def supplements():
 import subprocess,shutil
 sets,refs=np_sources();syn=np.load(W/'cid_synonyms.npy',mmap_mode='r')
 for prefix in ('delta_pc','growth_pc'):
  built=W/prefix/'built'
  env=os.environ.copy();env.update(BUILD_MASS_MIN='150' if prefix=='growth_pc' else '157',BUILD_MASS_MAX='1250' if prefix=='growth_pc' else '1159')
  with open(R/'logs'/f'{prefix}_published_build.log','w') as logf:
   subprocess.run(['taskset','-c','12-19',sys.executable,str(R/'scripts/build_delta_adapted.py'),str(W/prefix),str(built)],env=env,stdout=logf,stderr=subprocess.STDOUT,check=True)
  G=pd.read_csv(built/'pubchem_tier_delta.csv');keys=G.ik14.to_numpy().astype('S14')
  for name in ('cid','ik14','mass','off','smiles','lsid','lpmid'):
   shutil.copyfile(built/f'pc_{name}.npy',O/f'{prefix}_{name}.npy')
  output=dict(lsynonyms=np.log1p(syn[G.cid.to_numpy()].astype('float64')).astype('float16'),np=_np_bits(keys,sets),lotus_refs=refs.reindex(keys,fill_value=0).to_numpy(dtype='uint32'),src_mask=np.zeros(len(G),'uint16'),src_observed=np.zeros(len(G),'uint8'))
  for name,ar in output.items():np.save(O/f'{prefix}_{name}.npy',ar)
  G.to_csv(O/f'{prefix}_rebuild.csv',index=False);log('supplement rebuilt',prefix,len(G))

if __name__=='__main__':globals()[sys.argv[1]]()
