"""Audit fixed supplemental cohorts against the published clean-gap rule on current public bins.
Does not assert recovery of the historical September/October release split.
"""
from rebuild import *
from rebuild import _h14
import pubchem_gap
from rdkit import Chem,RDLogger
from rdkit.Chem.Descriptors import ExactMolWt
RDLogger.DisableLog('rdApp.*')

def main():
 assert (W/'representative_agreement.json').exists()
 ik=np.load(W/'cid_ik14.npy',mmap_mode='r')
 path=W/'tier_key_hashes.npy'
 if not path.exists():
  cid=np.load(T/'pc_cid.npy',mmap_mode='r');h=mm(str(path)+'.part','uint64',cid.shape)
  for a in range(0,len(cid),CH):h[a:a+CH]=_h14(ik[cid[a:a+CH]])
  h.sort();h.flush();del h;Path(str(path)+'.part').replace(path)
 h=np.load(path,mmap_mode='r');parts=[];stats=[]
 forbidden=sum(pubchem_gap.BIT[k] for k in ('iso','charged','dot','other_el','no_C'))
 for f in sorted((R.parent/'pubchem_tier/build/bins').glob('*.parquet')):
  dest=W/'current_gap'/f.name;dest.parent.mkdir(exist_ok=True)
  if dest.exists():parts.append(pd.read_parquet(dest));continue
  d=pd.read_parquet(f);keys=ik[d.cid.to_numpy()];q=_h14(keys);j=np.minimum(np.searchsorted(h,q),len(h)-1);sel=(h[j]!=q)&(keys!=b'')
  d=d.loc[sel].copy();d['ik14']=keys[sel].astype('U14');flags=np.array([pubchem_gap.parse(s) for s in d.flat],dtype='int64');d=d.loc[(flags&forbidden)==0].copy()
  mass=[]
  for s in d.flat:
   m=Chem.MolFromSmiles(s);mass.append(ExactMolWt(m) if m is not None else np.nan)
  d['rdkit_mass']=mass;d=d[d.rdkit_mass.between(150.,1250.)];d.to_parquet(dest,index=False);parts.append(d);log('current clean gap',f.name,len(d))
 d=pd.concat(parts,ignore_index=True);d.to_parquet(O/'current_clean_gap.parquet',index=False)
 report=dict(public_candidate_cids=len(d),public_connectivity_blocks=int(d.ik14.nunique()),selection='Public tier-rebuild mass bins; absent from current official keys of verified historical representative CIDs; original pubchem_gap.parse chemical filters and growth-manifest RDKit mass 150..1250 (delta restricted to 157..1159). Historical null tier-key repairs and historical snapshot split are not independently recovered.',cohorts={})
 for prefix in ('delta_pc','growth_pc'):
  target=np.load(T/f'{prefix}_ik14.npy').astype('U14');reb=np.load(O/f'{prefix}_ik14.npy').astype('U14')
  eligible=d[d.rdkit_mass.between(157.,1159.)] if prefix=='delta_pc' else d
  report['cohorts'][prefix]=dict(target_rows=len(target),target_keys_in_current_clean_gap=int(np.isin(target,eligible.ik14).sum()),rebuilt_keys_in_current_clean_gap=int(np.isin(reb,eligible.ik14).sum()))
 save(W/'current_gap_audit.json',report)
if __name__=='__main__':main()
