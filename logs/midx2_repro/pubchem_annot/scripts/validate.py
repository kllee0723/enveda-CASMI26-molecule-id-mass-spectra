"""Independent dictionary aggregation checks on stratified sampled tier queries."""
from rebuild import *
def main():
 rng=np.random.default_rng(20261212);n=len(np.load(O/'pc_cid.npy',mmap_mode='r'));rows=set(rng.choice(n,2000,replace=False).tolist())
 # Explicitly include canonical-only matches as well as random tier rows.
 c1=np.load(W/'mapped/h1_cid.npy',mmap_mode='r');c2=np.load(W/'mapped/h2_cid.npy',mmap_mode='r')
 extra=[]
 for a in range(0,n,CH):
  ix=np.flatnonzero((c1[a:a+CH]==0)&(c2[a:a+CH]>0))
  if len(ix):extra.extend((ix[:3]+a).tolist())
 rows.update(extra[:500]);q=[]
 for f in sorted((W/'queries').glob('*.parquet')):
  d=pd.read_parquet(f);q.append(d[d.row.isin(rows)])
 q=pd.concat(q,ignore_index=True).sort_values('row');want={k:set(q[k].to_numpy().tolist()) for k in ('h1','h2')};agg={k:{} for k in want}
 sid=np.load(W/'cid_sid.npy',mmap_mode='r');pmid=np.load(W/'cid_pmid.npy',mmap_mode='r')
 for f in sorted((W/'structures').glob('*.parquet')):
  d=pd.read_parquet(f)
  for kind in want:
   sub=d[d[kind].isin(want[kind])]
   for cid,h in zip(sub.cid,sub[kind]):
    s=int(sid[cid]);p=int(pmid[cid]);best,ss,pp,bests=agg[kind].get(h,(0,0,0,-1))
    if s>bests or (s==bests and cid<best):best,bests=cid,s
    agg[kind][h]=(best,ss+s,pp+p,bests)
 errors=[]
 out=[np.load(W/'derived_pc_cid.npy',mmap_mode='r')]+[np.load(O/f'pc_{k}.npy',mmap_mode='r') for k in ('lsid','lpmid')]
 for row,h1,h2 in q.itertuples(index=False,name=None):
  a=agg['h1'].get(h1,(0,0,0,-1));b=agg['h2'].get(h2,(0,0,0,-1));rep=a[0] or b[0];pop=b if a[1]==0 and b[0]>0 else a
  expected=(rep,np.float16(np.log1p(float(pop[1]))),np.float16(np.log1p(float(pop[2]))));actual=tuple(ar[row].item() for ar in out)
  if expected!=actual:errors.append(dict(row=int(row),expected=expected,actual=actual))
 save(W/'validation.json',dict(sampled_tier_rows=len(q),canonical_only_rows_added=len(set(extra[:500])),independent_dictionary_aggregation_mismatches=len(errors),examples=errors[:10]))
 assert not errors,errors[:3]
 for prefix in ('delta_pc','growth_pc'):
  off=np.load(O/f'{prefix}_off.npy');buf=np.load(O/f'{prefix}_smiles.npy');mass=np.load(O/f'{prefix}_mass.npy');assert off[0]==0 and off[-1]==len(buf) and len(off)==len(mass)+1;assert np.all(off[1:]>=off[:-1]) and np.all(mass[1:]>=mass[:-1]);assert not np.load(O/f'{prefix}_src_observed.npy').any()
 log('independent validation passed',len(q))
if __name__=='__main__':main()
