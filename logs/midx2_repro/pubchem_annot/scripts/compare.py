"""Streaming full-array comparisons; never substitutes sampled metrics for full equality."""
from rebuild import *
import math
NAMES=['pc_'+s for s in ('lotus_refs','lpmid','lsid','lsynonyms','np','src_mask')]+['pool_'+s for s in ('lotus_refs','lpmid','lsid','np','src_mask')]+[p+'_'+s for p in ('delta_pc','growth_pc') for s in ('lotus_refs','lpmid','lsid','lsynonyms','mass','np','off','smiles','src_mask','src_observed')]
def compare_one(name):
 path=O/f'{name}.npy'
 if not path.exists():return dict(status='NOT REBUILT')
 a=np.load(path,mmap_mode='r');b=np.load(T/path.name,mmap_mode='r')
 rec=dict(rebuilt_shape=list(a.shape),target_shape=list(b.shape),rebuilt_dtype=str(a.dtype),target_dtype=str(b.dtype))
 if a.shape!=b.shape:return dict(rec,status='SHAPE MISMATCH',exact_equal_fraction=None)
 n=a.size;eq=0;sumx=sumy=sumxx=sumyy=sumxy=ad=maxad=0.;changed=0
 count=any(name.endswith('_'+s) for s in ('lotus_refs','lpmid','lsid','lsynonyms'))
 for k in range(0,n,1_000_000):
  aa=a[k:k+1_000_000];bb=b[k:k+1_000_000];eq+=int((aa==bb).sum())
  if count:
   x=aa.astype('float64');y=bb.astype('float64');diff=np.abs(x-y);ad+=float(diff.sum());maxad=max(maxad,float(diff.max(initial=0)))
   sumx+=float(x.sum());sumy+=float(y.sum());sumxx+=float(np.dot(x,x));sumyy+=float(np.dot(y,y));sumxy+=float(np.dot(x,y))
   if name.endswith('lotus_refs'):x=np.log1p(x);y=np.log1p(y)
   changed+=int((np.abs(x-y)>.1).sum())
 rec.update(exact_equal_fraction=eq/n if n else 1.,equal=eq,rows=n,status='EXACT' if eq==n and a.dtype==b.dtype else 'DIFFERENT')
 if count:
  den=(n*sumxx-sumx*sumx)*(n*sumyy-sumy*sumy)
  rec.update(mean_abs_diff=ad/n if n else 0,max_abs_diff=maxad,correlation=(n*sumxy-sumx*sumy)/math.sqrt(den) if den>0 else None,log1p_difference_gt_0_1_fraction=changed/n if n else 0,metric_scale='raw reference counts' if name.endswith('lotus_refs') else 'stored log1p counts')
 return rec

def main():
 results={}
 for name in NAMES:
  results[name+'.npy']=compare_one(name);log('comparison',name,results[name+'.npy']);save(O/'comparison.json',results)
 if (O/'pool_popularity.csv').exists():
  a=pd.read_csv(O/'pool_popularity.csv',keep_default_na=False);b=pd.read_csv(T/'pool_popularity.csv',keep_default_na=False);cols={}
  for c in b:
   if c not in a:cols[c]=dict(status='missing');continue
   x=a[c];y=b[c];equal=x.to_numpy()==y.to_numpy();r=dict(equal_fraction=float(equal.mean()))
   if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):r.update(mean_abs_diff=float(np.abs(x.to_numpy(dtype='float64')-y.to_numpy(dtype='float64')).mean()),correlation=float(x.corr(y)) if x.std()>0 and y.std()>0 else None)
   cols[c]=r
  save(O/'csv_comparison.json',dict(rows=len(a),target_rows=len(b),columns=cols,all_cells_equal_fraction=float(np.mean([r['equal_fraction'] for r in cols.values() if 'equal_fraction'in r]))))
if __name__=='__main__':main()
