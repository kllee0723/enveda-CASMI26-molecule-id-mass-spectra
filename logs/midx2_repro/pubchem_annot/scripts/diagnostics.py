from rebuild import *
from build_sources import GROUPS

def main():
 result={}
 for prefix in ('pc','pool'):
  bits=np.load(O/f'{prefix}_np.npy',mmap_mode='r');oldbits=np.load(T/f'{prefix}_np.npy',mmap_mode='r');r={'np_bits':{},'source_bits':{},'counts':{}}
  for bit,label in ((1,'coconut'),(2,'lotus'),(4,'npatlas')):
   adds=removes=0
   for a in range(0,len(bits),CH):
    x=(bits[a:a+CH]&bit)>0;y=(oldbits[a:a+CH]&bit)>0;adds+=int((x&~y).sum());removes+=int((~x&y).sum())
   r['np_bits'][label]=dict(added=adds,removed=removes)
  x=np.load(O/f'{prefix}_src_mask.npy',mmap_mode='r');y=np.load(T/f'{prefix}_src_mask.npy',mmap_mode='r')
  for label,bit in GROUPS.items():
   adds=removes=0
   for a in range(0,len(x),CH):
    aa=(x[a:a+CH]&bit)>0;bb=(y[a:a+CH]&bit)>0;adds+=int((aa&~bb).sum());removes+=int((~aa&bb).sum())
   r['source_bits'][label]=dict(added=adds,removed=removes)
  for name in ('lsid','lpmid','lsynonyms','lotus_refs'):
   x=np.load(O/f'{prefix}_{name}.npy',mmap_mode='r');y=np.load(T/f'{prefix}_{name}.npy',mmap_mode='r');up=down=0
   for a in range(0,len(x),CH):up+=int((x[a:a+CH]>y[a:a+CH]).sum());down+=int((x[a:a+CH]<y[a:a+CH]).sum())
   r['counts'][name]=dict(increased_rows=up,decreased_rows=down)
  if prefix=='pc':
   x=np.load(W/'base_pc_ik14.npy',mmap_mode='r');y=np.load(T/'pc_ik14.npy',mmap_mode='r');same=0;examples=[]
   for a in range(0,len(x),CH):
    eq=x[a:a+CH]==y[a:a+CH];same+=int(eq.sum())
    if len(examples)<20:examples.extend((np.flatnonzero(~eq)[:20-len(examples)]+a).tolist())
   r['base_cid_official_key_agreement']=dict(equal_rows=same,rows=len(x),fraction=same/len(x),example_changed_rows=examples)
  result[prefix]=r
 old=pd.read_csv(T/'SOURCE_GROUPS.csv');new=pd.read_csv(O/'SOURCE_GROUPS.csv');a=set(zip(old.source_name,old.group));b=set(zip(new.source_name,new.group));result['source_group_table']=dict(added=sorted(b-a),removed=sorted(a-b))
 csv=pd.read_csv(T/'pool_popularity.csv',keep_default_na=False);bits=np.load(T/'pool_np.npy')
 consistency={}
 for bit,label in ((1,'coconut'),(2,'lotus'),(4,'npatlas')):consistency['np_'+label]=int((csv['np_'+label].to_numpy()!=((bits&bit)>0)).sum())
 for col,name in (('log1p_substances','lsid'),('log1p_pubmed','lpmid')):consistency[col]=int((csv[col].to_numpy()!=np.round(np.load(T/f'pool_{name}.npy').astype('float64'),3)).sum())
 result['target_csv_vs_target_array_mismatches']=consistency
 save(O/'difference_diagnostics.json',result);log('difference diagnostics complete')
if __name__=='__main__':main()
