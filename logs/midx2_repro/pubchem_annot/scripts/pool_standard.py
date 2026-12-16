from rebuild import *
if __name__=='__main__':
 pm=pd.read_parquet(POOL);assert np.array_equal(pm.pid.to_numpy(),np.arange(len(pm)))
 smis=pm.smiles.tolist();std=[]
 for a in range(0,len(smis),10000):
  std.extend(pool_chem(smis[a:a+10000]));log('pool standard keys',len(std))
 np.save(W/'pool_std.npy',np.asarray(std,'S14'))
