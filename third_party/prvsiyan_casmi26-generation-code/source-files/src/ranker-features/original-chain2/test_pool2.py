import numpy as np, pickle, casmi_core as cc, rankfeat
from sklearn.ensemble import HistGradientBoostingClassifier
class P2(cc.Pool):
    def __init__(s,d='.'):
        s.mass=np.load(f'{d}/pool2_mass.npy')
        m=pickle.load(open(f'{d}/pool2_meta.pkl','rb'))
        s.keys=m['keys']; s.smiles=m['smiles']; s.src=m['src']; s.npl=m['npl']; s.nbits=m['nbits']
        s._packed=np.load(f'{d}/pool2_fp.npy', mmap_mode='r')
        s.k2i={k:i for i,k in enumerate(s.keys)}
p1=cc.Pool('.'); p2=P2('.')
recs=pickle.load(open('data/c2_np_recs2.pkl','rb'))
F=pickle.load(open('data/feat_c2.pkl','rb'))
FS=pickle.load(open('data/c2_fragscores.pkl','rb'))
z=np.load('up_rank2/rank_train.npz'); NF=z['X'].shape[1]
m=HistGradientBoostingClassifier(max_depth=4,max_iter=220,learning_rate=0.07,min_samples_leaf=60,l2_regularization=1.0)
m.fit(z['X'],z['Y'],sample_weight=np.where(z['M']==0,0.42,0.58))

def run(pool, use_frag=True):
    rr=[]; nc=[]
    for i,r in enumerate(recs):
        ls,an=F[i]
        cand=pool.window(r['target'], ppm=10.0)
        pi=pool.k2i.get(r['key'],-1); tr=np.where(cand==pi)[0]
        if len(cand)==0 or len(tr)==0: rr.append(0.0); nc.append(len(cand)); continue
        truth=int(tr[0])
        cfp=pool.fps(cand); lv=np.array([ls.get(pool.keys[c],0.0) for c in cand],np.float32)
        ids=[];sims=[]
        for k,s in an[:80]:
            j=pool.k2i.get(k,-1)
            if j>=0: ids.append(j); sims.append(s)
        afp=pool.fps(np.array(ids)) if ids else None
        # frag scores were computed for pool-1 candidate order; map by key
        fr=None
        if use_frag:
            fmap={p1.keys[c]:FS[i][j] for j,c in enumerate(r['cand'])}
            fr=np.array([fmap.get(pool.keys[c],0.0) for c in cand],np.float32)
        X=rankfeat.rank_features(cfp,lv,afp,np.array(sims,np.float32),None,fr)[:,:NF]
        s=m.predict_proba(X)[:,1]; o=np.argsort(-s)[:25]; q=np.where(o==truth)[0]
        rr.append(1.0/(q[0]+1) if len(q) else 0.0); nc.append(len(cand))
    return float(np.mean(rr)), int(np.median(nc))
a=run(p1); b=run(p2)
print('pool  (712k, COCONUT+train)          : c2 MRR=%.4f  median cands=%d'%a)
print('pool2 (774k, +ChEBI/LIPIDMAPS)       : c2 MRR=%.4f  median cands=%d  (dilution cost %.4f)'%(b[0],b[1],a[0]-b[0]))
