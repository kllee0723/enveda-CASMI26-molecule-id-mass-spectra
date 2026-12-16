"""Harder Class-2 sim: 600 obscure held-out NP-like structures (not the common np-examples)."""
import numpy as np, pickle, time, libsearch, engine2, casmi_core as cc, rankfeat
from collections import defaultdict
from sklearn.ensemble import HistGradientBoostingClassifier
L=libsearch.Lib(); AMZ=np.ascontiguousarray(L.mz); AIN=np.ascontiguousarray(L.it)
pool=cc.Pool('.')
split=pickle.load(open('ds/split.pkl','rb'))
VAL=set(split['VAL']); FORCED=set(split['forced'])
keys=sorted(VAL-FORCED)
rng=np.random.default_rng(3)
keys=list(rng.choice(np.array(keys), 600, replace=False))
kset=set(keys)
bykey=defaultdict(list)
for i,k in enumerate(L.inchikey14):
    if k in kset: bykey[k].append(i)
FLOOR,TOPK,POWER,ENTW,MZTOL=0.002,256,1.0,True,0.01
npk=np.diff(L.off); best={}
for i in range(len(L.inchikey14)):
    k=L.inchikey14[i]
    if k and np.isfinite(L.nm[i]) and (k not in best or npk[i]>npk[best[k]]): best[k]=i
rep=np.array(sorted(best.values())); rnm=L.nm[rep]; rkey=L.inchikey14[rep]
o=np.argsort(rnm); rep,rnm,rkey=rep[o],rnm[o],rkey[o]
print('queries',len(keys),'rep',len(rep), flush=True)

rows=[]; t0=time.time()
for n,k in enumerate(keys):
    idxs=bykey[k]
    if len(idxs)>6: idxs=list(rng.choice(np.array(idxs),6,replace=False))
    nms=[L.nm[i] for i in idxs if np.isfinite(L.nm[i])]
    if not nms: continue
    target=float(np.median(nms))
    cand=pool.window(target, ppm=10.0)
    pi=pool.k2i.get(k,-1); tr=np.where(cand==pi)[0]
    if len(cand)==0 or len(tr)==0: rows.append(None); continue
    excl=(L.inchikey14==k)
    lc=L.window(target, target*10.0/1e6); lc=lc[~excl[lc]]
    ls={}
    lo=np.searchsorted(rnm,target-200.0,'left'); hi=np.searchsorted(rnm,target+200.0,'right')
    ac=rep[lo:hi]; ck=rkey[lo:hi]; shift=(target-rnm[lo:hi]).astype(np.float32); an={}
    for i in idxs:
        a,b=L.off[i],L.off[i+1]
        qm,qp=engine2._clean(AMZ[a:b],AIN[a:b],FLOOR,TOPK,POWER,ENTW)
        if len(qm)==0: continue
        if len(lc):
            sc=engine2.search(qm,qp,lc,L.off,AMZ,AIN,MZTOL,FLOOR,TOPK,POWER,ENTW,1)
            for c,s in zip(lc,sc):
                kk=L.inchikey14[c]
                if s>ls.get(kk,-1.0): ls[kk]=float(s)
        if len(ac):
            sc=engine2.search_shift(qm,qp,ac,L.off,AMZ,AIN,MZTOL,FLOOR,TOPK,POWER,ENTW,1,shift)
            for c,kk,s in zip(ac,ck,sc):
                if kk==k: continue
                if s>an.get(kk,-1.0): an[kk]=float(s)
    rows.append(dict(key=k,cand=cand,truth=int(tr[0]),ls=ls,
                     an=sorted(an.items(),key=lambda x:-x[1])[:80]))
    if n%50==0: print(' ',n,'%.0fs'%(time.time()-t0), flush=True)
rows=[r for r in rows if r]
pickle.dump(rows, open('data/val_hard.pkl','wb'), protocol=4)
print('collected',len(rows), flush=True)

z=np.load('up_rank/rank_train.npz')
m=HistGradientBoostingClassifier(max_depth=4,max_iter=220,learning_rate=0.07,min_samples_leaf=60,l2_regularization=1.0)
m.fit(z['X'],z['Y'],sample_weight=z['W'])
rr=[]; rr_an=[]
for r in rows:
    cfp=pool.fps(r['cand']); lv=np.array([r['ls'].get(pool.keys[c],0.0) for c in r['cand']],np.float32)
    ids=[];sims=[]
    for k,s in r['an'][:80]:
        pi=pool.k2i.get(k,-1)
        if pi>=0: ids.append(pi); sims.append(s)
    afp=pool.fps(np.array(ids)) if ids else None
    X=rankfeat.rank_features(cfp,lv,afp,np.array(sims,np.float32))
    s=m.predict_proba(X[:, :15] if X.shape[1]!=z['X'].shape[1] else X)[:,1]
    o=np.argsort(-s)[:25]; q=np.where(o==r['truth'])[0]
    rr.append(1.0/(q[0]+1) if len(q) else 0.0)
print('HARD class-2 (obscure held-out NP structures): MRR@25 = %.4f  n=%d'%(np.mean(rr), len(rr)))
nc=np.array([len(r['cand']) for r in rows]); print('candidates median %d mean %.0f'%(np.median(nc), nc.mean()))
