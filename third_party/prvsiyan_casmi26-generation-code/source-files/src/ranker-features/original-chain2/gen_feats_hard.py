"""Class-1 and Class-2 feature sets for the 569 obscure held-out structures, so the ranker
   trains on 3x more molecules than the 250 common natural products alone."""
import numpy as np, pickle, time, libsearch, engine2, fragscore
from multiprocessing import Pool as MPool
L=libsearch.Lib(); AMZ=np.ascontiguousarray(L.mz); AIN=np.ascontiguousarray(L.it)
import casmi_core as cc
pool=cc.Pool('.')
rows=pickle.load(open('data/val_hard.pkl','rb'))
FLOOR,TOPK,POWER,ENTW,MZTOL=0.002,256,1.0,True,0.01
npk=np.diff(L.off)

def rep_for(mask_out):
    best={}; ik=L.inchikey14
    for i in range(len(ik)):
        if mask_out[i]: continue
        k=ik[i]
        if k and np.isfinite(L.nm[i]) and (k not in best or npk[i]>npk[best[k]]): best[k]=i
    rep=np.array(sorted(best.values())); nm=L.nm[rep]; key=ik[rep]
    o=np.argsort(nm); return rep[o], key[o], nm[o]

# which source library each query came from (for the c1 simulation we drop that library)
from collections import defaultdict
bykey=defaultdict(list)
keyset={r['key'] for r in rows}
for i,k in enumerate(L.inchikey14):
    if k in keyset: bykey[k].append(i)

def frag_one(smi):
    try: return fragscore.fragment_masses(smi)
    except Exception: return np.zeros(0)

if __name__=='__main__':
    rep_all = rep_for(np.zeros(len(L.inchikey14),bool))
    # only ~10 distinct source libraries, so cache one representative set per library
    REP_BY_LIB = {}
    for lb in sorted(set(L.ingest_lib[np.isfinite(L.nm)])):
        REP_BY_LIB[lb] = rep_for(L.ingest_lib == lb)
        print('  rep set for', lb, len(REP_BY_LIB[lb][0]), flush=True)
    out={'c1':[], 'c2':[], 'frag':[], 'meta':[]}
    t0=time.time(); mp=MPool(10)
    for n,r in enumerate(rows):
        k=r['key']; cand=r['cand']; target=float(pool.mass[pool.k2i[k]])
        idxs=bykey[k]
        qlib=L.ingest_lib[idxs[0]]
        qidx=[i for i in idxs if L.ingest_lib[i]==qlib][:5]
        specs=[(AMZ[L.off[i]:L.off[i+1]], AIN[L.off[i]:L.off[i+1]]) for i in qidx]
        mode=float(np.mean([1.0 if L.ionization_mode[i]=='positive' else -1.0 for i in qidx]))
        nms=[L.nm[i] for i in qidx if np.isfinite(L.nm[i])]
        if not nms: continue
        target=float(np.median(nms))
        # fragment scores (library-independent)
        frags=mp.map(frag_one, [pool.smiles[c] for c in cand], chunksize=8)
        peaks=[]
        for mz,it in specs:
            m2,i2=engine2._clean(np.asarray(mz,np.float32),np.asarray(it,np.float32),FLOOR,TOPK,1.0,False)
            peaks.append((np.asarray(m2,float),np.asarray(i2,float)))
        fs=np.array([max((fragscore.explain_score(f,a,b,mode=mode) for a,b in peaks), default=0.0) for f in frags], np.float32)
        for mode_name, excl, rep3 in [('c1', (L.ingest_lib==qlib), REP_BY_LIB[qlib]), ('c2', (L.inchikey14==k), rep_all)]:
            rp,rk,rn = rep3
            lc=L.window(target, target*10.0/1e6); lc=lc[~excl[lc]]
            ls={}
            lo=np.searchsorted(rn,target-200.0,'left'); hi=np.searchsorted(rn,target+200.0,'right')
            ac=rp[lo:hi]; ck=rk[lo:hi]; shift=(target-rn[lo:hi]).astype(np.float32); an={}
            for mz,it in specs:
                qm,qp=engine2._clean(np.asarray(mz,np.float32),np.asarray(it,np.float32),FLOOR,TOPK,POWER,ENTW)
                if len(qm)==0: continue
                if len(lc):
                    sc=engine2.search(qm,qp,lc,L.off,AMZ,AIN,MZTOL,FLOOR,TOPK,POWER,ENTW,1)
                    for c,s in zip(lc,sc):
                        kk=L.inchikey14[c]
                        if s>ls.get(kk,-1.0): ls[kk]=float(s)
                if len(ac):
                    sc=engine2.search_shift(qm,qp,ac,L.off,AMZ,AIN,MZTOL,FLOOR,TOPK,POWER,ENTW,1,shift)
                    for c,kk,s in zip(ac,ck,sc):
                        if mode_name=='c2' and kk==k: continue
                        if s>an.get(kk,-1.0): an[kk]=float(s)
            out[mode_name].append((ls, sorted(an.items(), key=lambda x:-x[1])[:80]))
        out['frag'].append(fs); out['meta'].append(dict(key=k, cand=cand, truth=r['truth']))
        if n%50==0: print(' ',n,len(rows),'%.0fs'%(time.time()-t0), flush=True)
    pickle.dump(out, open('data/hard_feats.pkl','wb'), protocol=4)
    print('done', len(out['meta']), flush=True)
