"""Unified scorer: library similarity + analog propagation (+ optional fingerprint model)."""
import numpy as np, engine2

FLOOR,TOPK,POWER,ENTW,MZTOL = 0.002,256,1.0,True,0.01

def clean(mz,it):
    return engine2._clean(np.asarray(mz,np.float32), np.asarray(it,np.float32), FLOOR,TOPK,POWER,ENTW)

def build_rep(L):
    """One representative (richest) library spectrum per structure, sorted by neutral mass."""
    npk=np.diff(L.off); best={}
    ik=L.inchikey14
    for i in range(len(ik)):
        k=ik[i]
        if k and (k not in best or npk[i]>npk[best[k]]): best[k]=i
    rep=np.array(sorted(best.values()))
    nm=L.nm[rep]; ok=np.isfinite(nm)
    rep=rep[ok]; nm=nm[ok]; key=ik[rep]
    o=np.argsort(nm)
    return rep[o], key[o], nm[o]

def lib_sim(L, AMZ, AIN, specs, target, ppm=10.0, exclude_key=None):
    tol=target*ppm/1e6
    cand=L.window(target, tol)
    if len(cand)==0: return {}
    agg={}
    for mz,it in specs:
        qm,qp=clean(mz,it)
        if len(qm)==0: continue
        sc=engine2.search(qm,qp,cand,L.off,AMZ,AIN,MZTOL,FLOOR,TOPK,POWER,ENTW,1)
        for c,s in zip(cand,sc):
            k=L.inchikey14[c]
            if exclude_key and k==exclude_key: continue
            if s>agg.get(k,-1.0): agg[k]=float(s)
    return agg

def analog_sim(L, AMZ, AIN, specs, target, rep, rep_key, rep_nm, window=200.0, exclude_key=None):
    lo=np.searchsorted(rep_nm, target-window,'left'); hi=np.searchsorted(rep_nm, target+window,'right')
    cand=rep[lo:hi]
    if len(cand)==0: return {}
    shift=(target-rep_nm[lo:hi]).astype(np.float32)
    ckey=rep_key[lo:hi]; agg={}
    for mz,it in specs:
        qm,qp=clean(mz,it)
        if len(qm)==0: continue
        sc=engine2.search_shift(qm,qp,cand,L.off,AMZ,AIN,MZTOL,FLOOR,TOPK,POWER,ENTW,1,shift)
        for c,k,s in zip(cand,ckey,sc):
            if exclude_key and k==exclude_key: continue
            if s>agg.get(k,-1.0): agg[k]=float(s)
    return agg

def analog_propagate(pool, cand_idx, analogs, n_analog=40, power=1.0):
    """score(c) = max_a sim(a)^power * Tanimoto(fp_c, fp_a)"""
    if len(cand_idx)==0: return np.zeros(0,np.float32)
    top=sorted(analogs.items(), key=lambda x:-x[1])[:n_analog]
    cf=pool.fps(cand_idx).astype(np.float32)
    cs=cf.sum(1)
    out=np.zeros(len(cand_idx),np.float32)
    ids=[]; sims=[]
    for k,s in top:
        pi=pool.k2i.get(k,-1)
        if pi>=0: ids.append(pi); sims.append(s)
    if not ids: return out
    af=pool.fps(np.array(ids)).astype(np.float32)          # (A, nbits)
    asum=af.sum(1)
    inter = cf @ af.T                                       # (C, A)
    tan = inter/(cs[:,None]+asum[None,:]-inter+1e-9)
    w = np.array(sims,np.float32)**power
    return (tan*w[None,:]).max(1)
