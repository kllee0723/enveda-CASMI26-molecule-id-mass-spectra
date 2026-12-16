"""Cache library + analog similarity features under a proper exclusion mask.
   c1 : structure findable only via OTHER libraries (drop enveda-np-examples rows)
   c2 : structure absent from every library (drop all rows with that inchikey14)"""
import numpy as np, pickle, time, sys, libsearch, engine2, unified
L=libsearch.Lib(); AMZ=np.ascontiguousarray(L.mz); AIN=np.ascontiguousarray(L.it)
recs=pickle.load(open('data/c2_np_recs.pkl','rb'))
is_np=(L.ingest_lib=='enveda-np-examples')
FLOOR,TOPK,POWER,ENTW,MZTOL=0.002,256,1.0,True,0.01

def rep_for(mask_out):
    """representative spectra, skipping excluded rows"""
    npk=np.diff(L.off); best={}
    ik=L.inchikey14
    for i in range(len(ik)):
        if mask_out[i]: continue
        k=ik[i]
        if k and (k not in best or npk[i]>npk[best[k]]): best[k]=i
    rep=np.array(sorted(best.values())); nm=L.nm[rep]; ok=np.isfinite(nm)
    rep,nm=rep[ok],nm[ok]; key=ik[rep]; o=np.argsort(nm)
    return rep[o], key[o], nm[o]

def feats(mode):
    out=[]; t0=time.time()
    rep_c1 = rep_for(is_np) if mode=='c1' else None
    rep_all = rep_for(np.zeros(len(L.inchikey14),bool)) if mode=='c2' else None
    for n,r in enumerate(recs):
        # c2: dropping the structure's own rows only ever removes its OWN representative,
        # so one global rep set + a key filter on the results is exactly equivalent.
        excl_idx = is_np if mode=='c1' else (L.inchikey14 == r['key'])
        rep,rk,rn = rep_c1 if mode=='c1' else rep_all
        target=r['target']
        # library similarity in tight window
        cand=L.window(target, target*10.0/1e6); cand=cand[~excl_idx[cand]]
        ls={}
        for mz,it in r['spec']:
            qm,qp=engine2._clean(np.asarray(mz,np.float32),np.asarray(it,np.float32),FLOOR,TOPK,POWER,ENTW)
            if len(qm)==0 or len(cand)==0: continue
            sc=engine2.search(qm,qp,cand,L.off,AMZ,AIN,MZTOL,FLOOR,TOPK,POWER,ENTW,1)
            for c,s in zip(cand,sc):
                k=L.inchikey14[c]
                if s>ls.get(k,-1.0): ls[k]=float(s)
        # analog similarity in wide window
        lo=np.searchsorted(rn,target-200.0,'left'); hi=np.searchsorted(rn,target+200.0,'right')
        ac=rep[lo:hi]; ck=rk[lo:hi]; an={}
        if len(ac):
            shift=(target-rn[lo:hi]).astype(np.float32)
            for mz,it in r['spec']:
                qm,qp=engine2._clean(np.asarray(mz,np.float32),np.asarray(it,np.float32),FLOOR,TOPK,POWER,ENTW)
                if len(qm)==0: continue
                sc=engine2.search_shift(qm,qp,ac,L.off,AMZ,AIN,MZTOL,FLOOR,TOPK,POWER,ENTW,1,shift)
                for c,k,s in zip(ac,ck,sc):
                    if s>an.get(k,-1.0): an[k]=float(s)
        out.append((ls, sorted(an.items(), key=lambda x:-x[1])[:120]))
        if n%50==0: print(' ',mode,n,'%.0fs'%(time.time()-t0), flush=True)
    return out

for mode in sys.argv[1:]:
    pickle.dump(feats(mode), open(f'data/feat2_{mode}.pkl','wb'), protocol=4)
    print('done', mode, flush=True)
