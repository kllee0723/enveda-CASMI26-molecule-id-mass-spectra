import numpy as np, pickle, time, casmi_core as cc, rankfeat, fragscore, engine2
from multiprocessing import Pool as MPool
pool=cc.Pool('.'); recs=pickle.load(open('data/c2_np_recs2.pkl','rb'))
F=pickle.load(open('data/feat_c2.pkl','rb'))

def frag_for(smi):
    try: return fragscore.fragment_masses(smi)
    except Exception: return np.zeros(0)

if __name__=='__main__':
    t0=time.time(); mp=MPool(10); FS=[]
    for i,r in enumerate(recs):
        cand=r['cand']
        smis=[pool.smiles[c] for c in cand]
        frags=mp.map(frag_for, smis, chunksize=8)
        # merge all the molecule's spectra into one peak list
        allmz=[]; allit=[]
        for (mz,it),md in zip(r['spec'], r['mode']):
            m2,i2=engine2._clean(np.asarray(mz,np.float32),np.asarray(it,np.float32),0.002,256,1.0,False)
            allmz.append(np.asarray(m2,float)); allit.append(np.asarray(i2,float))
        md=float(np.mean(r['mode']))
        sc=np.zeros(len(cand))
        for f,j in zip(frags, range(len(cand))):
            s=0.0
            for m2,i2 in zip(allmz,allit):
                s=max(s, fragscore.explain_score(f, m2, i2, mode=md))
            sc[j]=s
        FS.append(sc)
        if i%25==0: print(' ',i,'%.0fs'%(time.time()-t0), flush=True)
    pickle.dump(FS, open('data/c2_fragscores.pkl','wb'), protocol=4)

    def mrr(scorefn):
        rr=[]
        for i,r in enumerate(recs):
            s=scorefn(i,r)
            o=np.argsort(-s)[:25]; q=np.where(o==r['truth'])[0]
            rr.append(1.0/(q[0]+1) if len(q) else 0.0)
        return float(np.mean(rr))
    def analog(i,r,p=3.0):
        ls,an=F[i]; ids=[];sims=[]
        for k,s in an[:80]:
            pi=pool.k2i.get(k,-1)
            if pi>=0: ids.append(pi); sims.append(s)
        if not ids: return np.zeros(len(r['cand']))
        cf=pool.fps(r['cand']).astype(np.float32); cs=cf.sum(1)
        af=pool.fps(np.array(ids)).astype(np.float32); asum=af.sum(1)
        inter=cf@af.T; tan=inter/(cs[:,None]+asum[None,:]-inter+1e-9)
        w=np.clip(np.array(sims,np.float32),0,None)**p
        return (tan*w[None,:]).max(1)
    print()
    print('fragment-explain alone : %.4f'%mrr(lambda i,r: FS[i]))
    print('analog alone           : %.4f'%mrr(lambda i,r: analog(i,r)))
    for a in [0.2,0.4,0.6,0.8]:
        print('analog + %.1f*frag      : %.4f'%(a, mrr(lambda i,r,a=a: analog(i,r)+a*FS[i])))
    # correlation between the two channels on the truth
    ta=np.array([analog(i,r)[r['truth']] for i,r in enumerate(recs)])
    tf=np.array([FS[i][r['truth']] for i,r in enumerate(recs)])
    print('corr(analog, frag) on truths: %.3f'%np.corrcoef(ta,tf)[0,1])
