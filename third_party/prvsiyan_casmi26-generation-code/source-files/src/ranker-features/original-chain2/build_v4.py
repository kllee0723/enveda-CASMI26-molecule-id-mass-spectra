"""Once fp_model.pt exists: compute model evidence for the validation sets, refit the ranker,
   report c1/c2, and write the artefacts the v4 notebook needs."""
import numpy as np, pickle, sys, os, time, casmi_core as cc, rankfeat, score_model
from sklearn.ensemble import HistGradientBoostingClassifier

CKPT = sys.argv[1] if len(sys.argv)>1 else 'fp_model.pt'
pool=cc.Pool('.')
recs=pickle.load(open('data/c2_np_recs2.pkl','rb'))
F={'c1':pickle.load(open('data/feat2_c1.pkl','rb')),'c2':pickle.load(open('data/feat_c2.pkl','rb'))}
sc=score_model.Scorer(CKPT)
print('model step', sc.step, 'nbits', sc.nbits, 'device', sc.dev, flush=True)

t0=time.time(); LOG=[]
for i,r in enumerate(recs):
    specs=[dict(mz=mz, it=it, prec=p, adduct=a, instrument=ins, ce=c, mode=m)
           for (mz,it),p,a,ins,c,m in zip(r['spec'], r['prec'], r['adduct'], r['instr'], r['ce'], r['mode'])]
    LOG.append(sc.logits(specs))
    if i%50==0: print(' logits',i,'%.0fs'%(time.time()-t0), flush=True)
LOG=np.stack(LOG); np.save('data/val_model_logits.npy', LOG)
print('logits', LOG.shape, flush=True)

def build(mode, use_model):
    Xs=[];Ys=[];Gs=[]
    for i,r in enumerate(recs):
        ls,an=F[mode][i]; cand=r['cand']; cfp=pool.fps(cand)
        lv=np.array([ls.get(pool.keys[c],0.0) for c in cand],np.float32)
        ids=[];sims=[]
        for k,s in an[:rankfeat.N_ANALOG]:
            pi=pool.k2i.get(k,-1)
            if pi>=0: ids.append(pi); sims.append(s)
        afp=pool.fps(np.array(ids)) if ids else None
        X=rankfeat.rank_features(cfp, lv, afp, np.array(sims,np.float32),
                                 LOG[i] if use_model else None)
        y=np.zeros(len(cand))
        if r['truth']>=0: y[r['truth']]=1
        Xs.append(X); Ys.append(y); Gs.append(np.full(len(cand),i))
    return np.vstack(Xs), np.concatenate(Ys), np.concatenate(Gs)

F1=0.16; folds=np.arange(len(recs))%5
A_LB, B_LB = 0.162, 0.22   # leaderboard-derived value of a Class-1 vs Class-2 molecule
def cv(use_model, w1=None):
    A=build('c1',use_model); B=build('c2',use_model)
    X=np.vstack([A[0],B[0]]); Y=np.concatenate([A[1],B[1]])
    ww = F1 if w1 is None else w1
    W=np.concatenate([np.full(len(A[1]),ww), np.full(len(B[1]),1-ww)])
    G=np.concatenate([A[2],B[2]])
    c1=[];c2=[]
    for f in range(5):
        tr=(folds[G.astype(int)]!=f)
        m=HistGradientBoostingClassifier(max_depth=4,max_iter=220,learning_rate=0.07,
                                         min_samples_leaf=60,l2_regularization=1.0)
        m.fit(X[tr],Y[tr],sample_weight=W[tr])
        for (Xm,_,Gm),acc in [(A,c1),(B,c2)]:
            for i in range(len(recs)):
                if folds[i]!=f: continue
                sel=Gm==i
                s=m.predict_proba(Xm[sel])[:,1]
                o=np.argsort(-s)[:25]; q=np.where(o==recs[i]['truth'])[0]
                acc.append(1.0/(q[0]+1) if len(q) else 0.0)
    return float(np.mean(c1)), float(np.mean(c2)), (X,Y,W,G)

# model-only sanity: pure f.z ranking
pure=[]
for i,r in enumerate(recs):
    raw=pool.fps(r['cand']).astype(np.float32)@LOG[i]
    o=np.argsort(-raw)[:25]; q=np.where(o==r['truth'])[0]
    pure.append(1.0/(q[0]+1) if len(q) else 0.0)
print('MODEL ALONE (f.z) on class-2 candidate sets: MRR@25 = %.4f'%np.mean(pure), flush=True)

a1,a2,_ = cv(False, 0.42); print('ranker WITHOUT model (w1=0.42): c1=%.4f c2=%.4f  predLB=%.4f'%(a1,a2,A_LB*a1+B_LB*a2), flush=True)
print('\n%6s %8s %8s %10s'%('w1','c1','c2','predLB'))
best=None
for w1 in [0.16,0.30,0.42,0.55,0.70]:
    c1,c2,D = cv(True, w1); pred=A_LB*c1+B_LB*c2
    print('%6.2f %8.4f %8.4f %10.4f'%(w1,c1,c2,pred), flush=True)
    if best is None or pred>best[0]: best=(pred,w1,c1,c2,D)
print('\nBEST w1=%.2f  predLB=%.4f  (c1=%.4f c2=%.4f)'%(best[1],best[0],best[2],best[3]))
pickle.dump({'w1':best[1]}, open('data/best_w1_model.pkl','wb'))
X,Y,W,G=best[4]
os.makedirs('up_rank2', exist_ok=True)
np.savez_compressed('up_rank2/rank_train.npz', X=X, Y=Y, W=W, G=G)
print('saved ranker training', X.shape)
