"""Rebuild ranker training data with analog + library + fragmentation evidence, and
   pick W1 against the leaderboard-calibrated objective."""
import numpy as np, pickle, casmi_core as cc, rankfeat
from sklearn.ensemble import HistGradientBoostingClassifier
pool=cc.Pool('.')
recs=pickle.load(open('data/c2_np_recs2.pkl','rb'))
F={'c1':pickle.load(open('data/feat2_c1.pkl','rb')),'c2':pickle.load(open('data/feat_c2.pkl','rb'))}
FS=pickle.load(open('data/c2_fragscores.pkl','rb'))   # independent of library masking
A_LB,B_LB = 0.162, 0.22

def build(mode, use_frag=True):
    Xs=[];Ys=[];Gs=[]
    for i,r in enumerate(recs):
        ls,an=F[mode][i]; cand=r['cand']; cfp=pool.fps(cand)
        lv=np.array([ls.get(pool.keys[c],0.0) for c in cand],np.float32)
        ids=[];sims=[]
        for k,s in an[:rankfeat.N_ANALOG]:
            pi=pool.k2i.get(k,-1)
            if pi>=0: ids.append(pi); sims.append(s)
        afp=pool.fps(np.array(ids)) if ids else None
        X=rankfeat.rank_features(cfp,lv,afp,np.array(sims,np.float32),None,
                                 FS[i] if use_frag else None)
        y=np.zeros(len(cand))
        if r['truth']>=0: y[r['truth']]=1
        Xs.append(X); Ys.append(y); Gs.append(np.full(len(cand),i))
    return np.vstack(Xs), np.concatenate(Ys), np.concatenate(Gs)

folds=np.arange(len(recs))%5
def cv(w1, use_frag):
    A=build('c1',use_frag); B=build('c2',use_frag)
    X=np.vstack([A[0],B[0]]); Y=np.concatenate([A[1],B[1]]); G=np.concatenate([A[2],B[2]])
    W=np.concatenate([np.full(len(A[1]),w1), np.full(len(B[1]),1-w1)])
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
    return float(np.mean(c1)), float(np.mean(c2)), (X,Y,G,A,B)

print('%6s %6s %8s %8s %10s'%('frag','w1','c1','c2','predLB'))
best=None
for use_frag in [False, True]:
    for w1 in [0.30,0.42,0.55]:
        c1,c2,D=cv(w1,use_frag); pred=A_LB*c1+B_LB*c2
        print('%6s %6.2f %8.4f %8.4f %10.4f'%(use_frag,w1,c1,c2,pred), flush=True)
        if use_frag and (best is None or pred>best[0]): best=(pred,w1,c1,c2,D)
print('\nBEST (with frag) w1=%.2f predLB=%.4f  c1=%.4f c2=%.4f'%(best[1],best[0],best[2],best[3]))
X,Y,G,A,B=best[4]
M=np.concatenate([np.zeros(len(A[1])), np.ones(len(B[1]))])
import os; os.makedirs('up_rank2',exist_ok=True)
np.savez_compressed('up_rank2/rank_train.npz', X=X, Y=Y, G=G, M=M)
pickle.dump({'w1':best[1]}, open('data/w1_frag.pkl','wb'))
print('saved up_rank2/rank_train.npz', X.shape)
