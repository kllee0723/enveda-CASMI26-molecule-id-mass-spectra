"""Class-2 simulation harness: held-out structures, no library spectra, retrieve from pool."""
import numpy as np, pandas as pd, pickle, time, sys
import libsearch, casmi_core as cc, speclib
from collections import defaultdict

def build_val_queries(L, which='np', max_mols=400, seed=0):
    split = pickle.load(open('ds/split.pkl','rb'))
    VAL = set(split['VAL']); FORCED = set(split['forced'])
    keys = sorted(FORCED) if which=='np' else sorted(VAL-FORCED)
    rng = np.random.default_rng(seed)
    if len(keys) > max_mols:
        keys = list(rng.choice(np.array(keys), max_mols, replace=False))
    kset = set(keys)
    bykey = defaultdict(list)
    prefer = (L.instrument_type=='timsTOF') if which=='np' else None
    for i,k in enumerate(L.inchikey14):
        if k in kset: bykey[k].append(i)
    return keys, bykey

def collect(L, AMZ, AIN, keys, bykey, pool, ppm=10.0, max_spec=8, do_analog=True, seed=0):
    """Return per-molecule: candidate pool indices, truth position, feature arrays."""
    rng=np.random.default_rng(seed)
    out=[]
    t0=time.time()
    for n,k in enumerate(keys):
        idxs = bykey[k]
        # prefer timsTOF spectra, else any
        tt = [i for i in idxs if L.instrument_type[i]=='timsTOF']
        use = tt if tt else idxs
        if len(use)>max_spec: use = list(rng.choice(np.array(use), max_spec, replace=False))
        nms=[L.nm[i] for i in use if np.isfinite(L.nm[i])]
        if not nms: continue
        target=float(np.median(nms))
        cand = pool.window(target, ppm=ppm)
        if len(cand)==0: continue
        pi = pool.k2i.get(k, -1)
        truth = np.where(cand==pi)[0]
        rec = dict(key=k, target=target, cand=cand,
                   truth=int(truth[0]) if len(truth) else -1,
                   spec=[(AMZ[L.off[i]:L.off[i+1]], AIN[L.off[i]:L.off[i+1]]) for i in use],
                   prec=[float(L.precursor_mz[i]) for i in use],
                   adduct=[L.adduct[i] for i in use],
                   ce=[0.0]*len(use), mode=[1.0 if L.ionization_mode[i]=='positive' else -1.0 for i in use],
                   instr=[L.instrument_type[i] for i in use])
        if do_analog:
            excl = np.array([kk==k for kk in L.inchikey14])
            rec['analog'] = cc.analog_scores(L, AMZ, AIN, rec['spec'], rec['prec'][0], target, window=150.0)
            rec['analog'].pop(k, None)
        out.append(rec)
        if n%50==0: print('  %d/%d %.0fs'%(n,len(keys),time.time()-t0), flush=True)
    return out

def mrr_from_scores(recs, scorefn, n=25):
    rr=[]; found=[]
    for r in recs:
        if r['truth']<0: rr.append(0.0); found.append(0); continue
        s = scorefn(r)
        order = np.argsort(-s)[:n]
        pos = np.where(order==r['truth'])[0]
        rr.append(1.0/(pos[0]+1) if len(pos) else 0.0)
        found.append(1)
    return np.array(rr), np.array(found)
