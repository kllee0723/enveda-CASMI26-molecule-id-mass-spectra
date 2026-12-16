"""merge_peaks copied verbatim from hard_logits_combo.py (that script runs top-level code on import)."""
import numpy as np
def merge_peaks(pairs):
    mz=np.concatenate([np.asarray(m,np.float64) for m,_ in pairs])
    it=np.concatenate([np.asarray(i,np.float64)/max(np.asarray(i,np.float64).max(),1e-9) for _,i in pairs])
    o=np.argsort(mz); mz,it=mz[o],it[o]
    keep=np.ones(len(mz),bool)
    for j in range(1,len(mz)):
        if mz[j]-mz[j-1]<0.005:
            if it[j]>=it[j-1]: keep[j-1]=False
            else: keep[j]=False
    return mz[keep], it[keep]
