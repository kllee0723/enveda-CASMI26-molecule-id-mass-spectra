import numpy as np, pickle, time, pandas as pd, speclib, engine

class Lib:
    def __init__(self, ddir='data'):
        self.off = np.load(f'{ddir}/lib_off.npy')
        self.mz  = np.load(f'{ddir}/lib_mz.npy', mmap_mode='r')
        self.it  = np.load(f'{ddir}/lib_in.npy', mmap_mode='r')
        m = pickle.load(open(f'{ddir}/lib_meta.pkl','rb'))
        self.__dict__.update(m)
        self.nm = speclib.neutral_mass(self.precursor_mz, self.adduct)
        ok = np.isfinite(self.nm)
        self.order = np.argsort(np.where(ok, self.nm, 1e18), kind='mergesort')
        self.snm = self.nm[self.order]
        self.n_ok = int(ok.sum())
        # inchikey14 -> representative smiles
        self.best_smi = {}
        for k,s in zip(self.inchikey14, self.normalized_smiles):
            if k and s and k not in self.best_smi: self.best_smi[k]=s
    def window(self, target, tol):
        lo = np.searchsorted(self.snm[:self.n_ok], target-tol, 'left')
        hi = np.searchsorted(self.snm[:self.n_ok], target+tol, 'right')
        return self.order[lo:hi]

def materialize(L):
    """Load peaks into RAM (float32); 401M peaks ~ 3.2 GB."""
    return np.ascontiguousarray(L.mz), np.ascontiguousarray(L.it)
