"""Fragment m/z accuracy by library x ion mode x CE (user 11-10: do other energies have the tolerance problem of high-CE massbank?).
Per group up to N spectra (top 50 peaks >= 0.1%, below precursor - 0.5): intensity share within tol of any sub-formula ion of the molecule
(any H count, +-proton), at 10 ppm (MAGMA labels), 20 ppm (GLACIER training ppm_tol), 0.01 Da; decoy = peaks shifted +0.3 Da.
  arc26 python: python ms2smiles/tol_check.py [N]
"""
import sys
import numpy as np, pandas as pd
from multiprocessing import Pool
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')
W = '/home/ri/Dev/CASMI/work'; OUT = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles/magma_smoke/tol_check'
N = int(sys.argv[1]) if len(sys.argv) > 1 else 60
m = pd.read_parquet(f'{W}/meta.parquet', columns=['struct_idx', 'ingest_lib', 'precursor_mz', 'adduct', 'ce'])
st = pd.read_parquet(f'{W}/structs.parquet', columns=['normalized_smiles'])
p = np.load(f'{W}/peaks.npz'); ip, mzA, itA = p['indptr'], p['mz'], p['intensity']
PT = Chem.GetPeriodicTable(); H = 1.00782503; P = 1.00727646688
TOLS = {'10ppm': (10, 0.002), '20ppm': (20, 0.002), '0.01Da': (0, 0.01)}


def one(q):
    a, b = mzA[ip[q]:ip[q + 1]].astype(float), itA[ip[q]:ip[q + 1]].astype(float)
    if not len(b) or b.max() <= 0:
        return None
    b = b / b.max(); k = b > 0.001; a, b = a[k], b[k]; o = np.argsort(-b)[:50]; a, b = a[o], b[o]
    pr = m.precursor_mz.values[q]; kk = a < pr - 0.5
    if not kk.any():
        return None
    mol = Chem.MolFromSmiles(st.normalized_smiles.values[m.struct_idx.values[q]])
    if mol is None or mol.GetNumAtoms() > 80:
        return None
    mol = Chem.AddHs(mol); c = {}
    for at in mol.GetAtoms():
        c[at.GetSymbol()] = c.get(at.GetSymbol(), 0) + 1
    ms = np.array([0.0])
    for e, n in c.items():
        if e != 'H':
            ms = (ms[:, None] + PT.GetMostCommonIsotopeMass(PT.GetAtomicNumber(e)) * np.arange(n + 1)[None, :]).ravel()
        if len(ms) > 3e6:
            return None
    sign = P if m.adduct.values[q].endswith('+') else -P
    M = np.sort((ms[:, None] + H * np.arange(c.get('H', 0) + 1)[None, :]).ravel() + sign)
    out = {}
    for sh in (0.0, 0.3):
        x = a + sh; j = np.clip(np.searchsorted(M, x), 1, len(M) - 1); d = np.minimum(np.abs(M[j] - x), np.abs(M[j - 1] - x))
        for name, (ppm, da) in TOLS.items():
            t = np.maximum(x * ppm * 1e-6, da) if ppm else da
            out[('real ' if sh == 0 else 'decoy ') + name] = float(b[kk & (d <= t)].sum() / b[kk].sum())
    return out


def main():
    lib, add, ce = m.ingest_lib.values, m.adduct.values, m.ce.values
    keep = np.isin(add, ['[M+H]+', '[M-H]-'])
    cb = np.where(np.isnan(ce), 'NaN', np.where(ce < 25, '<25', np.where(ce < 45, '25-44', np.where(ce < 75, '45-74', '>=75'))))
    df = pd.DataFrame(dict(lib=lib, add=add, cb=cb))[keep]
    pick = pd.concat([g.sample(min(N, len(g)), random_state=1) for _, g in df.groupby(['lib', 'add', 'cb']) if len(g) >= 30])
    with Pool(6) as pool:
        R = pool.map(one, pick.index.values, chunksize=10)
    pick = pick.assign(r=R).dropna(subset=['r'])
    x = pd.concat([pick[['lib', 'add', 'cb']].reset_index(drop=True), pd.DataFrame(list(pick.r))], axis=1)
    g = x.groupby(['lib', 'add', 'cb']); t = g.mean().round(3); t.insert(0, 'n', g.size())
    t.to_csv(f'{OUT}/table.csv'); pd.set_option('display.width', 250); print(t.to_string(), flush=True)


if __name__ == '__main__':
    main()
