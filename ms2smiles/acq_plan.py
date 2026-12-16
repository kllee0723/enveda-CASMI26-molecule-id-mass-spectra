"""Which spectra to simulate per structure: the (adduct, CE) set measured on a real enveda-180 molecule with similar features (random one of the k nearest; adduct_x features of synth_frag.py + rings, aromatic share; functional-group flags weighted so they match first). Test adducts only, eval v4 molecules out. A stepped spectrum is written with its mean CE, 40 eV, so it merges with a real 40 eV one.
  .venv/bin/python -W ignore ms2smiles/acq_plan.py check            validation on 10% of the real molecules held out of the neighbour pool
  .venv/bin/python -W ignore ms2smiles/acq_plan.py plan <structures.jsonl> <plan.jsonl>
  .venv/bin/python -W ignore ms2smiles/acq_plan.py noN <plan.jsonl> <plan_noN.jsonl>
"""
import json, sys
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
sys.path[:0] = ['ms2smiles', '.']
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors as D
RDLogger.DisableLog('rdApp.*')
import synth_frag as F
K, W = 30, 3.0
A = list(F.ADDUCTS); NAMES = ['cooh', 'phenol', 'sulfonamide', 'arom_n', 'amine', 'amide', 'no_N', 'alcohol']


def feat(s):
    m = Chem.MolFromSmiles(s)
    if m is None:
        return None
    x = F.adduct_x(m)  # 6 groups, no N, w, w*w, alcohol, O/10
    n = max(m.GetNumAtoms(), 1); ar = sum(a.GetIsAromatic() for a in m.GetAtoms()) / n
    return np.array(list(x[:7] * W) + [x[9] * W, x[7] * 2, x[10] * 1.5, D.CalcNumRings(m) / 3, ar * 1.5], np.float32)


def feats(S):
    with Pool(14) as p:
        return p.map(feat, S, chunksize=500)


def real():
    W_ = 'work/'; m = pd.read_parquet(W_ + 'meta.parquet', columns=['struct_idx', 'ingest_lib', 'adduct', 'ce']); st = pd.read_parquet(W_ + 'structs.parquet', columns=['inchikey14', 'normalized_smiles'])
    H = pd.read_parquet(W_ + 'ms2smiles/eval_v4/holdout.parquet'); ex = {x for v in H.mask_keys for x in v}
    e = m[(m.ingest_lib == 'enveda-180') & m.adduct.isin(A) & m.ce.notna()]; e = e[~pd.Series(st.inchikey14.values[e.struct_idx.values], index=e.index).isin(ex)]
    pat = {k: sorted({(a, round(float(c), 1)) for a, c in zip(g.adduct, g.ce)}) for k, g in e.groupby('struct_idx')}
    keys = list(pat); X = feats([st.normalized_smiles.values[k] for k in keys]); ok = [i for i, x in enumerate(X) if x is not None]
    return [pat[keys[i]] for i in ok], np.array([X[i] for i in ok])


def stats(P, X):
    """shares by adduct, CE, per molecule; adduct rate given the groups"""
    r = {}; add = np.array([[any(x[0] == a for x in p) for a in A] for p in P]); n = np.array([len(p) for p in P]); s = sum(n); c = {}
    for p in P:
        for a, e in p:
            c[(a, 0)] = c.get((a, 0), 0) + 1; c[('ce', e)] = c.get(('ce', e), 0) + 1
    r['spectra per molecule'] = n.mean()
    for a in A:
        r[f'spectra {a}'] = c.get((a, 0), 0) / s
    for e in (20.0, 40.0, 60.0):
        r[f'CE {e:g}'] = c.get(('ce', e), 0) / s
    H, Nn = A.index('[M+H]+'), A.index('[M-H]-')
    for i, g in enumerate(NAMES):
        k = X[:, i] > 0
        r[f'{g} share'] = k.mean(); r[f'{g}: has [M+H]+'] = add[k, H].mean() if k.any() else np.nan; r[f'{g}: has [M-H]-'] = add[k, Nn].mean() if k.any() else np.nan
    w = X[:, 8] / 2 * 100; fo = A.index('[M+CH2O2-H]-')
    for lo, hi in ((0, 250), (250, 350), (350, 450), (450, 2000)):
        k = (w >= lo) & (w < hi); r[f'{lo}-{hi} Da: formate'] = add[k, fo].mean() if k.any() else np.nan; r[f'{lo}-{hi} Da: has 20 eV'] = np.mean([any(e == 20.0 for _, e in P[i]) for i in np.flatnonzero(k)]) if k.any() else np.nan
    return r


def pick(tree, Pool_, X, seed):
    d, idx = tree.query(X, k=K, workers=8); rng = np.random.default_rng(seed); ch = idx[np.arange(len(X)), rng.integers(0, K, len(X))]
    return [Pool_[i] for i in ch], d[:, 0]


def no_n():
    """no-nitrogen structures: enveda-180 has none, so the measured (adduct, CE) sets of the no-nitrogen enveda-np-examples molecules (conditions only, nothing of their structure reaches the rows)"""
    W_ = 'work/'; m = pd.read_parquet(W_ + 'meta.parquet', columns=['struct_idx', 'ingest_lib', 'adduct', 'ce']); st = pd.read_parquet(W_ + 'structs.parquet', columns=['normalized_smiles'])
    e = m[(m.ingest_lib == 'enveda-np-examples') & m.adduct.isin(A) & m.ce.notna()]; smi = st.normalized_smiles.values; free = lambda s: not any(a.GetAtomicNum() == 7 for a in Chem.MolFromSmiles(s).GetAtoms())
    pat = {k: sorted({(a, round(float(c), 1)) for a, c in zip(g.adduct, g.ce)}) for k, g in e.groupby('struct_idx') if free(smi[k])}; keys = list(pat); P = [pat[k] for k in keys]; X = np.array(feats([smi[k] for k in keys])); print(len(P), 'no-nitrogen npex molecules', flush=True)
    S = [json.loads(l)['smiles'] for l in open(sys.argv[2])]; S = [s for s in S if free(s)]; Xs = np.array(feats(S))
    global K
    K = 10; Q, d = pick(cKDTree(X), P, Xs, 4); print('structures', len(S), 'distance to nearest: median', np.median(d), 'q99', np.percentile(d, 99), flush=True)
    with open(sys.argv[3], 'w') as f:
        for s, q in zip(S, Q):
            f.write(json.dumps({'smiles': s, 'spectra': q}) + '\n')
    a, b = stats(P, X), stats(Q, Xs); print(f'{"":30s} {"npex":>8s} {"plan":>8s}')
    for k in a:
        if 'share' not in k and 'no_N' not in k:
            print(f'{k:30s} {a[k]:8.3f} {b[k]:8.3f}')
    import collections
    c = collections.Counter(e for q in P for _, e in q); print('npex CE', c.most_common(8))


def main():
    F.init_rows('work/ms2smiles/adduct_multi.json')
    if sys.argv[1] == 'noN':
        return no_n()
    P, X = real(); print(len(P), 'real molecules', flush=True); rng = np.random.default_rng(1)
    if sys.argv[1] == 'check':
        o = rng.permutation(len(P)); te, tr = o[:len(o) // 10], o[len(o) // 10:]
        Q, d = pick(cKDTree(X[tr]), [P[i] for i in tr], X[te], 2); a, b = stats([P[i] for i in te], X[te]), stats(Q, X[te]); print('distance to nearest: median', np.median(d))
        print(f'{"":30s} {"real":>8s} {"plan":>8s}')
        for k in a:
            print(f'{k:30s} {a[k]:8.3f} {b[k]:8.3f}')
    else:
        S = [json.loads(l)['messages'][-1]['content'].split()[-1] for l in open(sys.argv[2])]; Z = feats(S); ok = [i for i, x in enumerate(Z) if x is not None]; Xs = np.array([Z[i] for i in ok]); Q, d = pick(cKDTree(X), P, Xs, 3)
        print('structures', len(S), 'ok', len(ok), 'distance to nearest: median', np.median(d), 'q99', np.percentile(d, 99), flush=True)
        with open(sys.argv[3], 'w') as f:
            for i, q in zip(ok, Q):
                f.write(json.dumps({'smiles': S[i], 'spectra': q}) + '\n')
        a, b = stats(P, X), stats(Q, Xs); print(f'{"":30s} {"real":>8s} {"plan":>8s}')
        for k in a:
            print(f'{k:30s} {a[k]:8.3f} {b[k]:8.3f}')


if __name__ == '__main__':
    main()
