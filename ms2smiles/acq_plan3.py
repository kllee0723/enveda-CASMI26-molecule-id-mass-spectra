"""OBSOLETE (11-13): wrong merged-CE handling -- use acq_plan5.py; see GLACIER.md 数据生成契约 rule 11.
(v3 11-12 17:55, user "a 式更新复合碰撞能的模拟谱": identical to v2 — same neighbours, same seeds — but each (adduct, CE) of the copied npex pattern
carries its collision-energy LIST from train.parquet: output spectra = [[adduct, mean CE, [CE list]], ...]; merged conditions can then be simulated A-style.
Check: dropping the lists must reproduce the v2 plan line for line.)
Simulation plan v2 (11-10, user): the official test description matches enveda-np-examples (mass 157-1,159 Da), not enveda-180, so EVERY structure gets the measured (adduct, CE) set of a
similar npex molecule of the same nitrogen status (random one of the 10 nearest, acq_plan.py features; conditions only, nothing of the npex structures reaches the rows). acq_plan.py gave
nitrogen structures an enveda-180 set (20/40/60 eV only): 72% of the npex-range plan was 20/40/60-only against 6% of the npex molecules, and 35 / 50 / 80 eV were 2-3x under-represented.
  .venv/bin/python -W ignore ms2smiles/acq_plan2.py <structures or plan .jsonl (field smiles)> <out plan.jsonl> [first n lines] [extra: also lines after n with mass < 235 Da]"""
import json, sys, collections
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
sys.path[:0] = ['ms2smiles', '.']
from rdkit import Chem, RDLogger
from rdkit.Chem.Descriptors import ExactMolWt
RDLogger.DisableLog('rdApp.*')
import acq_plan as Q, synth_frag as F
A = Q.A; hasN = lambda s: any(a.GetAtomicNum() == 7 for a in Chem.MolFromSmiles(s).GetAtoms())


def kind(p):
    s = {round(x[1]) for x in p}
    return '35 only' if s == {35} else 'has 35 + others' if 35 in s else 'gradient with 50/80' if s & {50, 80} else '20/40/60 only'


def info(s):
    m = Chem.MolFromSmiles(s)
    return None if m is None else (ExactMolWt(m), any(a.GetAtomicNum() == 7 for a in m.GetAtoms()))


def main():
    F.init_rows('work/ms2smiles/adduct_multi.json'); src, out = sys.argv[1], sys.argv[2]; n = int(sys.argv[3]) if len(sys.argv) > 3 else None; small = len(sys.argv) > 4
    m = pd.read_parquet('work/meta.parquet', columns=['struct_idx', 'ingest_lib', 'adduct', 'ce']); st = pd.read_parquet('work/structs.parquet', columns=['normalized_smiles']); smi = st.normalized_smiles.values
    e = m[(m.ingest_lib == 'enveda-np-examples') & m.adduct.isin(A) & m.ce.notna()]; pat = {k: sorted({(a, round(float(c), 1)) for a, c in zip(g.adduct, g.ce)}) for k, g in e.groupby('struct_idx')}
    import pyarrow.parquet as _pq
    _ce = _pq.read_table('data/train.parquet', columns=['collision_energy_ev']).column(0).to_pylist()
    _L = collections.defaultdict(collections.Counter)
    for i, r in zip(e.index, e.itertuples()):
        _L[(r.struct_idx, r.adduct, round(float(r.ce), 1))][tuple(round(float(x), 1) for x in (_ce[i] or [r.ce]))] += 1
    _amb = sum(1 for v in _L.values() if len(v) > 1); print('pattern entries', len(_L), '| (struct, adduct, mean CE) with more than one CE list:', _amb, flush=True)
    pat = {k: [(a, c, list(_L[(k, a, c)].most_common(1)[0][0])) for a, c in v] for k, v in pat.items()}
    keys = list(pat); P = [pat[k] for k in keys]; X = np.array(Q.feats([smi[k] for k in keys])); pn = np.array([hasN(smi[k]) for k in keys]); print(len(P), 'npex molecules,', int(pn.sum()), 'with nitrogen', flush=True)
    S = [json.loads(l)['smiles'] for l in open(src)]; from multiprocessing import Pool
    with Pool(14) as p: I = p.map(info, S, chunksize=2000)
    keep = [i for i, x in enumerate(I) if x is not None and x[0] <= 1200 and (n is None or i < n or (small and x[0] < 235))]; print('structures', len(S), '-> used', len(keep), '| added small ones after line n:', sum(1 for i in keep if n is not None and i >= n), flush=True)
    S = [S[i] for i in keep]; W = np.array([I[i][0] for i in keep]); N = np.array([I[i][1] for i in keep]); Z = Q.feats(S); ok = np.array([z is not None for z in Z]); Q.K = 10; plan = [None] * len(S)
    for flag in (True, False):
        k = np.flatnonzero(ok & (N == flag)); pk = np.flatnonzero(pn == flag); q, d = Q.pick(cKDTree(X[pk]), [P[i] for i in pk], np.array([Z[i] for i in k]), 5 + flag)
        for i, v in zip(k, q): plan[i] = v
        print('nitrogen' if flag else 'no nitrogen', len(k), 'structures, pool', len(pk), 'distance to nearest: median', round(float(np.median(d)), 3), flush=True)
    with open(out, 'w') as f:
        for s, v in zip(S, plan):
            if v is not None: f.write(json.dumps({'smiles': s, 'spectra': v}) + '\n')
    def summ(PP, w):
        c = collections.Counter(kind(p) for p in PP); ce = collections.Counter(round(x[1]) for p in PP for x in p); ad = collections.Counter(x[0] for p in PP for x in p); t = len(PP); s = sum(ce.values())
        return dict(n=t, spectra_per_structure=round(s / t, 2), **{k: round(v / t, 3) for k, v in sorted(c.items())}, **{f'CE {k}': round(v / s, 3) for k, v in sorted(ce.items()) if v / s > 0.005}, **{a: round(v / s, 3) for a, v in ad.most_common(6)},
                    mass_lt235=round(float((w < 235).mean()), 3), mass_235_500=round(float(((w >= 235) & (w < 500)).mean()), 3), mass_gt500=round(float((w >= 500).mean()), 3))
    g = [i for i, v in enumerate(plan) if v is not None]; a = summ(P, np.array([ExactMolWt(Chem.MolFromSmiles(smi[k])) for k in keys])); b = summ([plan[i] for i in g], W[g]); print(f'{"":26s} {"npex":>9s} {"plan v2":>9s}')
    for k in a: print(f'{k:26s} {a[k]:>9} {b.get(k, 0):>9}')


if __name__ == '__main__':
    main()
