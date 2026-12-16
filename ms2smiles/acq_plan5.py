"""(v5 11-12 23:35, user "npex 配比对齐，最好还能参考 3 个探针的结果"): v4 with a WEIGHTED choice among the same 10 nearest npex molecules
(same seeds): pattern weight = product over its spectra of f(CE class) * g(adduct), the factors fitted by iterative proportional fitting
so that the expected spectrum shares over all structures (npex + COCONUT plans fitted separately) match: spectra whose CE list contains
35 / 50 / 80 eV = the LB probes (0.21 / 0.14 / 0.14 of test spectra, the probe definition; npex 0.105 / 0.185 / 0.191), adducts = npex. Conditions stay
those of a similar npex molecule; merged / single follows the copied patterns.)
(v4 11-12 23:55, user "V3 可能是错的（复合能）": v3 keyed the copied npex pattern by (adduct, MEAN CE) and kept one CE list per key, so a molecule
with both a single 40 eV and a merged [20,40,60] (mean 40) spectrum of one adduct lost one of them: 90 of 1,090 npex keys, 93 of 1,183 spectra.
v4 keeps every distinct (adduct, CE list) of the copied molecule; neighbours and seeds as v2 / v3.)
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
    pat = {k: [(a, c, list(L)) for a, c in v for L in sorted(_L[(k, a, c)])] for k, v in pat.items()}   # v4: every distinct CE list (v3 kept only the most common one per (adduct, mean CE))
    keys = list(pat); P = [pat[k] for k in keys]; X = np.array(Q.feats([smi[k] for k in keys])); pn = np.array([hasN(smi[k]) for k in keys]); print(len(P), 'npex molecules,', int(pn.sum()), 'with nitrogen', flush=True)
    S = [json.loads(l)['smiles'] for l in open(src)]; from multiprocessing import Pool
    with Pool(14) as p: I = p.map(info, S, chunksize=2000)
    keep = [i for i, x in enumerate(I) if x is not None and x[0] <= 1200 and (n is None or i < n or (small and x[0] < 235))]; print('structures', len(S), '-> used', len(keep), '| added small ones after line n:', sum(1 for i in keep if n is not None and i >= n), flush=True)
    S = [S[i] for i in keep]; W = np.array([I[i][0] for i in keep]); N = np.array([I[i][1] for i in keep]); Z = Q.feats(S); ok = np.array([z is not None for z in Z]); Q.K = 10; plan = [None] * len(S); NB = []; dd = []
    for flag in (True, False):
        k = np.flatnonzero(ok & (N == flag)); pk = np.flatnonzero(pn == flag)
        d, ix = cKDTree(X[pk]).query(np.array([Z[i] for i in k]), k=Q.K, workers=8); NB.append((k, pk, ix, 5 + flag)); dd.append(d[:, 0])
    fit_weights(P, NB)
    for (k, pk, ix, seed), d in zip(NB, dd):
        rng = np.random.default_rng(seed); w = PW[pk][ix]; c = (w / w.sum(1, keepdims=True)).cumsum(1); u = rng.random(len(k))   # v5: weighted (v4: rng.integers(0, K))
        ch = ix[np.arange(len(k)), (u[:, None] > c).sum(1).clip(0, Q.K - 1)]
        for i, j in zip(k, ch): plan[i] = P[pk[j]]
        flag = seed == 6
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


PROBE = {35: 0.21, 50: 0.14, 80: 0.14}   # LB CE probes 11-11 (share of test spectra whose CE list contains X eV, public 31%, about +-0.04)
PW = None


def fit_weights(P, NB, iters=80):
    """pattern weights PW (global) so that the expected spectrum shares of the weighted neighbour choice match the targets.
    (00:25 fix, user "是否已修正了复合谱问题") CE targets use the PROBE definition: share of spectra whose CE LIST CONTAINS X eV
    (make_probes.py _hit) -- 35 = single 35 eV only ([20,50] does not contain 35), 50 = [50] + [20,50] ..., 80 = [80] + [20,40,60,80] ...;
    energies not probed are unconstrained. Adducts = npex shares."""
    global PW
    has = lambda x, e: any(round(abs(float(v))) == e for v in x[2]); X_ = sorted(PROBE); ads = sorted({x[0] for p in P for x in p})
    Mc = np.array([[sum(has(x, e) for x in p) for e in X_] for p in P], float); Ma = np.array([[sum(x[0] == a for x in p) for a in ads] for p in P], float); ns = np.array([len(p) for p in P], float)
    nc = Mc.sum(0) / ns.sum(); na = Ma.sum(0) / Ma.sum(); tc = np.array([PROBE[e] for e in X_]); ta = na
    lf, lg = np.zeros(len(X_)), np.zeros(len(ads)); lh = 0.0; th = ns.mean()   # (00:30) + spectra per structure = npex mean (else large patterns win)
    def expect():
        PWl = Mc @ lf + Ma @ lg + lh * ns; w = np.exp(PWl - PWl.max()); ec = np.zeros(len(X_)); ea = np.zeros(len(ads)); tot = 0.0
        for k, pk, ix, _ in NB:
            ww = w[pk][ix]; pr = ww / ww.sum(1, keepdims=True); cnt = np.bincount(pk[ix].ravel(), weights=pr.ravel(), minlength=len(P))
            ec += cnt @ Mc; ea += cnt @ Ma; tot += cnt @ ns; EXP['use'] = EXP.get('use', 0) + cnt; EXP['n'] = EXP.get('n', 0) + len(k)
        return w, ec / tot, ea / ea.sum()
    EXP = {}
    for it in range(iters):
        EXP.clear(); w, ec, ea = expect(); lh += 0.5 * np.log(th / (EXP['use'] @ ns / EXP['n']))
        w, ec, ea = expect(); lf += 0.5 * np.log(np.maximum(tc, 1e-6) / np.maximum(ec, 1e-9)); w, ec, ea = expect(); lg += 0.5 * np.log(np.maximum(ta, 1e-6) / np.maximum(ea, 1e-9))
    EXP.clear(); PW, ec, ea = expect(); u = EXP['use'] / EXP['use'].sum(); u0 = None
    print(f"v5 weights: spectra per structure {EXP['use'] @ ns / EXP['use'].sum():.2f} (npex {th:.2f}) | npex patterns in use: perplexity {np.exp(-(u[u > 0] * np.log(u[u > 0])).sum()):.0f} of {len(P)}", flush=True)
    print('v5 weights: spectra whose CE list contains', {e: f'target {t:.3f} got {g:.3f} npex {n:.3f}' for e, t, g, n in zip(X_, tc, ec, nc)}, flush=True)
    print('v5 weights: adduct', {a: f'target {t:.3f} got {g:.3f}' for a, t, g in zip(ads, ta, ea) if t > 0.01}, '| pattern weight range', f'{PW.min():.3g}..{PW.max():.3g}', flush=True)

if __name__ == '__main__':
    main()
