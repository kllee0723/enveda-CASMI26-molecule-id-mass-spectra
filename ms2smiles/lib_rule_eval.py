"""(11-21 user "先在本地验证": is the library overlay rule wrong?) npex A+B (166; their structures have spectra in other libraries = class-1-like).
Base = the v18 final key replayed locally (fptt_grid npexab, CANDS union, FPNet w 1.0 gate 0.3 with the online-scored file, GLACIER 0.5).
Library = data/train.parquet minus enveda-np-examples rows (the npex spectra themselves), same ionisation mode, precursor within 10 ppm + 0.002,
entropy similarity (midx settings); per molecule LIB = {structure: max similarity over the molecule's npex spectra x its library spectra}.
Rules:  none | current (lock best >= 0.90 to rank 1; 0.87-0.90: ranks 2-25 by 1/(3+rank) + 0.05 [library structure]) |
        margin d (lock only if best - second-best structure >= d, else the soft step) | cont b (score 1/(3+rank) + b x sim over the union of the
        base top 25 and library structures with sim >= 0.6, all positions, when lib_max >= 0.87) | library-only ranking (sim order) for reference.
  CASMI venv + arc26 numba: python ms2smiles/lib_rule_eval.py"""
import os, sys, json, numpy as np, pandas as pd, pyarrow.parquet as pq
os.environ['CANDS'] = 'union'; sys.argv = ['x', 'npexab']
ns = {'__name__': 'x'}; exec(open('/home/ri/Dev/CASMI/ms2smiles/fptt_grid.py').read().split('rng = np.random.default_rng(0)')[0], ns)
A, P, M, SMI, TOPSH, z, fill = ns['A'], ns['P'], ns['M'], ns['SMI'], ns['TOPSH'], ns['z'], ns['fill']
SP = '/tmp/claude-1000/-home-ri-Dev-CASMI/3a8a81a8-1a14-435f-81b3-3cbc815643c1/scratchpad/fptt'
FP = json.load(open(f'{SP}/npexab_all_on3lo.json'))
for m_, v in ns['FS'].items():
    for k_, s_, sc_ in v: FP.setdefault(m_, {}).setdefault(s_, sc_)
BASE = {}
for m in M:
    ks, X = P[m]; fpv = np.array([FP.get(m, {}).get(SMI[m].get(k, ''), np.nan) for k in ks], float)
    key = 10 * X[:, 0] + 2 * X[:, 2] + 0.25 * X[:, 3] + 3 * z(fill(X[:, 4])) + (0.5 * z(fill(X[:, 6])) if np.isfinite(X[:, 6]).any() else 0) \
        + (1.0 * z(fill(fpv)) if np.isfinite(fpv).any() and TOPSH[m] <= 0.3 else 0)
    BASE[m] = [ks[i] for i in np.lexsort((-key, X[:, 1]))[:25]]
truth = {m: A.loc[m].inchikey14 for m in M}
# ---------------------------------------------------------------- library similarities
C = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi'; sys.path.insert(0, f'{C}/fpnet_cmp/v3/code'); from casmi import spectra as sp
t = pq.read_table('/home/ri/Dev/CASMI/data/train.parquet', columns=['inchikey14', 'ingest_lib', 'ms2_mzs', 'ms2_normalized_intensities', 'precursor_mz', 'ionization_mode'])
ik = t.column('inchikey14').to_numpy(zero_copy_only=False); lib = t.column('ingest_lib').to_numpy(zero_copy_only=False)
pos = np.array([str(x).lower().startswith('pos') for x in t.column('ionization_mode').to_pylist()]); prec = t.column('precursor_mz').to_numpy()
mzc = t.column('ms2_mzs').combine_chunks(); itc = t.column('ms2_normalized_intensities').combine_chunks()
off = np.asarray(mzc.offsets).astype(np.int64); allmz = np.asarray(mzc.values).astype(np.float64); allin = np.asarray(itc.values).astype(np.float64)
Rr = np.flatnonzero(lib != 'enveda-np-examples'); Rr = Rr[np.argsort(prec[Rr])]; pr = prec[Rr]
TQ = pq.read_table(f'{SP}/npexab_test.parquet').to_pandas()
LIB = {}
for m, g in TQ.groupby('molecule_id'):
    if m not in truth: continue
    best = {}
    for r in g.itertuples():
        md = 'pos' in str(r.ionization_mode).lower(); p = float(r.precursor_mz); tol = p * 10e-6 + 0.002
        a, b = np.searchsorted(pr, p - tol), np.searchsorted(pr, p + tol, 'right'); cand = Rr[a:b]; cand = cand[pos[cand] == md]
        if not len(cand): continue
        qm, qp = sp.prep_query(np.asarray(r.ms2_mzs, np.float64), np.asarray(r.ms2_normalized_intensities, np.float64), 0.002, 256, 1.0, True)
        sc = sp.search(qm, qp, cand.astype(np.int64), off, allmz, allin, 0.01, 20.0, 0.002, 256, 1.0, True, 0)
        for k, s in zip(ik[cand], sc):
            if s > best.get(k, -1): best[k] = float(s)
    LIB[m] = best
rr = lambda o, m: 1 / (o.index(truth[m]) + 1) if truth[m] in o[:25] else 0.0


def soft(o, lb):
    rest = sorted(o[1:], key=lambda k: -(1 / (3 + o.index(k)) + 0.05 * (k in lb)))
    return o[:1] + rest


def apply(rule, m, par=None):
    o = list(BASE[m]); lb = LIB.get(m, {}); lmax = max(lb.values(), default=0.0)
    if rule == 'none' or lmax < 0.87: return o
    bk = max(lb, key=lb.get); second = max((v for k, v in lb.items() if k != bk), default=0.0)
    if rule == 'current' or rule == 'margin':
        o = soft(o, lb)
        if lmax >= 0.90 and (rule == 'current' or lmax - second >= par):
            o = [bk] + [k for k in o if k != bk]
        return o[:25]
    if rule == 'cont':
        cand = list(dict.fromkeys(o + [k for k, v in lb.items() if v >= 0.6]))
        sc = {k: (1 / (3 + o.index(k)) if k in o else 0.0) + par * lb.get(k, 0.0) for k in cand}
        return sorted(cand, key=lambda k: -sc[k])[:25]
    if rule == 'libonly':
        return sorted(lb, key=lambda k: -lb[k])[:25]


ms = [m for m in M if m in LIB]
inlib = sum(truth[m] in LIB[m] for m in ms); trig = [m for m in ms if max(LIB[m].values(), default=0) >= 0.87]
print(f'npex A+B molecules {len(ms)} | truth has a library spectrum in the window {inlib} | lib_max >= 0.87: {len(trig)} | base truth rank 1 {sum(BASE[m][:1] == [truth[m]] for m in ms)}')
base = np.array([rr(BASE[m], m) for m in ms])
for name, rule, par in [('none', 'none', None), ('current', 'current', None), ('margin 0.02', 'margin', 0.02), ('margin 0.03', 'margin', 0.03), ('margin 0.05', 'margin', 0.05),
                        ('cont b 0.5', 'cont', 0.5), ('cont b 1', 'cont', 1.0), ('cont b 2', 'cont', 2.0), ('library only', 'libonly', None)]:
    v = np.array([rr(apply(rule, m, par), m) for m in ms]); d = v - base
    tv = np.array([rr(apply(rule, m, par), m) for m in trig]); tb = np.array([rr(BASE[m], m) for m in trig])
    print(f'{name:13s} | MRR all {v.mean():.4f} ({d.mean():+.4f}; better {(d > 0).sum()} worse {(d < 0).sum()}) | triggered {len(trig)}: {tb.mean():.3f} -> {tv.mean():.3f}')
