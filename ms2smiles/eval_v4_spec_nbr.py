"""(11-21 user "保持熵相似度，阈值0.7，先做abc三组的谱近邻") Spectral neighbour groups of eval v4 A / B / C (work/ms2smiles/eval_v4/holdout.parquet).
Query spectra = each held-out molecule's spectra in its query_lib (holdout.query_lib, n_query rows). Library = every real spectrum in
data/train.parquet with the same ionization mode and >= 5 peaks, any precursor mass. Similarity = entropy similarity (casmi.spectra:
prep_query floor 0.002 / top 256 / entropy weights, entropy_sim tol 0.01 Da / 20 ppm = the midx library search settings). Library spectra are
prepared ONCE (flat arrays), then every query is scored against all same-mode spectra in parallel (numba).
Neighbour of group g = any other structure (InChIKey-14) with a spectrum > T (0.7) to any query spectrum of a g molecule.
Out: work/ms2smiles/eval_v4/nbr_spec_{A,B,C}.parquet (inchikey14, max_sim, n_spectra_hit, best_query (held-out ik14), held_out_group (if the
neighbour is itself one of the 1200)), counts on stdout.
  arc26 python: python ms2smiles/eval_v4_spec_nbr.py [T]"""
import os, sys, time
import numpy as np, pandas as pd, pyarrow.parquet as pq
from numba import njit, prange
C = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi'; sys.path.insert(0, f'{C}/fpnet_cmp/v3/code'); from casmi import spectra as sp
T = float(sys.argv[1]) if len(sys.argv) > 1 else 0.7; OUT = '/home/ri/Dev/CASMI/work/ms2smiles/eval_v4'
t0 = time.time(); log = lambda *x: print(time.strftime('%H:%M:%S'), f'[{time.time() - t0:.0f}s]', *x, flush=True)
H = pd.read_parquet(f'{OUT}/holdout.parquet', columns=['group', 'vset', 'inchikey14', 'query_lib', 'n_query'])
t = pq.read_table('/home/ri/Dev/CASMI/data/train.parquet', columns=['inchikey14', 'ingest_lib', 'ms2_mzs', 'ms2_normalized_intensities', 'ionization_mode', 'num_peaks'])
ik = t.column('inchikey14').to_numpy(zero_copy_only=False); lib = t.column('ingest_lib').to_numpy(zero_copy_only=False)
pos = np.array([str(x).lower().startswith('pos') for x in t.column('ionization_mode').to_pylist()]); npk = t.column('num_peaks').to_numpy()
mzc = t.column('ms2_mzs').combine_chunks(); itc = t.column('ms2_normalized_intensities').combine_chunks()
off = np.asarray(mzc.offsets).astype(np.int64); allmz = np.asarray(mzc.values).astype(np.float64); allin = np.asarray(itc.values).astype(np.float64); del t
log(f'library {len(ik):,} spectra')


@njit(parallel=True, cache=True)
def prep_all(idx, off, allmz, allin):
    """prepared (mz, weight) per library spectrum -> lengths, then a second pass fills flat arrays"""
    n = len(idx); ln = np.zeros(n, np.int64)
    for k in prange(n):
        a, b = off[idx[k]], off[idx[k] + 1]; m, p = sp.prep_query(allmz[a:b], allin[a:b], 0.002, 256, 1.0, True); ln[k] = len(m)
    po = np.zeros(n + 1, np.int64); po[1:] = np.cumsum(ln); pm = np.zeros(po[-1]); pp = np.zeros(po[-1])
    for k in prange(n):
        a, b = off[idx[k]], off[idx[k] + 1]; m, p = sp.prep_query(allmz[a:b], allin[a:b], 0.002, 256, 1.0, True)
        pm[po[k]:po[k + 1]] = m; pp[po[k]:po[k + 1]] = p
    return po, pm, pp


@njit(parallel=True, cache=True, fastmath=True)
def score(qm, qp, po, pm, pp):
    n = len(po) - 1; out = np.zeros(n, np.float32)
    for k in prange(n):
        if po[k + 1] > po[k]: out[k] = sp.entropy_sim(qm, qp, pm[po[k]:po[k + 1]], pp[po[k]:po[k + 1]], 0.01, 20.0)
    return out


LIBS = {}
for md in (True, False):
    idx = np.flatnonzero((pos == md) & (npk >= 5)).astype(np.int64); po, pm, pp = prep_all(idx, off, allmz, allin); LIBS[md] = (idx, po, pm, pp)
    log(f'prepared {"positive" if md else "negative"} library: {len(idx):,} spectra, {len(pm):,} peaks')
G = dict(zip(H.inchikey14, H.group)); rows = []   # (group, query ik14, neighbour ik14, sim)
for n_, (g, qk, ql) in enumerate(zip(H.group, H.inchikey14, H.query_lib)):
    for i in np.flatnonzero((ik == qk) & (lib == ql)):
        qm, qp = sp.prep_query(allmz[off[i]:off[i + 1]], allin[off[i]:off[i + 1]], 0.002, 256, 1.0, True)
        if len(qm) == 0: continue
        idx, po, pm, pp = LIBS[bool(pos[i])]; sc = score(qm, qp, po, pm, pp); hit = np.flatnonzero(sc > T)
        for j in hit:
            nk = ik[idx[j]]
            if nk != qk: rows.append((g, qk, nk, float(sc[j])))
    if (n_ + 1) % 100 == 0: log(f'{n_ + 1}/{len(H)} molecules | hits so far {len(rows):,}')
R = pd.DataFrame(rows, columns=['group', 'query', 'inchikey14', 'sim'])
for g in 'ABC':
    r = R[R.group == g]
    if len(r):
        a = r.groupby('inchikey14').agg(max_sim=('sim', 'max'), n_spectra_hit=('sim', 'size')).reset_index()
        a['best_query'] = r.loc[r.groupby('inchikey14').sim.idxmax()].set_index('inchikey14').loc[a.inchikey14, 'query'].values
    else: a = pd.DataFrame(columns=['inchikey14', 'max_sim', 'n_spectra_hit', 'best_query'])
    a['held_out_group'] = a.inchikey14.map(G); a.to_parquet(f'{OUT}/nbr_spec_{g}.parquet', index=False)
    nq = r['query'].nunique(); hg = H[H.group == g]
    print(f'group {g}: neighbour structures {len(a):,} (of which held-out molecules {a.held_out_group.notna().sum()}) | queries with >= 1 neighbour {nq}/{len(hg)} '
          f'| by vset: ' + ', '.join(f'{v} {r[r["query"].isin(hg[hg.vset == v].inchikey14)].inchikey14.nunique():,} structures from {r[r["query"].isin(hg[hg.vset == v].inchikey14)]["query"].nunique()}/{(hg.vset == v).sum()} queries' for v in ('tims', 'np', 'npex')), flush=True)
sets = {g: set(pd.read_parquet(f'{OUT}/nbr_spec_{g}.parquet').inchikey14) for g in 'ABC'}
print(f'overlap AB {len(sets["A"] & sets["B"]):,} AC {len(sets["A"] & sets["C"]):,} BC {len(sets["B"] & sets["C"]):,} | union {len(sets["A"] | sets["B"] | sets["C"]):,}')
for th in (0.75, 0.8, 0.9): print(f'  at > {th}: ' + ', '.join(f'{g} {(R[(R.group == g) & (R.sim > th)].inchikey14.nunique()):,}' for g in 'ABC'))
log('done')
