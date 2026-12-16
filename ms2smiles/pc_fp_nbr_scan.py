"""(11-21 user "直接全库扫一遍，1200个分子，直接给出阈值0.95，0.9，0.85，各组指纹近邻的数量") Full PubChem scan of the 10k fingerprint index
(popularity-prior FingerprintIndex, 105.9M rows, sparse words) for the eval v4 A / B / C molecules (work/ms2smiles/eval_v4/holdout.parquet).
Per part: sparse words -> dense native packed bits (numba) -> GPU, unpack in chunks, Tanimoto vs all 1200 queries (native bit space; queries
taken from their own PubChem row, else RDKit raw_fingerprint[fp_bits] mapped public -> native), max over each group's 400 molecules.
Rows of the 1200 molecules themselves (by InChIKey-14) and status != 0 rows are skipped.
Out: counts per group and threshold (rows and unique InChIKey-14; same formula as the most similar query or not), overlaps between groups,
work/ms2smiles/eval_v4/nbr_fp_pc_{A,B,C}.parquet (inchikey14, max_T, best_query, same_formula) for T > 0.85.
  arc26 python: python ms2smiles/pc_fp_nbr_scan.py"""
import sys, time
import numpy as np, pandas as pd, torch
from numba import njit, prange
F = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/public_backup/datasets/dmitriigluzdov__casmi26-pubchem-popularity-prior'; sys.path.insert(0, F)
C = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi'; sys.path.insert(0, f'{C}/fpnet_cmp/v3/code')
from fingerprint_index import FingerprintIndex
from casmi import chem
OUT = '/home/ri/Dev/CASMI/work/ms2smiles/eval_v4'; TH = (0.95, 0.9, 0.85); dev = 'cuda'
t0 = time.time(); log = lambda *x: print(time.strftime('%H:%M:%S'), f'[{time.time() - t0:.0f}s]', *x, flush=True)
H = pd.read_parquet(f'{OUT}/holdout.parquet', columns=['group', 'inchikey14', 'smiles'])
fpi = FingerprintIndex(F, cache_parts=1); NBITS = fpi.spec['bits']; PB = fpi.spec['packed_bytes']
ik = np.load(f'{F}/pc_ik14.npy', mmap_mode='r'); ikd = ik.dtype
sel = fpi._array(fpi.spec['views']['public']['native_positions']).astype(np.int64)   # public bit j = native bit sel[j]
dic = fpi._array(fpi.spec['formula_dictionary']); dic_id = {(x.decode() if isinstance(x, bytes) else str(x)): i for i, x in enumerate(dic)}
# ---------------------------------------------------------------- queries (native bits)
want = np.array([k.encode() if ikd.kind == 'S' else k for k in H.inchikey14], dtype=ikd)
hit_rows = np.flatnonzero(np.isin(np.asarray(ik), want)); row_of = {}
for r in hit_rows:
    k = ik[r]; k = k.decode() if isinstance(k, bytes) else str(k); row_of.setdefault(k, int(r))
log(f'queries found in PubChem: {len(row_of)}/{len(H)}')
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
bits_pub = np.load('/kaggle/input/datasets/dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets/casmi26-v2-pool/fp_bits.npy')
Qn = np.zeros((len(H), NBITS), np.float32); QF = np.full(len(H), -1, np.int64)
for i, (k, s) in enumerate(zip(H.inchikey14, H.smiles)):
    if k in row_of:
        fp, f, st = fpi.get(np.array([row_of[k]]), view='native'); Qn[i] = np.unpackbits(fp[0], count=NBITS, bitorder=fpi.spec['bitorder'])
        QF[i] = dic_id.get(f[0].decode() if isinstance(f[0], bytes) else str(f[0]), -1)
    else:
        r = chem.raw_fingerprint(s); m = Chem.MolFromSmiles(s)
        if r is not None: Qn[i, sel] = np.asarray(r, np.float32)[bits_pub]
        if m is not None: QF[i] = dic_id.get(CalcMolFormula(m), -1)
Q = torch.as_tensor(Qn, device=dev).half(); nQ = Q.float().sum(1); G = H.group.values; GI = {g: torch.as_tensor(np.flatnonzero(G == g), device=dev) for g in 'ABC'}
EXK = set(want.tolist())
log(f'query bits: median {np.median(Qn.sum(1)):.0f}, zero {(Qn.sum(1) == 0).sum()}')


@njit(parallel=True, cache=True)
def densify(mask, woff, words, nbytes):
    n = mask.shape[0]; out = np.zeros((n, nbytes), np.uint8)
    for r in prange(n):
        k = woff[r]
        for b in range(mask.shape[1]):
            m = mask[r, b]
            if m == 0: continue
            for bit in range(8):
                if (m >> bit) & 1:
                    w = b * 8 + bit
                    if w < nbytes: out[r, w] = words[k]
                    k += 1
    return out


SH = torch.arange(7, -1, -1, device=dev, dtype=torch.uint8) if fpi.spec['bitorder'] == 'big' else torch.arange(0, 8, device=dev, dtype=torch.uint8)
HITS = {g: [] for g in 'ABC'}   # (row, maxT, best query index)
for p in range(len(fpi.parts)):
    a = fpi._part(p); D = densify(np.asarray(a['word_mask']), np.asarray(a['word_off']).astype(np.int64), np.asarray(a['words']), PB)
    ok = np.asarray(a['status']) == 0; Dg = torch.as_tensor(D, device=dev); base = int(fpi.starts[p])
    for c in range(0, len(D), 65536):
        X = ((Dg[c:c + 65536, :, None] >> SH) & 1).reshape(-1, PB * 8)[:, :NBITS].half(); nx = X.float().sum(1)
        it = (X @ Q.T).float(); T = it / (nx[:, None] + nQ[None] - it + 1e-9)
        for g in 'ABC':
            v, j = T[:, GI[g]].max(1); h = torch.nonzero(v > TH[-1]).flatten()
            if len(h):
                hc = h.cpu().numpy(); keep = ok[c + hc]
                HITS[g] += list(zip((base + c + hc[keep]).tolist(), v[h].cpu().numpy()[keep].tolist(), GI[g][j[h]].cpu().numpy()[keep].tolist()))
    del Dg
    if (p + 1) % 10 == 0: log(f'part {p + 1}/{len(fpi.parts)} | hits (T > {TH[-1]}) ' + ', '.join(f'{g} {len(HITS[g]):,}' for g in 'ABC'))
# ---------------------------------------------------------------- summarise
fid_all = None; sets = {}
for g in 'ABC':
    if not HITS[g]: sets[g] = {t: set() for t in TH}; continue
    h = pd.DataFrame(HITS[g], columns=['row', 'T', 'q']); h['inchikey14'] = [(ik[r].decode() if isinstance(ik[r], bytes) else str(ik[r])) for r in h.row]
    h = h[~h.inchikey14.isin({k.decode() if isinstance(k, bytes) else k for k in EXK})]
    fr = fpi.get(h.row.values.astype(np.int64), view='native')[1]; h['same_formula'] = [dic_id.get(f.decode() if isinstance(f, bytes) else str(f), -2) == QF[q] for f, q in zip(fr, h.q)]
    u = h.sort_values('T', ascending=False).drop_duplicates('inchikey14'); u['best_query'] = H.inchikey14.values[u.q.values]
    u[['inchikey14', 'T', 'best_query', 'same_formula']].rename(columns={'T': 'max_T'}).to_parquet(f'{OUT}/nbr_fp_pc_{g}.parquet', index=False)
    sets[g] = {t: set(u.inchikey14[u['T'] > t]) for t in TH}
    print(f'group {g}: ' + ' | '.join(f'T > {t}: {(h["T"] > t).sum():,} rows, {(u["T"] > t).sum():,} structures (same formula {(u.same_formula & (u["T"] > t)).sum():,}), queries with >= 1: {u.q[u["T"] > t].nunique()}/400' for t in TH), flush=True)
for t in TH:
    print(f'T > {t}: overlap AB {len(sets["A"][t] & sets["B"][t]):,} AC {len(sets["A"][t] & sets["C"][t]):,} BC {len(sets["B"][t] & sets["C"][t]):,} | union {len(sets["A"][t] | sets["B"][t] | sets["C"][t]):,}')
log('done')
