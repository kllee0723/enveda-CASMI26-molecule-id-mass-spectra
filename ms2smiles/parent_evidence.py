"""(11-30 user "② 母体谱证据 本地先做", idea from public LB 0.512 'parent-spectrum evidence') For every candidate of a local e2e list, find
"parents" = train structures one small edit away (mass difference in EDITS +-0.003 Da, Morgan-2 Tanimoto >= T_MIN, at most K per candidate),
build consensus spectra (parent: up to 6 train spectra per adduct; query: the molecule's own spectra; [M+H]+ / [M-H]- only; sqrt intensities,
0.01 Da bins, precursor region removed, 60 strongest peaks) and score the modified cosine (0.02 Da, unshifted or shifted by the precursor
difference, >= MINM matched peaks else 0). Evidence = max over parents and adducts.
LEAK GUARD: every A/B molecule (holdout.parquet) and every class-3 mask key is removed from the parent pool (the local test spectra ARE train rows).
  .venv python: python ms2smiles/parent_evidence.py GROUP RUN_DIR OUT.parquet     (GROUP A or B; RUN_DIR holds sub_final.csv)"""
import json, os, sys, time
from multiprocessing import Pool
import numpy as np, pandas as pd, pyarrow.dataset as ds
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Descriptors
RDLogger.DisableLog('rdApp.*')
G, RUN, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
L = f'/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/local_eval/eval{G}'
T_MIN, K, MINM, TOL, NPK, NSPEC = float(os.environ.get('PE_TMIN', 0.6)), 5, 4, 0.02, 60, 6
EDITS = [2.01565, 14.01565, 15.99491, 18.01056, 27.99491, 28.0313, 30.01056, 42.01056, 43.98983, 15.0109, 79.95682, 68.0626,
         162.05282, 146.05791, 132.04226, 176.03209, 44.02621, 31.98983, 56.0626, 58.00548]   # H2 CH2 O H2O CO C2H4 CH2O acetyl CO2 NH SO3 C5H8 hexose deoxyhex pentose glcA C2H4O S C4H8 C2H2O2
ADD = ('[M+H]+', '[M-H]-'); t0 = time.time(); log = lambda *x: print(f'[{time.time() - t0:.0f}s]', *x, flush=True)


def fp(m): return AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048)


def cand_info(s):
    m = Chem.MolFromSmiles(s)
    if m is None: return None
    try: return Chem.MolToInchiKey(m)[:14], Descriptors.ExactMolWt(m), fp(m)
    except Exception: return None


def consensus(specs):
    """specs: list of (mzs, ints, prec) -> (mz array, unit-norm intensity array, median precursor)."""
    acc = {}
    for mz, it, pr in specs[:NSPEC]:
        mz = np.asarray(mz, float); it = np.sqrt(np.clip(np.asarray(it, float), 0, None)); ok = mz < pr - 1.0
        mz, it = mz[ok], it[ok]
        if not len(it) or it.max() <= 0: continue
        it = it / it.max()
        for b, v in zip(np.round(mz, 2), it): acc[b] = acc.get(b, 0.0) + v
    if not acc: return None
    b = np.array(list(acc)); v = np.array(list(acc.values())); o = np.argsort(-v)[:NPK]; b, v = b[o], v[o]
    return b, v / np.linalg.norm(v), float(np.median([s[2] for s in specs[:NSPEC]]))


def modcos(q, p):
    (qm, qv, qp), (pm, pv, pp) = q, p; d = qp - pp; pairs = []
    for i, m in enumerate(qm):
        for j in np.flatnonzero((np.abs(pm - m) <= TOL) | (np.abs(pm + d - m) <= TOL)): pairs.append((qv[i] * pv[j], i, j))
    pairs.sort(reverse=True); ui, uj, s, n = set(), set(), 0.0, 0
    for v, i, j in pairs:
        if i in ui or j in uj: continue
        ui.add(i); uj.add(j); s += v; n += 1
    return s if n >= MINM else 0.0


if __name__ == '__main__':
    ans = pd.read_csv(f'{L}/answers.csv', dtype={'mask_keys': str}, keep_default_na=False)
    H = pd.read_parquet('/home/ri/Dev/CASMI/work/ms2smiles/eval_v4/holdout.parquet')
    EX = set(H[H.group.isin(['A', 'B'])].inchikey14) | {k for x in ans.mask_keys for k in x.split(';') if k} | set(ans.inchikey14)
    sub = pd.read_csv(f'{RUN}/sub_final.csv', dtype=str, keep_default_na=False)
    rows = [(m, r + 1, s) for m, L_ in zip(sub.molecule_id, sub.smiles) for r, s in enumerate(L_.split(';')[:25]) if s]
    U = sorted({s for _, _, s in rows}); log('candidates', len(rows), 'unique', len(U))
    with Pool(16) as p: CI = dict(zip(U, p.map(cand_info, U, chunksize=200)))
    from train_fp import WORK
    S = pd.read_parquet(WORK / 'structs.parquet', columns=['inchikey14', 'normalized_smiles', 'exact_mass']); S = S[~S.inchikey14.isin(EX)].reset_index(drop=True)
    sm = S.exact_mass.values; order = np.argsort(sm); sms = sm[order]
    want = {}
    for s in U:
        if CI[s] is None: continue
        _, mass, _ = CI[s]
        for e in EDITS:
            for t in (mass + e, mass - e):
                lo, hi = np.searchsorted(sms, t - 0.003), np.searchsorted(sms, t + 0.003)
                for j in order[lo:hi]: want.setdefault(int(j), None)
    log('parent pool after leak guard', len(S), '| structures in edit windows', len(want))
    idx = sorted(want)
    with Pool(16) as p: F = p.map(cand_info, S.normalized_smiles.values[idx].tolist(), chunksize=500)
    PF = {j: f for j, f in zip(idx, F) if f is not None}
    par = {}
    for s in U:
        if CI[s] is None: continue
        k0, mass, f0 = CI[s]; cj = []
        for e in EDITS:
            for t in (mass + e, mass - e):
                lo, hi = np.searchsorted(sms, t - 0.003), np.searchsorted(sms, t + 0.003)
                cj += [int(j) for j in order[lo:hi] if int(j) in PF and PF[int(j)][0] != k0]
        if not cj: continue
        T = DataStructs.BulkTanimotoSimilarity(f0, [PF[j][2] for j in cj]); best = sorted([(t, PF[j][0]) for t, j in zip(T, cj) if t >= T_MIN], reverse=True)
        par[s] = list(dict.fromkeys(k for _, k in best))[:K]
    pk = sorted({k for v in par.values() for k in v}); log('candidates with a parent', len(par), '| parent structures', len(pk))
    tb = ds.dataset('/home/ri/Dev/CASMI/data/train.parquet').to_table(columns=['inchikey14', 'adduct', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities'],
                                                                      filter=ds.field('inchikey14').isin(pk) & ds.field('adduct').isin(list(ADD))).to_pandas()
    PC = {}
    for (k, a), g in tb.groupby(['inchikey14', 'adduct']):
        c = consensus(list(zip(g.ms2_mzs, g.ms2_normalized_intensities, g.precursor_mz)))
        if c: PC[(k, a)] = c
    log('parent spectra rows', len(tb), '| consensus', len(PC))
    Q = pd.read_parquet(f'{L}/test.parquet'); QC = {}
    for (m, a), g in Q[Q.adduct.isin(ADD)].groupby(['molecule_id', 'adduct']):
        c = consensus(list(zip(g.ms2_mzs, g.ms2_normalized_intensities, g.precursor_mz)))
        if c: QC[(m, a)] = c
    out = []
    for m, r, s in rows:
        ev, npar = 0.0, len(par.get(s, []))
        for k in par.get(s, []):
            for a in ADD:
                if (m, a) in QC and (k, a) in PC: ev = max(ev, modcos(QC[(m, a)], PC[(k, a)]))
        out.append((m, r, s, CI[s][0] if CI[s] else '', round(ev, 4), npar))
    D = pd.DataFrame(out, columns=['molecule_id', 'rank', 'smiles', 'ik14', 'ev', 'n_parents']); D.to_parquet(OUT)
    log('done | candidates with ev > 0:', int((D.ev > 0).sum()), 'of', len(D), '| mean ev (>0)', round(float(D.ev[D.ev > 0].mean()), 3))
