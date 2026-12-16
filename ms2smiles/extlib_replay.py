"""(11-14 user "测") Local replay of the external-library overlay of the 0.504 notebook (cell 24, verbatim matching: precursor m/z within
10 ppm + 0.002 Da, same ion mode, sqrt-intensity cosine (tol 0.015, one-to-one) >= TAU 0.80 with >= 4 matched peaks, best over the query's
spectra -> the reference structure goes to rank 1, inserted if absent) on eval v3, WITHOUT the library_max >= 0.90 protection (not available
locally, so every hit is counted). Sources as the notebook: A takumuhata/casmi26-extlib (adduct known), B MassBank harmonized (non-CASMI subset;
precursor assumed [M+H]+ / [M-H]-). Variants: original | + same adduct (names normalised) | + neutral-mass check (reference exact mass within
10 ppm of the query neutral mass) | both. Per variant: molecules hit, hits whose structure is the truth (inchikey14), wrong hits, and how many
hits the check removes (right / wrong).
  .venv python: python ms2smiles/extlib_replay.py"""
import sys, collections, numpy as np, pandas as pd, pyarrow.parquet as pq
from multiprocessing import Pool
sys.path[:0] = ['/home/ri/Dev/CASMI', '/home/ri/Dev/CASMI/ms2smiles']
from train_fp import neutral_mass
V3 = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/local_eval/v3/'; EXT = '/kaggle/input/datasets/takumuhata/casmi26-extlib/'; MB = '/kaggle/input/datasets/samartalwar/massbankharmonized/spectra.parquet'
NORM = {'[M+HCOO]-': '[M+CH2O2-H]-', '[M+H-H2O]+': '[M-H2O+H]+', '[M+H-2H2O]+': '[M-2H2O+H]+', '[M-H-H2O]-': '[M-H2O-H]-'}
TAU, K = 0.80, 4
def ik(s):
    from rdkit import Chem, RDLogger; RDLogger.DisableLog('rdApp.*')
    try: m = Chem.MolFromSmiles(s); return Chem.MolToInchiKey(m)[:14] if m is not None else ''
    except Exception: return ''
def calc_cosine(qm, qi, rm, ri, tol=0.015):
    if len(qm) == 0 or len(rm) == 0: return 0.0, 0
    qa, ra = np.sqrt(qi), np.sqrt(ri); qa = qa / (np.linalg.norm(qa) + 1e-12); ra = ra / (np.linalg.norm(ra) + 1e-12)
    j0 = np.searchsorted(rm, qm - tol, 'left'); j1 = np.searchsorted(rm, qm + tol, 'right')
    pairs = [(qa[i] * ra[j], i, j) for i in range(len(qm)) for j in range(j0[i], j1[i])]
    if not pairs: return 0.0, 0
    pairs.sort(reverse=True); ui, uj, s, n = set(), set(), 0.0, 0
    for p, i, j in pairs:
        if i in ui or j in uj: continue
        ui.add(i); uj.add(j); s += p; n += 1
    return float(s), n
REFS = None
def search(args):
    mid, qs = args; best = {}
    for q in qs:
        tol = q['prec'] * 10e-6 + 0.002; lo = np.searchsorted(REFS['prec'], q['prec'] - tol, 'left'); hi = np.searchsorted(REFS['prec'], q['prec'] + tol, 'right')
        for ri in range(lo, hi):
            if REFS['mode'][ri] != q['mode']: continue
            a, b = REFS['ptr'][ri], REFS['ptr'][ri + 1]; c, n = calc_cosine(q['mz'], q['it'], REFS['mz'][a:b], REFS['it'][a:b])
            if n < K: continue
            same_ad = REFS['adduct'][ri] == q['adduct']; mass_ok = bool(abs(REFS['nm'][ri] - q['nm']) / q['nm'] * 1e6 <= 10)   # unknown reference mass (nan) -> fails
            for v, ok in (('original', True), ('+adduct', same_ad), ('+mass', mass_ok), ('+both', same_ad and mass_ok)):
                if ok and c > best.get(v, (0.0, -1))[0]: best[v] = (c, ri)
    return mid, {v: x for v, x in best.items() if x[0] >= TAU}
def main():
    global REFS
    A = pd.read_csv(V3 + 'answers.csv'); truth = dict(zip(A.molecule_id, A.inchikey14)); grp = dict(zip(A.molecule_id, A.group)); tsmi = dict(zip(A.molecule_id, A.smiles))
    te = pd.read_parquet(V3 + 'test.parquet'); te['nm'] = neutral_mass(te.precursor_mz.values, te.adduct.values); Q = collections.defaultdict(list)
    for r in te.itertuples(index=False):
        m, it = np.asarray(r.ms2_mzs, float), np.asarray(r.ms2_normalized_intensities, float); prec = float(r.precursor_mz); ok = (m > 0) & (it > 0) & (m <= prec + 0.5); o = np.argsort(m[ok])
        Q[str(r.molecule_id)].append(dict(mz=m[ok][o], it=it[ok][o], prec=prec, mode=1 if 'pos' in str(r.ionization_mode).lower() else -1, adduct=str(r.adduct), nm=float(r.nm)))
    # references
    mode, prec, nm, add, key, smi, MZ, IT, ptr = [], [], [], [], [], [], [], [], [0]
    meta = pd.read_parquet(EXT + 'ext_meta.parquet'); em = pd.read_parquet(EXT + 'ext_mass.parquet')   # per-structure table (inchikey14, mono_mass): the notebook looks for
    meta['exact_mass'] = meta.inchikey14.map(dict(zip(em.inchikey14, em.mono_mass)))                     # an 'exact_mass' column, finds none and keeps every row (as here)
    mz_all, in_all = np.load(EXT + 'ext_mz.npy', mmap_mode='r', allow_pickle=True), np.load(EXT + 'ext_in.npy', mmap_mode='r', allow_pickle=True)
    for idx, r in zip(meta.index, meta.itertuples(index=False)):
        a, b = np.asarray(mz_all[idx], float), np.asarray(in_all[idx], float); k = (a > 0) & (b > 0); a, b = a[k], b[k]
        if len(a) < 3: continue
        o = np.argsort(a); mode.append(1 if 'pos' in str(r.ionization_mode).lower() else -1); prec.append(float(r.precursor_mz)); nm.append(float(r.exact_mass) if r.exact_mass == r.exact_mass else np.nan); add.append(NORM.get(str(r.adduct), str(r.adduct)))
        key.append(str(r.inchikey14)); smi.append(str(r.normalized_smiles)); MZ.append(a[o]); IT.append(b[o]); ptr.append(ptr[-1] + len(a))
    nA = len(prec)
    mb = pd.read_parquet(MB, columns=['smiles', 'exact_mass', 'ion_mode', 'mzs', 'intensities', 'is_casmi_subset']); mb = mb[(~mb.is_casmi_subset.astype(bool)) & mb.smiles.notna()]
    for r in mb.itertuples(index=False):
        a, b = np.asarray(r.mzs, float), np.asarray(r.intensities, float); k = (a > 0) & (b > 0); a, b = a[k], b[k]
        if len(a) < 3: continue
        md = 1 if 'pos' in str(r.ion_mode).lower() else -1; o = np.argsort(a); mode.append(md); nm.append(float(r.exact_mass)); prec.append(float(r.exact_mass) + 1.007276 * md)
        add.append('[M+H]+' if md == 1 else '[M-H]-'); key.append(''); smi.append(str(r.smiles)); MZ.append(a[o]); IT.append(b[o]); ptr.append(ptr[-1] + len(a))
    print(f'references: extlib {nA:,} + MassBank {len(prec) - nA:,}', flush=True)
    o = np.argsort(prec, kind='stable'); P = np.asarray(ptr)
    REFS = dict(prec=np.asarray(prec)[o], mode=np.asarray(mode)[o], nm=np.asarray(nm)[o], adduct=np.asarray(add, dtype=object)[o], key=np.asarray(key, dtype=object)[o], smi=np.asarray(smi, dtype=object)[o])
    REFS['mz'] = np.concatenate([MZ[i] for i in o]); REFS['it'] = np.concatenate([IT[i] for i in o]); REFS['ptr'] = np.concatenate([[0], np.cumsum([len(MZ[i]) for i in o])])
    with Pool(16) as p: RES = dict(p.map(search, list(Q.items()), chunksize=4))
    need = {REFS['smi'][ri] for r in RES.values() for _, ri in r.values()}   # extlib's inchikey14 column does not match its smiles (checked 11-14): always recompute
    need = sorted(need)
    with Pool(12) as p: IK = dict(zip(need, p.map(ik, need)))
    def hit_ik(ri): return IK.get(REFS['smi'][ri], '')
    print(f'\nmolecules {len(Q)} (eval v3)\n{"variant":10s} | hits | right | wrong | precision | wrong hits removed vs original | right hits removed vs original')
    base = {m: hit_ik(r['original'][1]) == truth[m] for m, r in RES.items() if 'original' in r}
    for v in ('original', '+adduct', '+mass', '+both'):
        h = {m: hit_ik(r[v][1]) == truth[m] for m, r in RES.items() if v in r}; right = sum(h.values()); wrong = len(h) - right
        rm_w = sum(1 for m, ok in base.items() if not ok and (m not in h or h[m] != ok)); rm_r = sum(1 for m, ok in base.items() if ok and m not in h)
        print(f'{v:10s} | {len(h):4d} | {right:5d} | {wrong:5d} | {right / max(len(h), 1):.3f}     | {rm_w if v != "original" else "-"} | {rm_r if v != "original" else "-"}')
    print('\nwrong original hits: adduct of the matched reference vs query, neutral-mass error (ppm):')
    for m, r in RES.items():
        if 'original' not in r or base[m]: continue
        ri = r['original'][1]; q = Q[m]; err = min(abs(REFS['nm'][ri] - x['nm']) / x['nm'] * 1e6 for x in q) if REFS['nm'][ri] == REFS['nm'][ri] else float('nan')
        print(f'  {m} {grp[m]:5s} cos {r["original"][0]:.2f} ref {REFS["adduct"][ri]:14s} mass err {err:8.1f} ppm | ref ik {hit_ik(ri)} {REFS["smi"][ri][:70]} | truth {truth[m]} {tsmi[m][:70]}')
    by = collections.Counter((grp[m], ok) for m, ok in base.items()); print('\noriginal hits by group (right, wrong):', {g: (by[(g, True)], by[(g, False)]) for g in ('tims', 'np', 'npex')})
if __name__ == '__main__': main()
