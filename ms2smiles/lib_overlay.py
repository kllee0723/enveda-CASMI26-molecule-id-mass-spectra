"""(11-20 user "1，冒烟，lb预期": e2e-alone 0.430 line + midx-style library use; local estimate lib_e2e_midx.py v7C +0.044) Library overlay on a
finished submission.csv (';'-joined SMILES lists), midx-style:
  internal = competition train.parquet: per molecule the library rows within 10 ppm of the median query neutral mass, same ion mode; GLACIER
    entropy similarity (gl_runner prep_spectrum + entropy_sim, as own_v4ab_lib.py), lib[ik14] = max over query x library spectra.
    lib_max >= GATE (0.87): ranks 2-25 re-scored 1/(3+rank) + SPEC_W (0.05) x [candidate is a library structure] (midx Variant M);
    lib_max >= LOCK (0.90): the best library structure to rank 1 (inserted if absent).
  external = extlib (takumuhata) + MassBank harmonized (non-CASMI), verbatim apex-extlib matching (precursor 10 ppm + 0.002 Da, same ion mode,
    sqrt cosine >= TAU 0.80 with >= 4 matched peaks, one-to-one) + the SUBMISSION.md mass check (reference mono mass from ext_mass.parquet / MassBank
    exact_mass, else RDKit; > 10 ppm from the query neutral mass -> skipped; unknown -> allowed) -> reference structure to rank 1 unless lib_max >= LOCK.
Lists are cut to 25 after insertion; identity by InChIKey-14 (RDKit). Local validation: --drop_ik14 / --drop_pairs apply own_v4ab_lib.py's test-like removal.
  python lib_overlay.py --test T --sub IN.csv --out OUT.csv --train TRAIN --ext EXTDIR --mb MB.parquet --glr gl_runner.py [--drop_json D.json]"""
import argparse, collections, importlib.util, json, sys, time
from multiprocessing import Pool
import numpy as np, pandas as pd, pyarrow.parquet as pq

AD = {'[M+H]+': (1, -1.007276), '[M+NH4]+': (1, -18.033823), '[M+Na]+': (1, -22.989218), '[M+K]+': (1, -38.963158),
      '[M-H2O+H]+': (1, -1.007276 + 18.010565), '[M+H-H2O]+': (1, -1.007276 + 18.010565), '[M-2H2O+H]+': (1, -1.007276 + 36.02113),
      '[M+H-2H2O]+': (1, -1.007276 + 36.02113), '[M]+': (1, 0.000549), '[M-H]-': (1, 1.007276), '[M-H2O-H]-': (1, 1.007276 + 18.010565),
      '[M-H-H2O]-': (1, 1.007276 + 18.010565), '[M+CH2O2-H]-': (1, 1.007276 - 46.005479), '[M+HCOO]-': (1, 1.007276 - 46.005479),
      '[M+Cl]-': (1, -34.969402), '[M+CH3COO]-': (1, 1.007276 - 60.021129), '[M+C2H4O2-H]-': (1, 1.007276 - 60.021129), '[M]-': (1, -0.000549)}
NORM = {'[M+HCOO]-': '[M+CH2O2-H]-', '[M+H-H2O]+': '[M-H2O+H]+', '[M+H-2H2O]+': '[M-2H2O+H]+', '[M-H-H2O]-': '[M-H2O-H]-'}


def nmass(prec, adduct):
    a = AD.get(str(adduct)); return float(prec) + a[1] if a else np.nan


def k14(s):
    from rdkit import Chem, RDLogger; RDLogger.DisableLog('rdApp.*')
    try: m = Chem.MolFromSmiles(str(s)); return Chem.MolToInchiKey(m)[:14] if m is not None else ''
    except Exception: return ''


def mono(s):
    from rdkit import Chem, RDLogger; from rdkit.Chem.Descriptors import ExactMolWt; RDLogger.DisableLog('rdApp.*')
    try: m = Chem.MolFromSmiles(str(s)); return float(ExactMolWt(m)) if m is not None else np.nan
    except Exception: return np.nan


def cosine(qm, qi, rm, ri, tol=0.015):   # verbatim apex-extlib calc_cosine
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


R = None


def ext_search(args):
    mid, qs = args; best = (0.0, -1)
    for q in qs:
        tol = q['prec'] * 10e-6 + 0.002; lo = np.searchsorted(R['prec'], q['prec'] - tol, 'left'); hi = np.searchsorted(R['prec'], q['prec'] + tol, 'right')
        for ri in range(lo, hi):
            if R['mode'][ri] != q['mode']: continue
            nm = R['nm'][ri]
            if nm == nm and q['nm'] == q['nm'] and abs(nm - q['nm']) / q['nm'] * 1e6 > 10: continue   # mass check (unknown -> allowed)
            a, b = R['ptr'][ri], R['ptr'][ri + 1]; c, n = cosine(q['mz'], q['it'], R['mz'][a:b], R['it'][a:b])
            if n >= 4 and c > best[0]: best = (c, ri)
    return mid, best


def main():
    ap = argparse.ArgumentParser()
    for k in ('test', 'sub', 'out', 'train', 'ext', 'mb', 'glr'): ap.add_argument('--' + k, required=True)
    ap.add_argument('--drop_json'); ap.add_argument('--lock', type=float, default=0.90); ap.add_argument('--gate', type=float, default=0.87)
    ap.add_argument('--spec_w', type=float, default=0.05); ap.add_argument('--tau', type=float, default=0.80); ap.add_argument('--workers', type=int, default=4)
    # (11-22 user "做" v6b; SUBMISSION.md "谱库覆盖：小加分替代硬锁") --mode bonus: no lock / no external rank-1; base top 25 + library structures with similarity >= T
    # scored 1/(3 + rank) (0-based rank; 0 when not in the base list) + D x [similarity >= T] (external hits: sqrt cosine >= T), sorted, top 25
    # (lib_rule_sweep.bonus, T 0.85, D 0.05). Default --mode lock = the previous behaviour.
    ap.add_argument('--mode', default='lock', choices=['lock', 'bonus']); ap.add_argument('--bonus_t', type=float, default=0.85); ap.add_argument('--bonus_d', type=float, default=0.05)
    a = ap.parse_args(); t0 = time.time(); global R
    sp = importlib.util.spec_from_file_location('glr', a.glr); gl = importlib.util.module_from_spec(sp); sp.loader.exec_module(gl)
    print('gl_runner numba', getattr(gl, 'HAVE_NUMBA', '?'), flush=True)
    te = pq.read_table(a.test).to_pandas(); te['nm'] = [nmass(p, ad) for p, ad in zip(te.precursor_mz, te.adduct)]
    sub = pd.read_csv(a.sub, dtype=str, keep_default_na=False)
    # ---------------------------------------------------------------- internal library
    Q = collections.defaultdict(list); QX = collections.defaultdict(list)
    for r in te.itertuples(index=False):
        mz, it = np.asarray(r.ms2_mzs, float), np.asarray(r.ms2_normalized_intensities, float)
        if len(mz): Q[str(r.molecule_id)].append((gl.prep_spectrum(dict(mz=mz, it=it, prec=float(r.precursor_mz))), str(r.ionization_mode), r.nm))
        prec = float(r.precursor_mz); ok = (mz > 0) & (it > 0) & (mz <= prec + 0.5); o = np.argsort(mz[ok])
        QX[str(r.molecule_id)].append(dict(mz=mz[ok][o], it=it[ok][o], prec=prec, mode=1 if 'pos' in str(r.ionization_mode).lower() else -1, nm=r.nm))
    tg = {m: float(np.nanmedian([q[2] for q in v])) for m, v in Q.items() if np.isfinite([q[2] for q in v]).any()}
    L = pq.read_table(a.train, columns=['inchikey14', 'ingest_lib', 'normalized_smiles', 'precursor_mz', 'adduct', 'ionization_mode']).to_pandas()
    L['nm'] = [nmass(p, ad) for p, ad in zip(L.precursor_mz, L.adduct)]; L['row'] = np.arange(len(L)); L = L[np.isfinite(L.nm.values)]
    if a.drop_json:
        d = json.load(open(a.drop_json)); da = set(d['ik14']); dp = {tuple(x) for x in d['pairs']}
        L = L[~L.inchikey14.isin(da)]; L = L[~pd.Series(list(zip(L.inchikey14, L.ingest_lib)), index=L.index).isin(dp)]
    L = L.sort_values('nm'); nmv = L.nm.values; keep = np.zeros(len(L), bool)
    for x in tg.values(): keep[np.searchsorted(nmv, x * (1 - 1e-5)):np.searchsorted(nmv, x * (1 + 1e-5), 'right')] = True
    L = L[keep]; pk = pq.read_table(a.train, columns=['ms2_mzs', 'ms2_normalized_intensities']).take(L.row.values).to_pandas()
    L['spec'] = [gl.prep_spectrum(dict(mz=m, it=i, prec=p)) for m, i, p in zip(pk.ms2_mzs, pk.ms2_normalized_intensities, L.precursor_mz.values)]
    nmv = L.nm.values; LIB, LSMI = {}, dict(zip(L.inchikey14, L.normalized_smiles))
    for mid, x in tg.items():
        lo, hi = np.searchsorted(nmv, x * (1 - 1e-5)), np.searchsorted(nmv, x * (1 + 1e-5), 'right'); best = {}
        for j in range(lo, hi):
            lk, lm, (cm, cp) = L.inchikey14.values[j], L.ionization_mode.values[j], L.spec.values[j]
            for (qm, qp), mode, _ in Q[mid]:
                if mode != lm: continue
                s = gl.entropy_sim(qm, qp, cm, cp, gl.TOL, gl.PPM)
                if s > best.get(lk, -1): best[lk] = s
        LIB[mid] = best
    print(f'internal: library rows in windows {len(L):,} | molecules with lib_max >= {a.gate} {sum(max(v.values(), default=0) >= a.gate for v in LIB.values())}, '
          f'>= {a.lock} {sum(max(v.values(), default=0) >= a.lock for v in LIB.values())} ({time.time() - t0:.0f}s)', flush=True)
    # ---------------------------------------------------------------- external library
    import glob, os
    mode, prec, nm, smi, MZ, IT = [], [], [], [], [], []
    meta = pd.read_parquet(os.path.join(a.ext, 'ext_meta.parquet'))
    # (12-11 rule 750330) external library must carry provenance; NIST-derived rows (e.g. GNPS-NIST14-MATCHES) are dropped.
    # takumuhata/casmi26-extlib (no source_library column, contains all 117 GNPS-NIST14-MATCHES rows) is refused here.
    assert 'source_library' in meta.columns, f'external library without source_library refused (rule 750330): {a.ext}'
    _nist = meta.source_library.astype(str).str.contains('NIST', case=False); meta = meta[~_nist]
    print(f'external library: {len(meta):,} rows after dropping {int(_nist.sum())} NIST-derived rows (rule 750330)', flush=True)
    _emp = os.path.join(a.ext, 'ext_mass.parquet')   # gnps-full has no ext_mass.parquet: mono masses from SMILES below
    em = pd.read_parquet(_emp) if os.path.exists(_emp) else pd.DataFrame({'inchikey14': [], 'mono_mass': []})
    emm = dict(zip(em.inchikey14, em.mono_mass)); mz_all = np.load(os.path.join(a.ext, 'ext_mz.npy'), mmap_mode='r', allow_pickle=True); in_all = np.load(os.path.join(a.ext, 'ext_in.npy'), mmap_mode='r', allow_pickle=True)
    need = []
    for idx, r in zip(meta.index, meta.itertuples(index=False)):
        x, y = np.asarray(mz_all[idx], float), np.asarray(in_all[idx], float); k = (x > 0) & (y > 0); x, y = x[k], y[k]
        if len(x) < 3: continue
        o = np.argsort(x); mode.append(1 if 'pos' in str(r.ionization_mode).lower() else -1); prec.append(float(r.precursor_mz))
        v = emm.get(str(r.inchikey14), np.nan); nm.append(float(v) if v == v else np.nan); smi.append(str(r.normalized_smiles)); MZ.append(x[o]); IT.append(y[o])
        if not v == v: need.append(len(nm) - 1)
    mb = pd.read_parquet(a.mb, columns=['smiles', 'exact_mass', 'ion_mode', 'mzs', 'intensities', 'is_casmi_subset']); mb = mb[(~mb.is_casmi_subset.astype(bool)) & mb.smiles.notna()]
    for r in mb.itertuples(index=False):
        x, y = np.asarray(r.mzs, float), np.asarray(r.intensities, float); k = (x > 0) & (y > 0); x, y = x[k], y[k]
        if len(x) < 3: continue
        md = 1 if 'pos' in str(r.ion_mode).lower() else -1; o = np.argsort(x); mode.append(md); nm.append(float(r.exact_mass)); prec.append(float(r.exact_mass) + 1.007276 * md)
        smi.append(str(r.smiles)); MZ.append(x[o]); IT.append(y[o])
    if need:
        with Pool(a.workers) as p: ms = p.map(mono, [smi[i] for i in need], chunksize=500)
        for i, v in zip(need, ms): nm[i] = v
    o = np.argsort(prec, kind='stable')
    R = dict(prec=np.asarray(prec)[o], mode=np.asarray(mode)[o], nm=np.asarray(nm, float)[o], smi=np.asarray(smi, dtype=object)[o])
    R['mz'] = np.concatenate([MZ[i] for i in o]); R['it'] = np.concatenate([IT[i] for i in o]); R['ptr'] = np.concatenate([[0], np.cumsum([len(MZ[i]) for i in o])])
    with Pool(a.workers) as p: EXR = [(m, c, ri) for m, (c, ri) in p.map(ext_search, list(QX.items()), chunksize=4) if ri >= 0 and c >= a.tau]
    EX = {m: R['smi'][ri] for m, c, ri in EXR}; EXC = {m: float(c) for m, c, ri in EXR}
    print(f'external: references {len(o):,} | hits {len(EX)} ({time.time() - t0:.0f}s)', flush=True)
    # ---------------------------------------------------------------- re-rank
    allsmi = sorted({s for v in sub.smiles for s in str(v).split(';') if s} | set(EX.values()))
    with Pool(a.workers) as p: K = dict(zip(allsmi, p.map(k14, allsmi, chunksize=200)))
    st = collections.Counter(); out = []
    for mid, v in zip(sub.molecule_id.astype(str), sub.smiles):
        # (11-27 methane placeholder fix) drop the e2e placeholder 'C' (methane) before re-ranking; an empty list is written as 'C'
        L0 = [s for s in str(v).split(';') if s and s != 'C']; lb = LIB.get(mid, {}); lmax = max(lb.values(), default=0.0); top = list(L0)
        if a.mode == 'bonus':
            hit = {k: LSMI.get(k) for k, val in lb.items() if val >= a.bonus_t and LSMI.get(k)}   # ik14 -> library SMILES
            ext = EX.get(mid) if EXC.get(mid, 0.0) >= a.bonus_t else None
            if hit or ext:
                bk_of = lambda s: K.get(s) or k14(s); base_k = [bk_of(s) for s in L0]; cand = {}
                for i, (s, k) in enumerate(zip(L0, base_k)):
                    if k not in cand: cand[k] = [s, 1 / (3 + i)]
                for k, s in list(hit.items()) + ([(bk_of(ext), ext)] if ext else []):
                    cand.setdefault(k, [s, 0.0])
                for k in cand: cand[k][1] += a.bonus_d * ((lb.get(k, 0.0) >= a.bonus_t) or (ext is not None and k == bk_of(ext)))
                top = [v_[0] for v_ in sorted(cand.values(), key=lambda v_: -v_[1])]
                st['bonus'] += 1; st['new_top1'] += bool(L0) and bool(top) and bk_of(top[0]) != base_k[0]
            out.append(';'.join(top[:25]) or 'C'); continue
        if lmax >= a.gate and len(top) > 1:
            rest = top[1:]; sc = {s: 1 / (3 + i + 1) + a.spec_w * (K.get(s, '') in lb) for i, s in enumerate(rest)}
            top = top[:1] + sorted(rest, key=lambda s: -sc[s]); st['soft'] += top != L0
        lead = None
        if lmax >= a.lock:
            bk = max(lb, key=lb.get); lead = LSMI.get(bk); st['lock'] += 1
        elif mid in EX:
            lead = EX[mid]; st['ext'] += 1
        if lead:
            lk = K.get(lead) or k14(lead); st['new_top1'] += (K.get(top[0]) if top else None) != lk
            top = [lead] + [s for s in top if (K.get(s) or s) != lk]
        out.append(';'.join(top[:25]) or 'C')
    sub['smiles'] = out; sub.to_csv(a.out, index=False)
    print(f'library overlay: {dict(st)} | molecules {len(sub)} ({time.time() - t0:.0f}s)', flush=True)


if __name__ == '__main__':
    main()
