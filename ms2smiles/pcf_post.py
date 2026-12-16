"""(11-18 plan item 1 for the e2e-alone flow, LB 0.308) PubChem post-pass: same-formula PubChem candidates scored by the e2e model's log P.
Local (pcf_merge_eval.py with PCF_CANDS=pcfp_*): far60 +0.042 [+0.018, +0.066] (in DB 0.548 -> 0.679, class 3 0.311 -> 0.272); replication far65
minus far60 +0.029 [-0.004, +0.064].
Steps (per molecule):
  1 formulas = the prompt formulas (infer_e2e --debug_out 'formulas'; fallback: the 3 formulas with the largest tier-0 sample share in the dump);
    PubChem-tier rows within 5 ppm of each formula's mass with that formula, pooled, the top TOP by max Morgan Tanimoto (r 2, 2048) to the 5
    best e2e samples (dump rows ranked by (tier, -score))
  2 union = the e2e top 25 in sample order (submission_nodb) + these; infer_e2e --score_only --union_csv (same prompt arguments as the sampling)
  3 key = score (= 10 sample share) + 2 [in a database] + 0.25 popularity + ALPHA z(log P) over the molecule's union (dump rows + PubChem
    candidates; missing log P = the molecule's minimum), order (tier, -key), top 25. Molecules without log P keep their list.
  python pcf_post.py build|final ...   (the notebook imports it; local replay: final with an existing lp json)"""
import json, os, re
from multiprocessing import Pool
import numpy as np, pandas as pd

TOP, ALPHA, FP_TOP = 100, 3.0, 100
ALPHA = float(os.environ.get('PCF_ALPHA', ALPHA))   # (12-05) local log P weight scan only; default 3.0 unchanged
EM = {'C': 12.0, 'H': 1.0078250319, 'N': 14.0030740052, 'O': 15.9949146221, 'S': 31.97207069, 'P': 30.97376151, 'F': 18.99840320, 'Cl': 34.96885271,
      'Br': 78.9183376, 'I': 126.904468, 'Si': 27.9769265327, 'B': 11.0093055, 'Se': 79.9165196, 'Na': 22.98976966, 'K': 38.9637069}
_A = {}


def fmass(f):
    return sum(EM[e] * (int(n) if n else 1) for e, n in re.findall(r'([A-Z][a-z]?)(\d*)', f))


def ranked(rows):
    return sorted(rows, key=lambda r: (r[2], -float(r[3])))


def formulas_of(m, dbg, rows):
    fl = [f for f in str(dbg.get(m) or '').split(';') if f]
    if fl:
        return fl[:3]
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    w = {}
    for r in rows:
        if r[2] != 0: continue
        mm = Chem.MolFromSmiles(r[1])
        if mm is not None: f = CalcMolFormula(mm); w[f] = w.get(f, 0.0) + float(r[3])
    return [f for f, _ in sorted(w.items(), key=lambda kv: -kv[1])[:3]]


def _init(paths):
    _A.update(mass=np.load(paths['mass'], mmap_mode='r'), off=np.load(paths['off'], mmap_mode='r'), smi=np.load(paths['smi'], mmap_mode='r'),
              ik=np.load(paths['ik'], mmap_mode='r'))


def _cands(job):
    m, fl, refs = job
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    RDLogger.DisableLog('rdApp.*'); G = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    ref = [G.GetFingerprint(x) for x in (Chem.MolFromSmiles(s) for s in refs) if x is not None]
    mass, off, smi, ik = _A['mass'], _A['off'], _A['smi'], _A['ik']; c = {}
    for f in fl:
        try: w = fmass(f)
        except KeyError: continue
        a, b = np.searchsorted(mass, w * (1 - 5e-6)), np.searchsorted(mass, w * (1 + 5e-6), 'right')
        for r in range(a, b):
            v = ik[r]; k = v.decode() if isinstance(v, bytes) else str(v)
            if k in c: continue
            x = bytes(smi[int(off[r]):int(off[r + 1])]).decode(); mm = Chem.MolFromSmiles(x)
            if mm is None or CalcMolFormula(mm) != f: continue
            c[k] = (x, max(DataStructs.BulkTanimotoSimilarity(G.GetFingerprint(mm), ref)) if ref else 0.0)
    return m, [[k, x] for k, (x, s) in sorted(c.items(), key=lambda kv: -kv[1][1])[:TOP]]


def _init10k(paths):
    """(11-19 user "改": unified 10k fingerprint) formula index built from the popularity-prior FingerprintIndex's own per-row formula ids
    (20,000 / 20,000 rows equal to RDKit CalcMolFormula; about 21 s for 105.9M rows) + seed fingerprints = casmi.chem.raw_fingerprint[fp_bits]
    (the 'public' view of that index). Done in the parent so the forked workers share it."""
    import sys as _s
    _s.path.insert(0, paths['fpi']); from fingerprint_index import FingerprintIndex
    fpi = FingerprintIndex(paths['fpi'], cache_parts=2); fid = []
    for i in range(len(fpi.parts)): fid.append(np.asarray(fpi._part(i)['formula_ids']).astype(np.int32))
    fid = np.concatenate(fid); names = [x.decode() if isinstance(x, bytes) else str(x) for x in fpi._array(fpi.spec['formula_dictionary'])]
    off = np.zeros(len(names) + 1, np.int64); np.cumsum(np.bincount(fid, minlength=len(names)), out=off[1:])
    _A.update(fpi=fpi, fid_off=off, fid_rows=np.argsort(fid, kind='stable').astype(np.int32), fname={f: i for i, f in enumerate(names)},
              bits=np.load(paths['bits']), code=paths['code'], vbo=fpi.spec['views']['public']['bitorder'])


def _cands10k(job):
    m, fl, refs = job[:3]; zq = job[3] if len(job) > 3 else None   # (11-21) zq = FPNet query fingerprint -> + top FP_TOP by f . z (candidate union)
    zq = None if zq is None else np.asarray(zq, np.float32)
    import sys as _s
    if _A['code'] not in _s.path: _s.path.insert(0, _A['code'])
    from casmi import chem
    off, smi, ik, bits = _A['off'], _A['smi'], _A['ik'], _A['bits']; nb = len(bits)
    S = [np.asarray(r)[bits].astype(np.float32) for r in (chem.raw_fingerprint(x) for x in refs) if r is not None]
    c = {}
    for f in fl:
        j = _A['fname'].get(f)
        if j is None: continue
        rows = _A['fid_rows'][_A['fid_off'][j]:_A['fid_off'][j + 1]]
        if not len(rows): continue
        sim = np.zeros(len(rows), np.float32); fz = np.full(len(rows), -np.inf, np.float32)
        if S or zq is not None:
            for a in range(0, len(rows), 20000):
                rr = rows[a:a + 20000]; pk, _, st = _A['fpi'].get(rr)
                X = np.unpackbits(pk, axis=1, count=nb, bitorder=_A['vbo']).astype(np.float32); nx = X.sum(1)
                if S: R = np.stack(S); it = X @ R.T; sim[a:a + len(rr)] = (it / (nx[:, None] + R.sum(1)[None, :] - it + 1e-9)).max(1) * (st == 0)
                if zq is not None: fz[a:a + len(rr)] = np.where(st == 0, X @ zq, -np.inf)
        for r, sv, fv in zip(rows, sim, fz):
            v = ik[r]; k = v.decode() if isinstance(v, bytes) else str(v)
            if k not in c: c[k] = [int(r), float(sv), float(fv)]
            else:
                if sv > c[k][1]: c[k][0], c[k][1] = int(r), float(sv)
                c[k][2] = max(c[k][2], float(fv))
    top = [k for k, _ in sorted(c.items(), key=lambda kv: -kv[1][1])[:TOP]]
    if zq is not None:   # union (as the local eval): Tanimoto top TOP + the FPNet f . z top FP_TOP not already in it
        sel = set(top); top += [k for k in [kk for kk, v in sorted(c.items(), key=lambda kv: -kv[1][2]) if np.isfinite(v[2])][:FP_TOP] if k not in sel]
    return m, [[k, bytes(smi[int(off[c[k][0]]):int(off[c[k][0] + 1])]).decode()] for k in top]


def build(rows, dbg, nodb, paths, out_csv, workers=4, extra=None, fpz=None):
    """rows: dump {m: [[ik, smiles, tier, score]]}; dbg: {m: 'F1;F2;F3'}; nodb: {m: 'smi;...'} (e2e order, before the database pass);
    extra: {m: [formula, ...]} added after the e2e formulas (11-19 user "用 midx预测的分子式 + e2e 预测的前 ≤3 个分子式": formulas of the midx top 3)."""
    extra = extra or {}
    jobs = [(m, list(dict.fromkeys(formulas_of(m, dbg, v) + list(extra.get(m, [])))), [r[1] for r in ranked(v)[:5]]) + ((fpz.get(m),) if fpz else ()) for m, v in rows.items()]
    # (11-21) fpz {m: FPNet query fingerprint}: candidates = 10k-Tanimoto top TOP U FPNet f . z top FP_TOP (10k selection only)
    if paths.get('fpi') and os.path.exists(os.path.join(paths['fpi'], 'INDEX.json')):   # (11-19) unified 10k fingerprint, no RDKit on candidates
        _init(paths); _init10k(paths)
        with Pool(workers) as p: C = dict(p.map(_cands10k, jobs, chunksize=4))
    else:
        with Pool(workers, initializer=_init, initargs=(paths,)) as p: C = dict(p.map(_cands, jobs, chunksize=4))
    out = [(m, ';'.join(dict.fromkeys([s for s in str(nodb.get(m, '')).split(';') if s and s != 'C'][:25] + [x for _, x in C[m]]))) for m in C]
    pd.DataFrame(out, columns=['molecule_id', 'smiles']).to_csv(out_csv, index=False)
    return C


def adduct_req(test_df):
    """(11-20 user "没有副作用的话下次提交起作为默认"; adduct_filter_eval.py) per molecule the element constraint implied by ALL its adducts:
    [M-H2O+H]+ / [M-H2O-H]- / [M-2H2O+H]+ -> O >= 1 ; [M-H]- -> at least one of O / N / S. ([M-2H2O+H]+ O >= 2 and an [M+H]+ heteroatom rule
    were dropped: 4.1 % of library [M-2H2O+H]+ spectra have one O; 65 hydrocarbon NPs (terpenes, carotenoids) have [M+H]+ spectra.)
    Library check: 0 timsTOF spectra violate; local far60 / npex A+B: 0 truths removed, +0.000 / +0.001."""
    out = {}
    for m, g in test_df.groupby('molecule_id'):
        a = set(g.adduct.dropna().astype(str))
        out[str(m)] = (1 if a & {'[M-H2O+H]+', '[M-H2O-H]-', '[M-2H2O+H]+'} else 0, '[M-H]-' in a)
    return out


def _req_ok(smiles, req):
    if not req or not (req[0] or req[1]): return True
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*'); m = Chem.MolFromSmiles(smiles)
    if m is None: return True
    z = [a.GetAtomicNum() for a in m.GetAtoms()]
    if z.count(8) < req[0]: return False
    if req[1] and not (8 in z or 7 in z or 16 in z): return False
    return True


def _sane(smiles):
    """(11-20 user "还有没有其它类似的？") structures the test cannot have: net formal charge (no [M]+ among the 10 test adducts), radicals,
    multi-component SMILES. train.parquet: 0 of 179,943 timsTOF truths (test adducts) flagged (165 charged / 7 radicals among 269,846 of all
    instruments); local far60 / npex A+B: 0 truths, 25 / 48 candidates removed, +0.000."""
    if '.' in smiles: return False
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors
    RDLogger.DisableLog('rdApp.*'); m = Chem.MolFromSmiles(smiles)
    if m is None: return True
    return Chem.GetFormalCharge(m) == 0 and Descriptors.NumRadicalElectrons(m) == 0


def _score_key_fn():
    """casmi.chem.score_key (the metric's identity key) when the casmi code is known (_init10k sets _A['code']; on Kaggle the v3-models code),
    else None (no dedupe)."""
    if 'score_key' not in _A:
        try:
            import sys as _s
            if _A.get('code') and _A['code'] not in _s.path: _s.path.insert(0, _A['code'])
            from casmi import chem; _A['score_key'] = chem.score_key
        except Exception:
            _A['score_key'] = None
    return _A['score_key']



_VTA = {}


def _vt_window(args):
    """(11-25 VT probe) VT InChIKey-14 set within +-0.0005 Da of ms, PubChem-flagged rows skipped; None after the deadline (pool worker)."""
    vt_dir, ms, deadline = args
    import time as _t
    if deadline and _t.time() > deadline: return None
    from rdkit import Chem as _Ch, RDLogger as _RL
    _RL.DisableLog('rdApp.*')
    if vt_dir not in _VTA: _VTA[vt_dir] = [np.load(f'{vt_dir}/{n}.npy', mmap_mode='r') for n in ('vt_mass', 'vt_off', 'vt_smiles', 'vt_pc')]
    vm, vo, vs, vp = _VTA[vt_dir]; lo, hi = np.searchsorted(vm, ms - 0.0005), np.searchsorted(vm, ms + 0.0005); ks = set()
    for q in range(int(lo), int(hi)):
        if vp[q]: continue
        m2 = _Ch.MolFromSmiles(bytes(vs[int(vo[q]):int(vo[q + 1])]).decode())
        if m2 is not None: ks.add(_Ch.MolToInchiKey(m2)[:14])
    return ks


def vt_flags(smis, vt_dir, deadline=None, workers=1):
    """(11-25 VT probe) SMILES whose InChIKey-14 is in the 0.509 virtual natural-product table (ishankarnick/casmi26-vt0) within +-0.0005 Da of the
    candidate's exact mass, rows flagged PubChem (vt_pc) skipped -> set of those SMILES (same rule as evalA_sweep.py SWEEP_VT; one window per mass
    rounded to 1e-4, centred on the first candidate of that rounding). Windows in a fork pool of `workers`; windows after the deadline count empty."""
    from rdkit import Chem as _Ch, RDLogger as _RL
    from rdkit.Chem import Descriptors as _De
    _RL.DisableLog('rdApp.*')
    kc, rep = {}, {}
    for s in dict.fromkeys(smis):
        mm = _Ch.MolFromSmiles(s)
        if mm is None: continue
        k, ms = _Ch.MolToInchiKey(mm)[:14], _De.ExactMolWt(mm); r = round(ms, 4); kc[s] = (k, r); rep.setdefault(r, ms)
    rs = list(rep); jobs = [(vt_dir, rep[r], deadline) for r in rs]
    if workers > 1:
        import multiprocessing as _mp
        with _mp.get_context('fork').Pool(workers) as P: res = P.map(_vt_window, jobs, chunksize=8)
    else:
        res = [_vt_window(j) for j in jobs]
    win = {r: (x or set()) for r, x in zip(rs, res)}
    return {s for s, (k, r) in kc.items() if k and k in win[r]}


SPELLFIX = os.environ.get('E2E_PCF_SPELLFIX', '0') == '1'
HM_MULT = float(os.environ.get('E2E_HM_MULT', '1.25'))   # (12-08 user "改") share + main log P terms x HM_MULT for HM_MOLS; A +0.0024 / B +0.0005 (pcf stage, erran_mid terms replay)
GL_SFLOOR = float(os.environ.get('PCF_GL_SFLOOR', '0'))   # (12-09 /goal) floor on the GLACIER cosine std inside a molecule (0 = off, unchanged)
GL_ZCAP = float(os.environ.get('PCF_GL_ZCAP', '0'))       # (12-09 /goal) upper cap on the GLACIER z (0 = off, unchanged)
HM_MOLS = set()   # molecules with an [M-H]- spectrum and no [M+H]+ spectrum, set by the caller: pcf_post.HM_MOLS = pcf_post.hm_molecules(test_df)


def hm_molecules(test_df):
    """(12-08) molecule ids with an [M-H]- spectrum and no [M+H]+ spectrum (local A/B: 36 / 26 of 400, MRR 0.42 / 0.57)."""
    g = test_df.groupby('molecule_id').adduct.apply(lambda a: '[M-H]-' in set(a) and '[M+H]+' not in set(a))
    return {str(m) for m, v in g.items() if v}


SHARE_MULT = float(os.environ.get('PCF_SHARE_MULT', '1.0'))   # (12-04) local test only; 1.0 = unchanged   # (12-02) score lookups fall back to the PubChem spelling of a sampled structure (see final)


def _final(rows, C, lp, db, top=25, kn=None, w_kn=0.0, kn_k=10, top_out=None, gl=None, beta=0.0, req=None, fp=None, w_fp=0.0, fp_gate=9.9, lp2=None, w_lp2=0.0, flat_db=0.0, vt=None, w_vt=0.0, lps=None):
    """db: {ik: popularity} for database members (db_rerank.lookup). -> {m: 'smi;...'} for molecules with log P, stats.
    gl / beta (11-19 user "准备，冒烟"): {m: {smiles: GLACIER cosine or None}} (gl_cos_kaggle.py); key + beta z(cos) over the molecule's scored
    candidates, unscored -> the molecule minimum (gl_variants_eval.py: + 0.5..1 z(cos) over improvement 1 on npex A+B)."""
    out, st = {}, dict(scored=0, new_top1=0, pubchem_top1=0, pubchem_in25=0)
    for m, v in rows.items():
        L = lp.get(m)
        if not L: continue
        c = {}; ALT = {}
        for k, s, tier, sc in v: c[k] = [s, tier, float(sc), L.get(s)]
        for k, s in C.get(m, []):
            if k not in c: c[k] = [s, 0, 0.0, L.get(s)]
            elif SPELLFIX and s != c[k][0]: ALT.setdefault(k, []).append(s)   # (12-02) same structure, the PubChem spelling the scores were computed on

        def _get(D, k):   # (12-02 SPELLFIX) the candidate's score under any of its spellings: sampled first, then the PubChem ones
            val = D.get(c[k][0])
            if val is None and SPELLFIX:
                for s2 in ALT.get(k, ()):
                    val = D.get(s2)
                    if val is not None: break
            return val
        if SPELLFIX:
            for k in c:
                if c[k][3] is None: c[k][3] = _get(L, k)
        if True:   # (11-20) adduct-implied element constraints (req) + impossible structures (_sane); keep all if nothing passes
            okk = [k for k in c if _sane(c[k][0]) and (not req or _req_ok(c[k][0], req.get(m)))]
            if okk and len(okk) < len(c): st['filtered'] = st.get('filtered', 0) + len(c) - len(okk); c = {k: c[k] for k in okk}
        ks = list(c); x = np.array([c[k][3] if c[k][3] is not None else np.nan for k in ks], float)
        x = np.where(np.isfinite(x), x, np.nanmin(x) if np.isfinite(x).any() else 0.0); zx = (x - x.mean()) / (x.std() + 1e-9) if len(x) > 1 else x * 0
        shs = np.array([c[k][2] for k in ks], float)   # 10 x sample share
        if flat_db:   # (11-22 v6b, SUBMISSION.md "库内候选采样占比压平 B") in-database candidates' shares ** flat_db, rescaled to their total; others unchanged
            mk = np.array([(k in db) and c[k][2] > 0 for k in ks])
            if mk.sum() >= 2:
                s0 = shs[mk] / 10.0; s1 = s0 ** flat_db; shs[mk] = 10.0 * s1 * (s0.sum() / s1.sum()); st['flat'] = st.get('flat', 0) + 1
        if SHARE_MULT != 1.0: shs = shs * SHARE_MULT   # (12-04 pooled-sampling test) sample-share term x mult (10 x share -> 10 mult x share)
        _hmf = HM_MULT if (HM_MULT != 1.0 and str(m) in HM_MOLS) else 1.0   # (12-08) [M-H]- without [M+H]+: share and main log P x HM_MULT
        if _hmf != 1.0: shs = shs * _hmf; zx = zx * _hmf; st['hm'] = st.get('hm', 0) + 1
        key = np.array([shs[i] + 2.0 * (k in db) + 0.25 * db.get(k, 0.0) for i, k in enumerate(ks)]) + ALPHA * zx
        _dbg = os.environ.get('PCF_DEBUG') in (m, '*')   # (12-02) per-candidate term breakdown for one molecule (written below; ranking unchanged); (12-06) '*' = every molecule, one JSON line each (PCF_DEBUG_OUT, appended)
        _cgl = np.zeros(len(ks)); _cfp = np.zeros(len(ks))
        if w_vt and vt:   # (11-25 VT probe) + w_vt for candidates in the 0.509 virtual NP table and not in PubChem (vt_flags)
            vv = np.array([(k in vt.get(m, ())) if isinstance(vt, dict) else (c[k][0] in vt) for k in ks], float); key = key + w_vt * vv; st['vt'] = st.get('vt', 0) + int(vv.sum())   # (12-05) vt may be {molecule: set of ik14} (edit-reachable bonus)
        L2 = (lp2 or {}).get(m)
        if w_lp2 and L2:   # (11-21 user "12层也做logp打分，但权重低于mix4的logp") second model's log P, z over the molecule's candidates, missing -> its minimum
            y = np.array([(lambda _v: np.nan if _v is None else _v)(_get(L2, k)) for k in ks], float)
            if np.isfinite(y).sum() >= 2:
                y = np.where(np.isfinite(y), y, np.nanmin(y)); key = key + w_lp2 * (y - y.mean()) / (y.std() + 1e-9); st['lp2'] = st.get('lp2', 0) + 1
        for _li, (_LD, _lw) in enumerate(lps or []):   # (12-04 dreams24 main) any number of further models' log P, each its own weight; z over the molecule's candidates, missing -> its minimum
            LX = (_LD or {}).get(m)
            if _lw and LX:
                y = np.array([(lambda _v: np.nan if _v is None else _v)(_get(LX, k)) for k in ks], float)
                if np.isfinite(y).sum() >= 2:
                    y = np.where(np.isfinite(y), y, np.nanmin(y)); key = key + _lw * (y - y.mean()) / (y.std() + 1e-9); st[f'lpx{_li}'] = st.get(f'lpx{_li}', 0) + 1
        G = (gl or {}).get(m)
        if beta and G:
            g = np.array([(lambda _v: np.nan if _v is None else _v)(_get(G, k)) for k in ks], float)
            if np.isfinite(g).sum() >= 2:
                zg = (g - np.nanmean(g)) / max(np.nanstd(g) + 1e-9, GL_SFLOOR); zg = np.where(np.isfinite(zg), zg, np.nanmin(zg))
                if GL_ZCAP: zg = np.minimum(zg, GL_ZCAP)   # (12-09) degenerate cosines (all ~equal) -> one candidate z ~19 (A0385); both default off
                key = key + beta * zg; st['gl'] = st.get('gl', 0) + 1; _cgl = beta * zg
        F = (fp or {}).get(m)
        top_share = max([c[k][2] for k in c if c[k][2] > 0], default=0.0) / 10.0   # dump score = 10 x sample share
        if w_fp and F and top_share <= fp_gate:   # (11-21) + w_fp z(FPNet f . z) for low-confidence molecules only (fptt_grid.py: far60 gate 0.2 w 2 +0.018)
            g = np.array([(lambda _v: np.nan if _v is None else _v)(_get(F, k)) for k in ks], float)
            if np.isfinite(g).sum() >= 2:
                zg = (g - np.nanmean(g)) / (np.nanstd(g) + 1e-9); zg = np.where(np.isfinite(zg), zg, np.nanmin(zg)); key = key + w_fp * zg; st['fp'] = st.get('fp', 0) + 1; _cfp = w_fp * zg
        o_all = np.lexsort((-key, np.array([c[k][1] for k in ks])))
        if _dbg:
            _pos = {int(i): r + 1 for r, i in enumerate(o_all)}
            _rec = [dict(key14=ks[i], smiles=c[ks[i]][0], pos=_pos[i], tier=int(c[ks[i]][1]), total=float(key[i]), share=float(shs[i]), indb=2.0 * (ks[i] in db),
                         pop=0.25 * db.get(ks[i], 0.0), lp=float(ALPHA * zx[i]), gl=float(_cgl[i]), fp=float(_cfp[i]), top_share=top_share, sampled=c[ks[i]][2] > 0)
                     for i in range(len(ks))]
            for r_ in _rec: r_['other'] = r_['total'] - (r_['share'] + r_['indb'] + r_['pop'] + r_['lp'] + r_['gl'] + r_['fp'])   # (12-06) lp2 / lps / vt terms
            if os.environ.get('PCF_DEBUG') == '*':
                with open(os.environ['PCF_DEBUG_OUT'], 'a') as _f: _f.write(json.dumps({'m': m, 'cands': _rec}) + '\n')
            else: json.dump(_rec, open(os.environ.get('PCF_DEBUG_OUT', f'/tmp/pcf_debug_{m}.json'), 'w'))
        if top_out is not None: top_out[m] = [[ks[i], c[ks[i]][0]] for i in o_all[:kn_k]]   # (12-06 knn) the pre-knn top K for knn_support.py
        KN = (kn or {}).get(m)
        if w_kn and KN:   # (12-06 knn) + w_kn z(neighbour real-spectrum support) over the top kn_k (unscored -> the z minimum); ERROR_ANALYSIS 10c
            ix = o_all[:kn_k]; g = np.array([(lambda _v: np.nan if _v is None else _v)(KN.get(ks[i])) for i in ix], float)
            if np.isfinite(g).sum() >= 2:
                zg = (g - np.nanmean(g)) / (np.nanstd(g) + 1e-9); zg = np.where(np.isfinite(zg), zg, np.nanmin(zg)); key = np.asarray(key, float).copy(); key[ix] = key[ix] + w_kn * zg
                st['kn'] = st.get('kn', 0) + 1; o_all = np.lexsort((-key, np.array([c[k][1] for k in ks])))
        kf = _score_key_fn()   # (11-20) dedupe by the scorer's own key (tautomer / stereo spellings of one structure), fill up to top
        if kf is None: o = o_all[:top]
        else:
            o, seen = [], set()
            for i in o_all:
                try: sk = kf(c[ks[i]][0]) or ks[i]
                except Exception: sk = ks[i]
                if sk in seen: st['dedup'] = st.get('dedup', 0) + 1; continue
                seen.add(sk); o.append(i)
                if len(o) == top: break
        lst = [c[ks[i]][0] for i in o]; out[m] = ';'.join(lst); st['scored'] += 1
        base = ranked(v)[0][0] if v else None; st['new_top1'] += ks[o[0]] != base
        sampled = {r[0] for r in v}; st['pubchem_top1'] += ks[o[0]] not in sampled; st['pubchem_in25'] += sum(ks[i] not in sampled for i in o)
    return out, st


def final(*args, kn_fn=None, w_kn=0.0, kn_k=10, **kw):
    """(12-06 knn) two passes when kn_fn is given: pass 1 = the usual ranking, collecting each molecule's top kn_k [key14, smiles];
    kn = kn_fn(top) ({m: {key14: s}}, knn_support.py); pass 2 adds w_kn z(s) over that top kn_k. kn_fn failing / empty -> pass 1's result."""
    if kn_fn is None or not w_kn: return _final(*args, **kw)
    top = {}; r1 = _final(*args, kn_k=kn_k, top_out=top, **kw)
    try: kn = kn_fn(top)
    except Exception as e:
        print('knn FAILED (pcf unchanged):', repr(e), flush=True); return r1
    if not kn: return r1
    r2 = _final(*args, kn=kn, w_kn=w_kn, kn_k=kn_k, **kw); r2[1]['kn_changed_top1'] = sum(r1[0].get(m, '').split(';')[0] != v.split(';')[0] for m, v in r2[0].items())
    return r2
