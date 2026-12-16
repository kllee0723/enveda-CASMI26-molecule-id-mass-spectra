"""(11-16 own pipeline, user "倾向于先提交一个A：w 1.0 b 0.5") FPNet sim3 (LB 0.371 notebook, identical logits) + candidates merged with PubChem:
candidates = public pool within 10 ppm of the neutral mass (30 ppm when empty) UNION PubChem tier rows within 10 ppm (popularity-prior
fingerprint index, native bits -> public order), distinct InChIKey-14; score = z(f.z) + W_POP z(log1p lsid) + B_POOL [in pool]
(z over the molecule's candidates; popularity 0 for keys without a PubChem row in the window). Local v4ab (own_v4ab_merge.py): npex 0.920,
all 0.336 (FPNet alone: 0.622 / 0.264). No midx, no F2, no library search.
(11-16 node B, user "冒烟，提交" after own_v4ab_popgrid.py) Two-step score:
  rank 1:     s = z(f.z) + B_POOL [in pool] + LIB_LAM * max(libsim - LIB_FLOOR, 0), the library bonus only for the library top-1 structure when it
              leads the 2nd library structure by >= LIB_DELTA (libsim = max entropy similarity, GLACIER gl_runner prep_spectrum / entropy_sim,
              between the query spectra and the train.parquet library spectra of that structure, 10 ppm, same ion mode)
  ranks 2-25: s + W_POP * min(log1p(lsid), 10) / 10   (W_POP 0 = no popularity)
Local v4ab (W_POP 0, floor 0.7, lam 5, delta 0.05): all 0.495 / npex 0.581 / class 1 0.814 (FPNet alone 0.264 / 0.622 / 0.799).
LIB_DROP (local reproduction only): csv inchikey14,lib of library rows to hide (lib '*' = every library), the test-like removal of own_v4ab_lib.py.
  python fpnet_pcmerge.py <input root> <output csv> [limit]      env W_POP (0), B_POOL (0.5), LIB_LAM (5), LIB_FLOOR (0.7), LIB_DELTA (0.05)
"""
import glob, hashlib, json, os, sys, time
import numpy as np, pandas as pd

ROOT, OUT = sys.argv[1], sys.argv[2]
LIMIT = int(sys.argv[3]) if len(sys.argv) > 3 else 0
W_POP, B_POOL = float(os.environ.get('W_POP', '0')), float(os.environ.get('B_POOL', '0.5'))
W_E2E, E2E_DUMP = float(os.environ.get('W_E2E', '0')), os.environ.get('E2E_DUMP', '')
# (11-18 node D, own_b_c3fuse.py) class-3 insertion (C3_TAU 0.20 chosen): e2e top 1 with sample share >= C3_TAU that is not a candidate (pool UNION PubChem UNION library)
# -> the first C3_K e2e samples that are not candidates go to rank C3_POS; C3_TAU 0 = off. v4ab (v7 stand-in, tau 0.20): +0.035 on top of the fingerprint term, +0.069 vs B
C3_TAU, C3_K, C3_POS = float(os.environ.get('C3_TAU', '0')), int(os.environ.get('C3_K', '1')), int(os.environ.get('C3_POS', '1'))
E2E_ROWS = {}   # mid -> [(key, smiles, share)] in dump order (filled by e2e_logits)
# (11-19 node D + log P, user "先本地准备"; nodeD_lp_eval.py v4ab: banded W (0.25, 0.5, 1.0) + alpha 1 = +0.028, even +0.027 / odd +0.030)
#   PCM_TOPN_OUT: csv molecule_id,smiles = the top PCM_TOPN (100) by B + W z(e) plus the e2e top 25 (the set to score by e2e log P)
#   LP_FILE: comma-separated lp.json files {m: {smiles: log P}} -> score += LP_ALPHA (1.0) z(log P) over the molecule's candidates (unscored -> minimum)
#   W_BAND: 'w0,w1,w2' replaces W_E2E by e2e top-1 share band (<= 0.05 / <= 0.2 / >)
PCM_TOPN_OUT, PCM_TOPN = os.environ.get('PCM_TOPN_OUT', ''), int(os.environ.get('PCM_TOPN', '100'))
LPD = {}
for _f in [x for x in os.environ.get('LP_FILE', '').split(',') if x]:
    if os.path.exists(_f): LPD.update(json.load(open(_f)))
LP_ALPHA = float(os.environ.get('LP_ALPHA', '1.0')); W_BAND = [float(x) for x in os.environ.get('W_BAND', '').split(',') if x]
TOPN_ROWS = {}
LIB_LAM, LIB_FLOOR, LIB_DELTA = float(os.environ.get('LIB_LAM', '5')), float(os.environ.get('LIB_FLOOR', '0.7')), float(os.environ.get('LIB_DELTA', '0.05'))


def find(pattern):
    hits = sorted(glob.glob(f'{ROOT}/**/{pattern}', recursive=True), key=len)
    assert hits, pattern
    return hits[0]


t0 = time.time()
sys.path.insert(0, os.path.dirname(os.path.dirname(find('casmi26-v3-models/code/casmi/fpnet.py'))))
from casmi import chem, fpnet
from casmi.spectra import merge_spectra
import torch

device = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.manual_seed(0)
MODEL_FILE = os.environ.get('PCM_MODEL_FILE', 'fpnet_sim3_full5h.pt'); MODEL_SHA = os.environ.get('PCM_MODEL_SHA', '7ad73a509a42b9e6965f3f980dee27e4918a0f605de02ce594a1010ec528e81d')
NM_LIST = os.environ.get('PCM_NMLIST') == '1'   # (user "统一成 n_merged = 列表长度") n_merged = CE list length (sim4 was trained so), merged = sum, max 8
_mp = os.environ.get('PCM_MODEL') or find(MODEL_FILE)   # PCM_MODEL: local comparison of another FPNet checkpoint (no sha check)
_sha = hashlib.sha256(open(_mp, 'rb').read()).hexdigest(); print('model', _mp, _sha, flush=True)
assert os.environ.get('PCM_MODEL') or _sha == MODEL_SHA, _sha
print('n_merged', 'CE list length' if NM_LIST else '1 per spectrum / spectra per merged group', flush=True)
bank = fpnet.ModelBank([_mp], device)
pool_dir = os.path.dirname(find('casmi26-v2-pool/pool_meta.parquet'))
meta = pd.read_parquet(f'{pool_dir}/pool_meta.parquet', columns=['key', 'smiles', 'mass'])
mass, smiles, keys = meta.mass.values.astype(np.float64), meta.smiles.values, meta.key.values
fp = np.load(f'{pool_dir}/pool_fp.npy', mmap_mode='r')
nbits = len(np.load(f'{pool_dir}/fp_bits.npy'))
assert (np.diff(mass) >= 0).all() and nbits == bank.nbits, (nbits, bank.nbits)
# PubChem tier + popularity-prior fingerprint index (rows aligned)
PR = os.path.dirname(find('pc_lsid.npy')); TD = os.path.dirname(find('casmi26-pubchem-tier/pc_mass.npy')); print('PubChem', PR, TD, flush=True)
cm = np.load(f'{TD}/pc_mass.npy', mmap_mode='r'); coff = np.load(f'{TD}/pc_off.npy', mmap_mode='r'); csmi = np.load(f'{TD}/pc_smiles.npy', mmap_mode='r')
cik = np.load(f'{PR}/pc_ik14.npy', mmap_mode='r'); lsid = np.load(f'{PR}/pc_lsid.npy', mmap_mode='r')
sp = json.load(open(f'{PR}/INDEX.json'))['collections']['pubchem']
def _arr(rec):
    return np.memmap(f'{PR}/{rec["file"]}', mode='r', dtype=rec['dtype'], shape=tuple(rec['shape']), offset=int(rec['offset']))
parts = [(p['start'], p['rows'], {k: _arr(v) for k, v in p['arrays'].items()}) for p in sp['parts']]
assert sp['rows'] == len(cm) == len(cik) == len(lsid), (sp['rows'], len(cm), len(cik), len(lsid))
nv = sp['views']['public']['native_positions']; sel = torch.from_numpy(_arr(nv).astype(np.int64)).to(device); assert len(sel) == nbits, (len(sel), nbits)
NB = sp['packed_bytes']; starts = np.array([p[0] for p in parts]); SH = torch.arange(7, -1, -1, device=device, dtype=torch.uint8); _dc = {}


def _decode(a, n):
    m = torch.from_numpy(np.ascontiguousarray(a['word_mask'])).to(device); w = torch.from_numpy(np.ascontiguousarray(a['words'])).to(device)
    sh = torch.arange(8, device=device, dtype=torch.uint8)  # bitorder little
    present = ((m[:, :, None] >> sh) & 1).reshape(n, -1)[:, :NB].bool()
    dense = torch.zeros(n * NB, dtype=torch.uint8, device=device); dense[present.reshape(-1).nonzero().squeeze(1)] = w
    return dense.reshape(n, NB), torch.from_numpy(np.ascontiguousarray(a['status'])).to(device) == 0


def _fp_pub(s):   # e2e sample -> FPNet public-order bits (packed), as the pool fingerprints
    global _BITS
    if _BITS is None: _BITS = np.load(os.path.join(pool_dir, 'fp_bits.npy'))
    f = chem.raw_fingerprint(s); return None if f is None else np.packbits(np.asarray(f, np.uint8)[_BITS])
_BITS = None


def e2e_logits(fp, nbits):
    """(node C, own_v4ab_e2efp.py) per molecule: per-bit probability over the e2e model's distinct samples (dump_all rows [key, smiles, tier, score],
    weight score / 10 = sample share), shrunk to the pool bit frequency with weight 1; returns logit(p) clipped to [1e-3, 1 - 1e-3]."""
    if not E2E_DUMP or (W_E2E <= 0 and C3_TAU <= 0): return {}
    D = {}
    for f in sorted(glob.glob(E2E_DUMP)):
        for l in open(f):
            d = json.loads(l); D[str(d['m'])] = d['rows']
    if not D: print('e2e dumps: none found', E2E_DUMP, flush=True); return {}
    us = sorted({r[1] for rows in D.values() for r in rows}); t1 = time.time()
    from multiprocessing import Pool
    with Pool(max(1, min(4, os.cpu_count() or 1))) as p: F = dict(zip(us, p.map(_fp_pub, us, chunksize=200)))
    base = np.unpackbits(np.asarray(fp[::50]), axis=1)[:, :nbits].mean(0).astype(np.float64); out = {}
    for m, rows in D.items():
        _r = sorted(rows, key=lambda r: (r[2], -float(r[3])))   # dump rows come in first-sampled order: rank as infer_e2e (tier, -score)
        _w = np.array([float(r[3]) for r in _r]); _w = _w / _w.sum() if len(_w) and _w.sum() > 0 else _w
        E2E_ROWS[m] = [(str(r[0]), r[1], float(x)) for r, x in zip(_r, _w)]
        ok = [r for r in rows if F.get(r[1]) is not None]
        if not ok: continue
        w = np.array([r[3] / 10 for r in ok]); X = np.unpackbits(np.stack([F[r[1]] for r in ok]), axis=1)[:, :nbits].astype(np.float64)
        p = np.clip(((w[:, None] * X).sum(0) + base) / (w.sum() + 1), 1e-3, 1 - 1e-3); out[m] = np.log(p / (1 - p)).astype(np.float32)
    print(f'e2e fingerprints: {len(out)} molecules, {len(us):,} distinct samples ({time.time() - t1:.0f}s)', flush=True)
    return out


def pc_rows(a, b):
    out_d, out_ok = [], []; pi = int(np.searchsorted(starts, a, 'right') - 1)
    while a < b:
        st, n, arr = parts[pi]
        if pi not in _dc: _dc.clear(); _dc[pi] = _decode(arr, n)
        d, ok = _dc[pi]; e = min(b, st + n); out_d.append(d[a - st:e - st]); out_ok.append(ok[a - st:e - st]); a = e; pi += 1
    return torch.cat(out_d), torch.cat(out_ok)


test = pd.read_parquet(os.environ.get('PCM_TEST') or find('test.parquet'))   # PCM_TEST: explicit path (another dataset may hold a test.parquet)
sample = pd.read_csv(os.environ.get('PCM_SAMPLE') or find('sample_submission.csv'), dtype=str)
print(f'model {device}, pool {len(mass):,}, PubChem {len(cm):,}, test {len(test)} spectra, W_POP {W_POP} B_POOL {B_POOL} LIB {LIB_LAM}/{LIB_FLOOR}/{LIB_DELTA} ({time.time() - t0:.0f}s)', flush=True)
test['nm'] = chem.neutral_mass(test.precursor_mz.values.astype(np.float64), test.adduct.values)
groups = dict(list(test.groupby('molecule_id', sort=False)))
ids = list(sample.molecule_id)[:LIMIT] if LIMIT else list(sample.molecule_id)
out, stats, jobs = {}, dict(ok=0, empty=0, widened=0, n=[], npc=[], top_pc=0, lib_top1=0, with_e2e=0, c3_insert=0), []
for n, mid in enumerate(ids):   # 1. logits exactly as the 0.371 notebook
    sub = groups.get(mid) if mid in groups else groups.get(type(next(iter(groups)))(mid))
    if sub is None:
        out[mid] = 'C'; stats['empty'] += 1
        continue
    spec = []
    for r in sub.itertuples():
        ce = np.atleast_1d(np.asarray(r.collision_energy_ev, dtype=float)) if r.collision_energy_ev is not None else np.zeros(0)
        spec.append(dict(mz=np.asarray(r.ms2_mzs, np.float64), it=np.asarray(r.ms2_normalized_intensities, np.float64), prec=float(r.precursor_mz),
                         adduct=r.adduct, ce=float(ce.mean()) if len(ce) else float('nan'), mode=1 if r.ionization_mode == 'positive' else -1, cen=max(1, len(ce))))
    items_s, items_m = [], []
    for s in spec[:16]:
        pmz, pit = fpnet.prep_peaks(s['mz'], s['it'], s['prec'])
        k = s['ce'] == s['ce']
        items_s.append(dict(mz=pmz, it=pit, prec=s['prec'], adduct_ix=chem.adduct_index(s['adduct']), ce=s['ce'] if k else 0.0, ce_known=float(k), n_merged=min(s['cen'], 8) if NM_LIST else 1, mode=float(s['mode'])))
    for md in (1, -1):
        grp = [s for s in spec[:16] if s['mode'] == md]
        if grp:
            mm, ii = merge_spectra([(s['mz'], s['it']) for s in grp])
            prec = float(np.median([s['prec'] for s in grp]))
            pmz, pit = fpnet.prep_peaks(mm, ii, prec)
            ces = [s['ce'] for s in grp if s['ce'] == s['ce']]
            ads = [s['adduct'] for s in grp]
            items_m.append(dict(mz=pmz, it=pit, prec=prec, adduct_ix=chem.adduct_index(max(set(ads), key=ads.count)), ce=float(np.mean(ces)) if ces else 0.0,
                                ce_known=float(bool(ces)), n_merged=min(sum(s['cen'] for s in grp) if NM_LIST else len(grp), 8), mode=float(md)))
    z = 0.5 * (bank.logits(items_s).mean(0) + bank.logits(items_m).mean(0))
    nm = sub.nm.values[np.isfinite(sub.nm.values)]
    if not len(nm):
        out[mid] = 'C'; stats['empty'] += 1
        continue
    jobs.append((float(np.median(nm)), mid, np.asarray(z, np.float32)))
print(f'logits {len(jobs)} ({time.time() - t0:.0f}s)', flush=True)
LP = e2e_logits(fp, nbits)   # (node C) v7 sample fingerprints: mid -> logit(p), {} when E2E_DUMP is unset
print(f'logits {len(jobs)} ({time.time() - t0:.0f}s)', flush=True)
jobs.sort(key=lambda j: j[0])   # by mass: consecutive PubChem windows reuse the decoded index part
# library: train.parquet rows within 10 ppm of any molecule's neutral mass, prepared as GLACIER's library cache (gl_runner.prep_spectrum)
import importlib.util, pyarrow.parquet as pq
_gs = importlib.util.spec_from_file_location('gl_runner', find('casmi26-glacier/gl_runner.py')); gl = importlib.util.module_from_spec(_gs); _gs.loader.exec_module(gl)
_tp = find('train.parquet'); print('library', _tp, flush=True)
LM = pq.read_table(_tp, columns=['inchikey14', 'ingest_lib', 'normalized_smiles', 'precursor_mz', 'adduct', 'ionization_mode']).to_pandas(); LM['row'] = np.arange(len(LM))
if os.environ.get('LIB_DROP'):
    _d = pd.read_csv(os.environ['LIB_DROP'], dtype=str); _all = set(_d[_d.lib == '*'].inchikey14); _pl = set(zip(_d[_d.lib != '*'].inchikey14, _d[_d.lib != '*'].lib)); n0 = len(LM)
    LM = LM[~LM.inchikey14.isin(_all) & ~pd.Series(list(zip(LM.inchikey14, LM.ingest_lib)), index=LM.index).isin(_pl)]; print(f'LIB_DROP: library {n0:,} -> {len(LM):,}', flush=True)
LM['nm'] = chem.neutral_mass(LM.precursor_mz.values.astype(np.float64), LM.adduct.fillna('unknown').values); LM = LM[np.isfinite(LM.nm.values)].sort_values('nm')
_keep = np.zeros(len(LM), bool); _lnm = LM.nm.values
for t_, _m, _z in jobs:
    _keep[np.searchsorted(_lnm, t_ * (1 - 1e-5)):np.searchsorted(_lnm, t_ * (1 + 1e-5), 'right')] = True
LM = LM[_keep].reset_index(drop=True)
_pf = pq.ParquetFile(_tp); _rs = np.cumsum([0] + [_pf.metadata.row_group(i).num_rows for i in range(_pf.num_row_groups)]); _rows = LM.row.values
_mz, _it = [None] * len(LM), [None] * len(LM)   # row group by row group: never the whole peak columns in memory
for g_ in range(_pf.num_row_groups):
    sel_ = np.flatnonzero((_rows >= _rs[g_]) & (_rows < _rs[g_ + 1]))
    if not len(sel_): continue
    t_ = _pf.read_row_group(g_, columns=['ms2_mzs', 'ms2_normalized_intensities']).take(_rows[sel_] - _rs[g_])
    for i_, a_, b_ in zip(sel_, t_.column('ms2_mzs').to_pylist(), t_.column('ms2_normalized_intensities').to_pylist()): _mz[i_], _it[i_] = a_, b_
    del t_
LSPEC = [gl.prep_spectrum(dict(mz=m, it=i, prec=p)) for m, i, p in zip(_mz, _it, LM.precursor_mz.values)]; del _mz, _it
LNM, LKEY, LMODE, LSMI = LM.nm.values, LM.inchikey14.values, LM.ionization_mode.values, LM.normalized_smiles.values
QS = {}
for mid_ in [j[1] for j in jobs]:
    sub = groups.get(mid_) if mid_ in groups else groups.get(type(next(iter(groups)))(mid_))
    QS[mid_] = [(gl.prep_spectrum(dict(mz=r.ms2_mzs, it=r.ms2_normalized_intensities, prec=float(r.precursor_mz))), r.ionization_mode) for r in sub.itertuples() if len(r.ms2_mzs)]
print(f'library rows in the windows {len(LM):,} ({time.time() - t0:.0f}s)', flush=True)


def libsim(mid_, target):
    a, b = np.searchsorted(LNM, target * (1 - 1e-5)), np.searchsorted(LNM, target * (1 + 1e-5), 'right'); best, smi = {}, {}
    for j in range(a, b):
        cm, cp = LSPEC[j]
        for (qm, qp), mode in QS[mid_]:
            if mode != LMODE[j]: continue
            v = gl.entropy_sim(qm, qp, cm, cp, gl.TOL, gl.PPM)
            if v > best.get(LKEY[j], -1): best[LKEY[j]] = v; smi.setdefault(LKEY[j], LSMI[j])
    return best, smi


zz = lambda v: (v - v.mean()) / (v.std() + 1e-9)
for n, (target, mid, z) in enumerate(jobs):   # 2. candidates: pool UNION PubChem, merged score
    has_e = mid in LP; Wm = np.stack([z, LP[mid] if has_e else np.zeros_like(z)], 1).astype(np.float32)
    c = {}   # key -> [f.z, pop, in_pool, smiles]
    for ppm in (10.0, 30.0):
        a, b = np.searchsorted(mass, target * (1 - ppm * 1e-6)), np.searchsorted(mass, target * (1 + ppm * 1e-6), 'right')
        if b > a:
            break
    if b > a:
        stats['widened'] += ppm > 10
        S2 = np.unpackbits(np.asarray(fp[a:b]), axis=1)[:, :nbits].astype(np.float32) @ Wm; fz, ev = S2[:, 0], S2[:, 1]
        for i in np.argsort(-fz, kind='stable'):
            if keys[a + i] not in c: c[keys[a + i]] = [float(fz[i]), 0.0, 1, smiles[a + i], float(ev[i])]
    a, b = int(np.searchsorted(cm, target * (1 - 1e-5))), int(np.searchsorted(cm, target * (1 + 1e-5), 'right')); npc = 0
    if b > a:
        d, ok = pc_rows(a, b); x = ((d[:, :, None] >> SH) & 1).reshape(d.shape[0], -1)[:, :sp['bits']]
        S2 = (x[:, sel].float() @ torch.from_numpy(Wm).to(device)).cpu().numpy(); fz, ev = S2[:, 0], S2[:, 1]; ok = ok.cpu().numpy(); pop = np.log1p(np.asarray(lsid[a:b], np.float64))
        for i in np.flatnonzero(ok):
            v = cik[a + i]; k = v.decode() if isinstance(v, bytes) else str(v); e = c.get(k)
            if e is None:
                c[k] = [float(fz[i]), float(pop[i]), 0, a + i, float(ev[i])]; npc += 1
            else:
                e[1] = max(e[1], float(pop[i]))
                if not e[2] and fz[i] > e[0]: e[0], e[3], e[4] = float(fz[i]), a + i, float(ev[i])
    lb, lsmi = libsim(mid, target)
    for k in lb:   # library structures are training structures (in the pool on Kaggle)
        if k not in c: c[k] = [np.nan, 0.0, 1, lsmi[k], np.nan]
    if not c:
        out[mid] = 'C'; stats['empty'] += 1
        continue
    ks = list(c); E = np.array([c[k][:3] for k in ks], np.float64); fz = E[:, 0]; fz = np.where(np.isnan(fz), np.nanmin(fz) if np.isfinite(fz).any() else 0.0, fz)
    ls = np.clip(np.array([lb.get(k, 0.0) for k in ks]), 0, 1); srt = np.sort(ls)[::-1]; lead = srt[0] - (srt[1] if len(srt) > 1 else 0.0)
    bonus = LIB_LAM * np.maximum(ls - LIB_FLOOR, 0)
    if LIB_DELTA > 0:
        b2 = np.zeros_like(bonus); li = int(np.argmax(ls))
        if lead >= LIB_DELTA: b2[li] = bonus[li]
        bonus = b2
    s = zz(fz) + B_POOL * E[:, 2] + bonus
    _er = E2E_ROWS.get(mid) or []
    _w = W_E2E
    if W_BAND and len(W_BAND) == 3:
        _sh = _er[0][2] if _er else 0.0; _w = W_BAND[0] if _sh <= 0.05 else W_BAND[1] if _sh <= 0.2 else W_BAND[2]
    if has_e and _w > 0:
        ev = np.array([c[k][4] for k in ks], np.float64); ev = np.where(np.isnan(ev), np.nanmin(ev) if np.isfinite(ev).any() else 0.0, ev); s = s + _w * zz(ev); stats['with_e2e'] += 1
    def _smi(k):
        v = c[k][3]
        if isinstance(v, str): return v
        r = int(v); return bytes(csmi[int(coff[r]):int(coff[r + 1])]).decode()
    if PCM_TOPN_OUT:
        TOPN_ROWS[mid] = list(dict.fromkeys([_smi(ks[i]) for i in np.argsort(-s, kind='stable')[:PCM_TOPN]] + [x[1] for x in _er[:25]]))
    if LPD.get(mid):
        _L = LPD[mid]; lv = np.array([_L.get(_smi(k), np.nan) if _L.get(_smi(k)) is not None else np.nan for k in ks], np.float64)
        if np.isfinite(lv).sum() > 1:
            zl = (lv - np.nanmean(lv)) / (np.nanstd(lv) + 1e-9); zl = np.where(np.isfinite(zl), zl, np.nanmin(zl)); s = s + LP_ALPHA * zl; stats['with_lp'] = stats.get('with_lp', 0) + 1
    top1 = int(np.argmax(s)); stats['lib_top1'] += bonus[top1] > 0
    s = s + W_POP * np.minimum(E[:, 1], 10) / 10; s[top1] = np.inf
    lst = []
    for i in np.argsort(-s, kind='stable')[:25]:
        smi = c[ks[i]][3]
        if not isinstance(smi, str):
            r = int(smi); smi = bytes(csmi[int(coff[r]):int(coff[r + 1])]).decode()
        lst.append(smi)
    stats['top_pc'] += c[ks[int(np.argmax(s))]][2] == 0
    er = E2E_ROWS.get(mid) or []
    if C3_TAU > 0 and er and er[0][2] >= C3_TAU and er[0][0] not in c:
        new = [x[1] for x in er if x[0] not in c][:C3_K]
        lst = (lst[:C3_POS - 1] + new + [x for x in lst[C3_POS - 1:] if x not in new])[:25]; stats['c3_insert'] += 1
    out[mid] = ';'.join(lst); stats['ok'] += 1; stats['n'].append(len(c)); stats['npc'].append(npc)
    if n % 50 == 0:
        print(f'{n + 1}/{len(jobs)} candidates {len(c)} (PubChem only {npc}) ({time.time() - t0:.0f}s)', flush=True)
sample['smiles'] = [out.get(m, 'C') for m in sample.molecule_id]
if PCM_TOPN_OUT:
    pd.DataFrame([(m, ';'.join(v)) for m, v in TOPN_ROWS.items()], columns=['molecule_id', 'smiles']).to_csv(PCM_TOPN_OUT, index=False)
    print(f'wrote {PCM_TOPN_OUT}: {len(TOPN_ROWS)} molecules, {sum(len(v) for v in TOPN_ROWS.values())} candidates to score', flush=True)
if LPD: print(f'log P term (alpha {LP_ALPHA}) in {stats.get("with_lp", 0)} molecules; W band {W_BAND or W_E2E}', flush=True)
sample.to_csv(OUT, index=False)
print(f'wrote {OUT}: ok {stats["ok"]}, empty {stats["empty"]}, widened {stats["widened"]}, median candidates {np.median(stats["n"]) if stats["n"] else 0} '
      f'(PubChem only {np.median(stats["npc"]) if stats["npc"] else 0}), top 1 from PubChem only {stats["top_pc"]}, top 1 with library bonus {stats["lib_top1"]}, with v7 fingerprint term {stats["with_e2e"]}, class-3 insertions {stats["c3_insert"]} (C3_TAU {C3_TAU}) ({time.time() - t0:.0f}s)', flush=True)
