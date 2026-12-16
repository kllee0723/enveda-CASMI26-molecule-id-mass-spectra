"""(11-19 user "0.318 的打分公式？可否改进" -> "做" -> "准备，冒烟") GLACIER cosine of every improvement-1 candidate, for the Kaggle e2e-alone
notebook (0.368 line): per molecule and candidate SMILES, the GLACIER C prediction for each query spectrum (adduct name mapped as gl_rerank_kaggle,
instrument token Unknown; single energy -> ce_bucket(E); merged list -> per-energy predictions summed (sqrt of summed squares, A-style); spectra
without a collision energy use --unk_ce, default 20,40,60 summed) compared with the raw query peaks by the greedy-matched cosine of
e2e_gl_rerank.py (_cos: 0.01 Da / 20 ppm, each peak once); candidate score = mean over the molecule's spectra. Same scoring as the local check
(gl_variants_eval.py on npexab gl_cos.json: + 0.5..1 z(cos) over improvement 1, +0.013..0.015).
Env as gl_rerank_kaggle.py: GL_PKG, GL_SITE, GL_WHEELS. Writes --out json {molecule: {smiles: cos or null}} atomically; stops at --deadline.
  python gl_cos_kaggle.py --test test.parquet --weights ft_C_prod.pt --cands pcf_union.csv --out gl_cos.json [--shard k/N] [--deadline EPOCH]"""
import argparse, collections, importlib.util, json, os, sys, time, types
import numpy as np, pandas as pd
ap = argparse.ArgumentParser(); ap.add_argument('--test', required=True); ap.add_argument('--weights', required=True); ap.add_argument('--cands', required=True)
ap.add_argument('--out', required=True); ap.add_argument('--shard', default='0/1'); ap.add_argument('--deadline', type=float, default=0); ap.add_argument('--bs', type=int, default=32)
ap.add_argument('--unk_ce', default='20,40,60'); a = ap.parse_args()
t0 = time.time(); PKG = os.environ['GL_PKG']; SITE = os.environ['GL_SITE']
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location('gl_runner', f'{PKG}/gl_runner.py'); gl = importlib.util.module_from_spec(spec); spec.loader.exec_module(gl)
pg = types.ModuleType('pygmtools'); pg.hungarian = lambda *x, **k: None; sys.modules['pygmtools'] = pg
gl.setup_env(types.SimpleNamespace(pkg=PKG, site=SITE, any_rdkit=False, wheels=os.environ.get('GL_WHEELS')), gl.Log(quiet=True))
import torch
from ms_pred.glacier import dataset as gl_ds
import glacier_ext, glacier_mce
NAME = {'[M+CH2O2-H]-': '[M+CHO2]-', '[M-2H2O+H]+': '[M+H-2H2O]+', '[M-H2O+H]+': '[M+H-H2O]+', '[M-H2O-H]-': '[M-H-H2O]-'}
DEV = os.environ.get('GL_DEV', 'cuda')   # (11-22) GL_DEV=cpu: local runs that must not touch a busy GPU
NO_C = os.environ.get('GL_NO_C') == '1'   # (12-08 user "跑") old single-CE GLACIER weights (public glacier.pt / e6) have no mce_set: skip patch_c
m = gl.load_model(PKG, DEV, gl.Log(quiet=True))
if not NO_C: glacier_mce.patch_c(m)
sd = torch.load(a.weights, map_location='cpu', weights_only=False); sd = sd.get('state_dict', sd)
if sd['frag_card_mapper.weight'].shape[0] == 5: glacier_ext.depth4(m)
res = m.load_state_dict(sd, strict=False); assert not [k for k in res.missing_keys if 'mce' in k or 'collision' in k], res.missing_keys
assert not [k for k in res.unexpected_keys if not k.startswith('mce')], res.unexpected_keys[:5]
m.to(DEV).eval(); FZ = gl.Featurizer(m); print('GL cos: GLACIER C loaded', a.weights, f'{time.time() - t0:.0f}s', flush=True)
ROUTE, M2 = {}, None   # (11-25 todo 23i A-group test) GL_ROUTE='[M+Na]+=path.pt': spectra of that adduct predicted by a second (specialist) GLACIER
if os.environ.get('GL_ROUTE'):
    _ad, _w = os.environ['GL_ROUTE'].split('=', 1); ROUTE = {NAME.get(_ad, _ad) if 'NAME' in globals() else _ad, _ad}
    import copy   # (11-25) deep copy of the loaded model: a fresh gl.load_model fails after depth4 (global max_tree_depth 4 vs the public depth-3 weights)
    M2 = copy.deepcopy(m); _sd = torch.load(_w, map_location='cpu'); assert _sd['frag_card_mapper.weight'].shape == m.frag_card_mapper.weight.shape, 'route weights: other depth'
    _r = M2.load_state_dict(_sd, strict=False); assert not [k for k in _r.missing_keys if 'mce' in k or 'collision' in k], _r.missing_keys
    M2.to(DEV).eval(); print('GL cos: route', sorted(ROUTE), '->', _w, flush=True)
FAST, FCACHE = False, {}   # (11-23 user "继续") gl_fast: all-source BFS + vectorised multi-hop features + SMILES-only cache, bit-identical (self-check)
if os.environ.get('GL_FAST', '1') == '1':
    try:
        import gl_fast; gl_fast.patch(gl_ds)
        _sm = [c for c in (gl.canon(x) for x in list(dict.fromkeys(s for v in pd.read_csv(a.cands, dtype=str, keep_default_na=False).smiles for s in v.split(';') if s and s != 'C'))[:20]) if c]
        _n, _ok = gl_fast.self_check(gl_ds, FZ.tp, _sm); FAST = _n > 0 and _ok == _n
        if not FAST: gl_fast.unpatch(gl_ds)
        print(f'GL cos: gl_fast self-check {_ok}/{_n} identical -> {"on" if FAST else "off"}', flush=True)
    except Exception as _e:
        print('GL cos: gl_fast unavailable', repr(_e)[:200], flush=True)
k_, n_ = (int(x) for x in a.shard.split('/'))
U = dict(pd.read_csv(a.cands, dtype=str, keep_default_na=False).values); mols = sorted(U)[k_::n_]
UNK = [float(x) for x in a.unk_ce.split(',') if x]
QSQRT = os.environ.get('GL_QSQRT') == '1'; print('GL cos: query intensities', 'sqrt(I / max)' if QSQRT else 'linear (as given)', flush=True)   # (11-26) default linear = as before
SCORE = os.environ.get('GL_SCORE', 'cos'); print('GL cos: similarity', SCORE, flush=True)   # (11-26 user "加") entropy: gl_runner entropy_sim, query = prep_spectrum of the raw (linear) peaks, prediction squared back to linear -> prep_query (consistent scales); default cos
T = pd.read_parquet(a.test); T = T[T.molecule_id.isin(set(mols))]; plan = collections.defaultdict(list); n_unk = 0; SIDS = collections.defaultdict(list)
for r in T.itertuples():
    ce = r.collision_energy_ev; ces = [float(x) for x in (np.atleast_1d(ce) if ce is not None else []) if x == x]
    if not ces: ces = UNK; n_unk += 1
    if not ces: continue
    o = np.argsort(np.asarray(r.ms2_mzs, float)); rm = np.asarray(r.ms2_mzs, float)[o]; ri = np.asarray(r.ms2_normalized_intensities, float)[o]
    if QSQRT and len(ri) and ri.max() > 0: ri = np.sqrt(ri / ri.max())   # (11-26 user test) query on the sqrt scale like the GLACIER prediction (sqrt(I / max))
    qe = gl.prep_spectrum({'mz': np.asarray(r.ms2_mzs, float), 'it': np.asarray(r.ms2_normalized_intensities, float), 'prec': float(r.precursor_mz)}) if SCORE == 'entropy' else None
    plan[r.molecule_id].append((rm, ri, NAME.get(r.adduct, r.adduct), sorted({gl.ce_bucket(e) for e in ces}), qe, float(r.precursor_mz)))
    SIDS[r.molecule_id].append(str(r.spectrum_id))
cands = {mid: [s for s in dict.fromkeys(U[mid].split(';')) if s and s != 'C'] for mid in mols}
jobs = sorted({(s, ad, 'Unknown', e) for mid in mols for s in cands[mid] for _, _, ad, es, _, _ in plan.get(mid, []) for e in es})
print(f'GL cos: shard {a.shard} molecules {len(mols)} | spectra without CE -> {UNK}: {n_unk} | predictions {len(jobs)}', flush=True)


def _cos(m1, i1, m2, i2, tol=0.01, ppm=20.0):
    """(12-01 user "拆GLACIER内部处理流程": 1/4 of the stage was 8M scalar searchsorted calls) vectorised pair search; the greedy matching keeps
    the original order exactly (value desc, then query index desc, then prediction index desc = sorted(tuples, reverse=True)) -> bit-identical."""
    if len(m1) == 0 or len(m2) == 0: return np.nan
    m1 = np.asarray(m1, float); t = np.maximum(tol, m1 * ppm * 1e-6)
    lo, hi = np.searchsorted(m2, m1 - t), np.searchsorted(m2, m1 + t, 'right'); cnt = hi - lo; s = 0.0
    if cnt.sum():
        p = np.repeat(np.arange(len(m1)), cnt); q = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt) + np.repeat(lo, cnt)
        v = i1[p] * i2[q]; u1 = np.zeros(len(m1), bool); u2 = np.zeros(len(m2), bool)
        for k in np.lexsort((-q, -p, -v)).tolist():
            a, b = p[k], q[k]
            if u1[a] or u2[b]: continue
            u1[a] = True; u2[b] = True; s += v[k]
    return s / (np.sqrt((i1 ** 2).sum()) * np.sqrt((i2 ** 2).sum()) + 1e-12)


cache, canon, stopped = {}, {}, False
PIPE = int(os.environ.get('GL_PIPE', '0'))   # (12-01 user "本地测": GPU ~15 %, main thread featurising) > 0: DataLoader workers featurise + collate


def _ident(x): return x


class _Batches(torch.utils.data.Dataset):   # the same a.bs slices as the serial loop -> the same GPU batches (bit-identical predictions)
    def __len__(self): return (len(jobs) + a.bs - 1) // a.bs

    def __getitem__(self, b):
        items, idx, bad, cz = [], [], [], {}
        for q in range(b * a.bs, min((b + 1) * a.bs, len(jobs))):   # job positions (DataLoader turns tuples into lists: keys rebuilt in the main process)
            j = jobs[q]
            if j[0] not in cz: cz[j[0]] = gl.canon(j[0])
            c = cz[j[0]]
            if c is None: bad.append(q); continue
            try: items.append(gl_fast.cache_item(FZ, gl_ds, FCACHE, c, j[1], j[3], j[2]) if FAST else FZ.item(c, j[1], j[3], j[2])); idx.append(q)
            except Exception: bad.append(q)
        groups = []
        for g, sel in ((0, [k for k, q in enumerate(idx) if jobs[q][1] not in ROUTE]), (1, [k for k, q in enumerate(idx) if jobs[q][1] in ROUTE])):
            if sel: groups.append((g, sel, gl_ds.IntenDataset.collate_fn([items[k] for k in sel])))
        return b, idx, bad, groups


with torch.no_grad():
    if PIPE > 0:
        print(f'GL cos: pipelined featurisation, {PIPE} workers', flush=True)
        dl = torch.utils.data.DataLoader(_Batches(), batch_size=None, shuffle=False, num_workers=PIPE, prefetch_factor=4, persistent_workers=False,
                                         collate_fn=_ident)   # no default_convert: the batch reaches the model exactly as in the serial loop
        for b, idx, bad, groups in dl:
            if a.deadline and time.time() > a.deadline: stopped = True; break
            for q in bad: cache[jobs[q]] = None
            for g, sel, batch in groups:
                for k, sp in zip(sel, (m if g == 0 else M2).predict_inten_frag_batch(gl._batch_to_device(batch, DEV))['spec']):
                    cache[jobs[idx[k]]] = gl.post(sp.float().cpu().numpy())
            if (b * a.bs) % (a.bs * 200) == 0: print(f'GL cos: predicted {b * a.bs}/{len(jobs)} ({time.time() - t0:.0f}s)', flush=True)
        del dl
    for s in (range(0, len(jobs), a.bs) if PIPE <= 0 else ()):
        if a.deadline and time.time() > a.deadline: stopped = True; break
        items, idx = [], []
        for j in jobs[s:s + a.bs]:
            if j[0] not in canon: canon[j[0]] = gl.canon(j[0])
            c = canon[j[0]]
            if c is None: cache[j] = None; continue
            try: items.append(gl_fast.cache_item(FZ, gl_ds, FCACHE, c, j[1], j[3], j[2]) if FAST else FZ.item(c, j[1], j[3], j[2])); idx.append(j)
            except Exception: cache[j] = None
        if not items: continue
        for mdl, sel in ((m, [k for k, j in enumerate(idx) if j[1] not in ROUTE]), (M2, [k for k, j in enumerate(idx) if j[1] in ROUTE])):
            if not sel: continue
            for k, sp in zip(sel, mdl.predict_inten_frag_batch(gl._batch_to_device(gl_ds.IntenDataset.collate_fn([items[k] for k in sel]), DEV))['spec']):
                cache[idx[k]] = gl.post(sp.float().cpu().numpy())
        if s % (a.bs * 200) == 0: print(f'GL cos: predicted {s}/{len(jobs)} ({time.time() - t0:.0f}s)', flush=True)


MERGE = os.environ.get('GL_MERGE', 'equal')   # (11-25 user "单能预测相加，用正确的权重") wfix: merged spectra = sqrt(sum w_e I_e^2) with glacier_mce.wfix weights (20;50 equal, as the sims); default equal
print('GL cos: merged spectra weights', MERGE, flush=True)


DROP_HPEAK = os.environ.get('GL_DROP_HPEAK') == '1'; print('GL cos: drop predicted precursor + 1.00783 peak', DROP_HPEAK, flush=True)


SPEC_DUMP = os.environ.get('GL_SPEC_DUMP') == '1'   # (12-10 user "做") also write per-spectrum similarities to OUT.spec.json (main output unchanged)
SPEC = collections.defaultdict(dict)
ABSF = [float(x) for x in os.environ.get('GL_ABS_FLOORS', '').split(',') if x]   # (12-10) with GL_SPEC_DUMP: per-floor dumps OUT.specF<f>.json
SPECF = {f: collections.defaultdict(dict) for f in ABSF}
_T0 = pd.read_parquet(a.test, columns=['spectrum_id', 'base_peak_intensity']) if ABSF else None
BPI = dict(zip(_T0.spectrum_id.astype(str), _T0.base_peak_intensity.astype(float))) if ABSF else {}


def score(sm, pl, mid=None):
    sims = []
    for j, (rm, ri, ad, es, qe, qp) in enumerate(pl):
        ps = [cache.get((sm, ad, 'Unknown', e)) for e in es]
        if any(p is None or len(p[0]) == 0 for p in ps): continue
        acc = collections.defaultdict(float)
        ws = glacier_mce.wfix([float(e) for e in es], equal=tuple(float(e) for e in es) == (20.0, 50.0)) if MERGE == 'wfix' and len(es) > 1 else [1.0] * len(ps)
        for (u0, v0), w in zip(ps, ws):
            for x, y in zip(np.round(u0.astype(np.float64), 4), v0.astype(np.float64)): acc[x] += w * y * y
        u = np.array(sorted(acc)); v = np.sqrt(np.array([acc[x] for x in u]))
        if DROP_HPEAK:   # (12-02 experiment) drop the predicted 'intact molecule + 1 H' peak (GLACIER learned the 13C isotope as it, GLACIER.md)
            keep = np.abs(u - (qp + 1.00783)) > 0.005
            if keep.any() and not keep.all(): u, v = u[keep], v[keep]
        if SCORE == 'entropy':   # prediction back to linear (acc holds sum of squared sqrt intensities), same cleaning / entropy weighting as the query
            lin = np.array([acc[x_] for x_ in u]); pm, pp = gl.prep_query(u, lin / lin.max(), gl.FLOOR, gl.TOPK, gl.POWER, gl.ENTW)
            x = gl.entropy_sim(qe[0], qe[1], pm, pp, gl.TOL, gl.PPM) if len(qe[0]) and len(pm) else np.nan
        else:
            x = _cos(rm, ri, u, v / v.max())
        if np.isfinite(x):
            sims.append(x)
            if SPEC_DUMP: SPEC[mid].setdefault(sm, {})[SIDS[mid][j]] = float(x)
            if ABSF and SCORE != 'entropy':   # (12-10) query peaks with absolute counts (rel x base_peak_intensity) below each floor removed
                _bp = BPI.get(SIDS[mid][j]); _rel = (ri ** 2) if QSQRT else ri
                for f in ABSF:
                    k = (_rel * _bp >= f) if (_bp is not None and _bp == _bp) else np.ones(len(ri), bool)
                    xf = _cos(rm[k], ri[k], u, v / v.max()) if k.any() else np.nan
                    if np.isfinite(xf): SPECF[f][mid].setdefault(sm, {})[SIDS[mid][j]] = float(xf)
    return float(np.mean(sims)) if sims else None


out = {mid: {s: score(s, plan.get(mid, []), mid) for s in cands[mid]} for mid in mols}
if SPEC_DUMP: json.dump(SPEC, open(a.out + '.spec.json', 'w'))
for _f in ABSF: json.dump(SPECF[_f], open(a.out + f'.specF{_f:g}.json', 'w'))
n = sum(len(v) for v in out.values()); ok = sum(x is not None for v in out.values() for x in v.values())
json.dump(out, open(a.out + '.tmp', 'w')); os.replace(a.out + '.tmp', a.out)
print(f'GL cos done: {ok}/{n} candidates scored, molecules {len(out)}{" (STOPPED at the deadline)" if stopped else ""} ({time.time() - t0:.0f}s)', flush=True)
