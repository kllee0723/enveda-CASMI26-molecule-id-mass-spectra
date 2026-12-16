"""H-shift / presence oracles on GLACIER predictions (11-10, no training). GLACIER emits, per predicted fragment, 2 adduct-shift channels x 13
hydrogen shifts (-6..+6) = 26 rows (joint_model._assemble_spec_frag: row j belongs to fragment j // 26). Simulated spectra have 29.5% 'one more H'
partner peaks, real ones 8%. Variants of the prediction, cosine as glacier_ce_eval.py (post top 100, 0.01 Da, precursor out), eval v4 group A + npex B:
  top1 / top2 / top3      per fragment keep only its 1 / 2 / 3 strongest rows
  top1ch                  per fragment and adduct channel keep the strongest H shift
  sharp g                 per fragment: intensity ** g, rescaled so the fragment's strongest row is unchanged (soft competition)
  oracle variant          per fragment keep the rows that hit a real peak; if none does, its strongest row (upper bound of a per-fragment selector)
  oracle presence         drop every row that hits no real peak (upper bound of a presence head; predicted intensities kept)
  oracle intensity        predicted peak set as is, matched peaks get the real intensity (what a perfect intensity model gives on this peak set)
  oracle both             only rows that hit a real peak, with the real intensity (= ceiling of the predicted fragment set)
  arc26 python ms2smiles/hshift_oracle.py <weights.pt>"""
import importlib.util, json, sys, types
import numpy as np, pandas as pd
sys.path.insert(0, '/home/ri/Dev/CASMI/ms2smiles')
from ce_infer import cos, PKG, SITE
M = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles/magma_smoke'; NS = 26


def hits(mz, q):
    """row m/z within 0.01 Da of a real peak -> index of that peak, else -1"""
    qm = q[:, 0]; o = np.argsort(qm); qs = qm[o]; i = np.clip(np.searchsorted(qs, mz), 1, len(qs) - 1) if len(qs) > 1 else np.zeros(len(mz), int)
    if len(qs) == 0: return np.full(len(mz), -1)
    if len(qs) == 1: return np.where(np.abs(qs[0] - mz) <= 0.01, o[0], -1)
    j = np.where(np.abs(qs[i] - mz) < np.abs(qs[i - 1] - mz), i, i - 1)
    return np.where(np.abs(qs[j] - mz) <= 0.01, o[j], -1)


def variants(sp, q, prec):
    mz, it = sp[:, 0].astype(np.float64), sp[:, 1].astype(np.float64).clip(0); F = len(sp) // NS; I = it.reshape(F, NS); V = {}
    rk = np.argsort(np.argsort(-I, 1), 1)
    for k in (1, 2, 3): V[f'top{k}'] = np.where(rk < k, I, 0).ravel()
    C = I.reshape(F, 2, 13); V['top1ch'] = np.where(C == C.max(2, keepdims=True), C, 0).ravel()
    mx = I.max(1, keepdims=True) + 1e-30
    for g in (1.5, 2.0, 3.0): V[f'sharp {g}'] = (mx * (I / mx) ** g).ravel()
    qq = q[q[:, 0] < prec - 0.5]; h = hits(mz, qq) if len(qq) else np.full(len(mz), -1); H = (h >= 0).reshape(F, NS)
    V['oracle variant'] = np.where(H | (~H.any(1, keepdims=True) & (rk == 0)), I, 0).ravel()
    V['oracle presence'] = np.where(H, I, 0).ravel()
    real = np.where(h >= 0, qq[np.clip(h, 0, None), 1] if len(qq) else 0, 0.0)
    V['oracle both'] = real * (it > 0)
    st = dict(frags=F, top1_share=float((I.max(1).sum()) / (I.sum() + 1e-30)), rows_ge_10pct=float(((I >= 0.1 * mx) & (I > 0)).sum(1).mean()))
    return mz, it, V, st


def main():
    w = sys.argv[1]
    spec = importlib.util.spec_from_file_location('gl_runner', f'{PKG}/gl_runner.py'); gl = importlib.util.module_from_spec(spec); spec.loader.exec_module(gl)
    pg = types.ModuleType('pygmtools'); pg.hungarian = lambda *x, **k: None; sys.modules['pygmtools'] = pg
    gl.setup_env(types.SimpleNamespace(pkg=PKG, site=SITE, wheels=None), lambda *a, **k: None)
    import torch
    from ms_pred.glacier import dataset as gl_ds
    import glacier_ext
    T = [dict(json.loads(l), group='A') for l in open(f'{M}/base2/test.jsonl')] + [json.loads(l) for l in open(f'{M}/ce80_test/test_B_npex.jsonl')]
    m = gl.load_model(PKG, 'cuda', lambda *a, **k: None); glacier_ext.load(m, w); m.to('cuda').eval(); m._predict_prepared = False; FZ = gl.Featurizer(m)
    assert m.output_size == 13, m.output_size
    R = []; S = []
    with torch.no_grad():
        for s in range(0, len(T), 32):
            items, idx = [], []
            for i, t in enumerate(T[s:s + 32]):
                try:
                    items.append(FZ.item(gl.canon(t['smiles']), t['adduct'], float(t['ce']), 'Unknown')); idx.append(s + i)
                except Exception:
                    pass
            for i, sp in zip(idx, m.predict_inten_frag_batch(gl._batch_to_device(gl_ds.IntenDataset.collate_fn(items), 'cuda'))['spec']):
                sp = sp.float().cpu().numpy(); t = T[i]; q = np.array(t['raw'], float)
                if len(sp) % NS or len(sp) == 0: continue
                mz, it, V, st = variants(sp, q, t['prec']); c = lambda x: cos(t['raw'], *gl.post(np.stack([mz, x], 1)), t['prec'])
                r = dict(i=i, base=c(it), **{k: c(v) for k, v in V.items()})
                u, v = gl.post(np.stack([mz, it], 1)); qq = q[q[:, 0] < t['prec'] - 0.5]; h = hits(u.astype(np.float64), qq) if len(qq) and len(u) else np.full(len(u), -1)
                v2 = np.where(h >= 0, qq[np.clip(h, 0, None), 1] if len(qq) else 0, v); r['oracle intensity'] = cos(t['raw'], u, v2.astype(np.float32), t['prec'])
                R.append(r); S.append(st)
    d = pd.DataFrame(R); meta = pd.DataFrame(dict(group=[T[i]['group'] for i in d.i], vset=[T[i]['vset'] for i in d.i], ce=[round(float(T[i]['ce'])) for i in d.i], adduct=[T[i]['adduct'] for i in d.i]))
    d = pd.concat([d, meta], axis=1); d.to_csv(f'{M}/hshift_oracle/per_spectrum.csv', index=False); st = pd.DataFrame(S)
    print(f'spectra {len(d)} | fragments per molecule median {st.frags.median():.0f} | share of a fragment\'s intensity in its strongest row {st.top1_share.mean():.3f} | rows >= 10% of the fragment\'s strongest: {st.rows_ge_10pct.mean():.2f} per fragment', flush=True)
    sel = {'A all': d.group == 'A', 'A tims': (d.group == 'A') & (d.vset == 'tims'), 'A np': (d.group == 'A') & (d.vset == 'np'), 'npex A+B': d.vset == 'npex', '[M+H]+': (d.group == 'A') & (d.adduct == '[M+H]+'), '[M-H]-': (d.group == 'A') & (d.adduct == '[M-H]-'),
           'npex 20-40 eV': (d.vset == 'npex') & (d.ce <= 40), 'npex 60-80 eV': (d.vset == 'npex') & (d.ce >= 60)}
    cols = [c for c in d.columns if c not in ('i', 'base', 'group', 'vset', 'ce', 'adduct')]; rng = np.random.default_rng(1)
    for name, k in sel.items():
        x = d[k.values]; print(f'\n{name} (n {len(x)}): base {x.base.mean():.4f}')
        for c in cols:
            df = (x[c] - x.base).values; b = [df[rng.integers(0, len(df), len(df))].mean() for _ in range(1000)]
            print(f'  {c:18s} {x[c].mean():.4f}  {df.mean():+.4f} [{np.percentile(b, 2.5):+.4f}, {np.percentile(b, 97.5):+.4f}]')


main()
