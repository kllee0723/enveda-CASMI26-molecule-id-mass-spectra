"""GLACIER cosine by vset x collision energy on eval v4 group A (base2/test.jsonl) + group B npex (ce80_test/test_B_npex.jsonl),
for several weight files; paired difference of each against the first (bootstrap 95%). Unknown slot, cosine as glacier_ft.py.
  arc26 python: python ms2smiles/glacier_ce_eval.py base4.pt cand1.pt [cand2.pt ...]
"""
import importlib.util, json, os, sys, types
import numpy as np, pandas as pd
sys.path.insert(0, '/home/ri/Dev/CASMI/ms2smiles')
from ce_infer import cos, PKG, SITE
M = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles/magma_smoke'
POS_ONLY = os.environ.get('GL_MZMIN_POS', '1') == '1'   # the cutoff holds for positive mode only (negative-mode timsTOF spectra do have peaks below m/z 60)
MZMIN = float(os.environ.get('GL_MZMIN', 0))   # drop predicted peaks below this m/z (11-10: timsTOF spectra have no peaks below m/z ~60)


def main():
    W = sys.argv[1:]
    spec = importlib.util.spec_from_file_location('gl_runner', f'{PKG}/gl_runner.py'); gl = importlib.util.module_from_spec(spec); spec.loader.exec_module(gl)
    pg = types.ModuleType('pygmtools'); pg.hungarian = lambda *x, **k: None; sys.modules['pygmtools'] = pg
    gl.setup_env(types.SimpleNamespace(pkg=PKG, site=SITE, wheels=None), lambda *a, **k: None)
    import torch
    from ms_pred.glacier import dataset as gl_ds
    import glacier_ext
    T = [dict(json.loads(l), group='A') for l in open(f'{M}/base2/test.jsonl')] + [json.loads(l) for l in open(f'{M}/ce80_test/test_B_npex.jsonl')]
    m = gl.load_model(PKG, 'cuda', lambda *a, **k: None); FZ = gl.Featurizer(m); S = {}
    # depth-3 weights first: once a depth-4 checkpoint is loaded the card head has 5 classes and a 4-class one no longer fits (11-10)
    for w in sorted(W, key=lambda w: torch.load(w, map_location='cpu')['frag_card_mapper.weight'].shape[0]):
        glacier_ext.load(m, w); m.to('cuda').eval(); m._predict_prepared = False; out = np.full(len(T), np.nan)
        with torch.no_grad():
            for s in range(0, len(T), 32):
                items, idx = [], []
                for i, t in enumerate(T[s:s + 32]):
                    try:
                        items.append(FZ.item(gl.canon(t['smiles']), t['adduct'], float(t['ce']), 'Unknown')); idx.append(s + i)
                    except Exception:
                        pass
                for i, sp in zip(idx, m.predict_inten_frag_batch(gl._batch_to_device(gl_ds.IntenDataset.collate_fn(items), 'cuda'))['spec']):
                    u, v = gl.post(sp.float().cpu().numpy()); k = (u >= MZMIN) if T[i]['adduct'].endswith('+') or not POS_ONLY else np.ones(len(u), bool); out[i] = cos(T[i]['raw'], u[k], v[k], T[i]['prec'])
        S[w] = out
    d = pd.DataFrame(dict(group=[t['group'] for t in T], vset=[t['vset'] for t in T], ce=[round(float(t['ce'])) for t in T], adduct=[t['adduct'] for t in T]))
    base = S[W[0]]; rng = np.random.default_rng(1)
    sel = {'A all': d.group == 'A', 'A tims': (d.group == 'A') & (d.vset == 'tims')}
    NG = os.environ.get('GL_NPEX_GROUP')   # 'A' / 'B': npex subsets of that group only (11-10: group B used for training, group A held out)
    npx = (d.vset == 'npex') & ((d.group == NG) if NG else True); tag = f'npex {NG}' if NG else 'npex A+B'
    if NG: sel[f'{tag} all'] = npx
    for c in (20, 35, 40, 50, 60, 80):
        sel[f'{tag} {c} eV'] = npx & (d.ce == c)
        sel[f'{tag} {c} eV [M+H]+'] = npx & (d.ce == c) & (d.adduct == '[M+H]+')
    for c in (20, 40, 60):
        sel[f'tims {c} eV'] = (d.vset == 'tims') & (d.ce == c)
    print(f"{'subset':26s} {'n':>4s} " + ' '.join(f'{w.split("/")[-2] + "/" + w.split("/")[-1]:>34s}' for w in W), flush=True)
    for name, k in sel.items():
        k = k.values & np.isfinite(base)
        if k.sum() == 0:
            continue
        cells = [f'{base[k].mean():.4f}'.rjust(34)]
        for w in W[1:]:
            x = S[w][k] - base[k]; x = x[np.isfinite(x)]; q = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(2000)]
            cells.append(f'{S[w][k].mean():.4f} ({x.mean():+.4f} [{np.percentile(q, 2.5):+.3f},{np.percentile(q, 97.5):+.3f}])'.rjust(34))
        print(f'{name:26s} {k.sum():4d} ' + ' '.join(cells), flush=True)
    pd.DataFrame({**d, **{w: S[w] for w in W}}).to_csv(f'{M}/ce80_test/ce_eval_last.csv', index=False)


if __name__ == '__main__':
    main()
