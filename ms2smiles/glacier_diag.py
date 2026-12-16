"""Where GLACIER loses cosine, eval v4 group A: cosine = sqrt(recall) * sqrt(precision) * shape. recall: share of the real spectrum's squared sqrt-intensity on matched peaks; precision: the same for the predicted spectrum; shape: cosine on the matched peaks only. 0.01 Da, greedy by real intensity, peaks at the precursor out (as glacier_ft.py).
  python ms2smiles/glacier_diag.py <data dir> <weights.pt or base> [--instr Unknown]
"""
import argparse, importlib.util, json, re, sys, types
from pathlib import Path
from collections import defaultdict
import numpy as np
PKG = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/public_backup/datasets/dmitriigluzdov__casmi26-attributed-v4g-reproduction-assets/casmi26-glacier'
SITE = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/iceberg/ice_site'
ap = argparse.ArgumentParser(); ap.add_argument('dir'); ap.add_argument('weights'); ap.add_argument('--instr', default='Unknown'); a = ap.parse_args(); d = Path(a.dir)
spec = importlib.util.spec_from_file_location('gl_runner', f'{PKG}/gl_runner.py'); gl = importlib.util.module_from_spec(spec); spec.loader.exec_module(gl)
pg = types.ModuleType('pygmtools'); pg.hungarian = lambda *x, **k: None; sys.modules['pygmtools'] = pg
gl.setup_env(types.SimpleNamespace(pkg=PKG, site=SITE, wheels=None), print)
import torch
from ms_pred.glacier import dataset as gl_ds
m = gl.load_model(PKG, 'cuda', print)
if a.weights != 'base':
    sys.path.insert(0, str(Path(__file__).resolve().parent)); import glacier_ext
    print('load', glacier_ext.load(m, a.weights), flush=True); m.to('cuda')
m.eval(); FZ = gl.Featurizer(m); T = [json.loads(l) for l in open(d / 'test.jsonl')]; R = []


def parts(q, pmz, pit, prec):
    q = np.array(q); q = q[q[:, 0] < prec - 0.5]; k = pmz < prec - 0.5; pmz, pit = pmz[k], pit[k]
    if len(q) == 0 or len(pmz) == 0:
        return None
    used = np.zeros(len(pmz), bool); X, Y = [], []
    for mzq, iq in q[np.argsort(-q[:, 1])]:
        i = np.searchsorted(pmz, mzq); best = -1
        for j in (i - 2, i - 1, i, i + 1):
            if 0 <= j < len(pmz) and not used[j] and abs(pmz[j] - mzq) <= 0.01 and (best < 0 or pit[j] > pit[best]):
                best = j
        if best >= 0:
            used[best] = True; X.append(iq); Y.append(pit[best])
    X, Y = np.array(X), np.array(Y); dot = float(X @ Y) if len(X) else 0.0; nq, np_ = float(q[:, 1] @ q[:, 1]), float(pit @ pit)
    if nq == 0 or np_ == 0:
        return None
    cos = dot / np.sqrt(nq * np_)
    rec = float(X @ X) / nq if len(X) else 0.0; pre = float(Y @ Y) / np_ if len(Y) else 0.0
    sh = dot / np.sqrt(float(X @ X) * float(Y @ Y)) if len(X) and (X @ X) > 0 and (Y @ Y) > 0 else 0.0
    return cos, rec, pre, sh, len(q), len(pmz), len(X)


with torch.no_grad():
    for s in range(0, len(T), 32):
        items, idx = [], []
        for i, t in enumerate(T[s:s + 32]):
            try:
                items.append(FZ.item(gl.canon(t['smiles']), t['adduct'], t['ce'], a.instr)); idx.append(s + i)
            except Exception:
                pass
        if not items:
            continue
        raw = m.predict_inten_frag_batch(gl._batch_to_device(gl_ds.IntenDataset.collate_fn(items), 'cuda'))['spec']
        for i, sp in zip(idx, raw):
            u, v = gl.post(sp.float().cpu().numpy()); x = parts(T[i]['raw'], u, v, T[i]['prec'])
            if x:
                R.append((T[i]['adduct'], T[i]['ce'], T[i]['vset'], *x, not re.search('[Nn]', re.sub('Na|Ni|Nb|Ne', '', T[i]['smiles']))))


def show(name, k):
    z = np.array([r[3:10] for r in R if k(r)], float)
    if len(z):
        print(f'{name:18s} n={len(z):4d} cos {z[:, 0].mean():.3f} | recall {z[:, 1].mean():.3f} precision {z[:, 2].mean():.3f} shape {z[:, 3].mean():.3f} | peaks real {z[:, 4].mean():5.1f} predicted {z[:, 5].mean():5.1f} matched {z[:, 6].mean():5.1f}', flush=True)


print(len(R), 'of', len(T), 'spectra'); show('all', lambda r: True)
for k in ('tims', 'np', 'npex'):
    show(k, lambda r, k=k: r[2] == k)
print('\nby nitrogen')
for nm, v in (('no N', True), ('has N', False)):
    show(nm, lambda r, v=v: r[10] == v)
    for k in ('tims', 'npex', 'np'):
        show(f'{nm} {k}', lambda r, v=v, k=k: r[10] == v and r[2] == k)
    for k in ('[M+H]+', '[M-H]-'):
        show(f'{nm} {k}', lambda r, v=v, k=k: r[10] == v and r[0] == k)
        show(f'{nm} npex {k}', lambda r, v=v, k=k: r[10] == v and r[0] == k and r[2] == 'npex')
print()
for k in ('[M+H]+', '[M-H]-', '[M+CHO2]-', '[M+Na]+', '[M+NH4]+', '[M+Cl]-'):
    show(k, lambda r, k=k: r[0] == k)
print('\n[M+H]+ by CE')
for k in sorted({r[1] for r in R if r[0] == '[M+H]+'}):
    if sum(r[0] == '[M+H]+' and r[1] == k for r in R) >= 15:
        show(f'{k:g} eV', lambda r, k=k: r[0] == '[M+H]+' and r[1] == k)
print('\n[M-H]- by CE')
for k in sorted({r[1] for r in R if r[0] == '[M-H]-'}):
    if sum(r[0] == '[M-H]-' and r[1] == k for r in R) >= 15:
        show(f'{k:g} eV', lambda r, k=k: r[0] == '[M-H]-' and r[1] == k)
