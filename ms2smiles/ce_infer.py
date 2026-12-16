"""Infer a missing collision energy with GLACIER: the structure is known, so predict its spectrum on a CE grid and keep the CE whose
prediction is closest (cosine of sqrt spectra, 0.01 Da, precursor out, as glacier_ft.py) to the measured spectrum.
  validate: spectra with a known CE (MAGMA rows: name R<meta row>, smiles, adduct, ce, prec, raw), CE hidden; error vs the truth.
  arc26 python: python ms2smiles/ce_infer.py validate <rows.jsonl> --weights W [--n 2000] [--libs pluskal_ms2,massbank,mona]
"""
import argparse, importlib.util, json, random, sys, time, types
import numpy as np
PKG = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/public_backup/datasets/dmitriigluzdov__casmi26-attributed-v4g-reproduction-assets/casmi26-glacier'
SITE = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/iceberg/ice_site'
GRID = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 100]


def cos(q, pmz, pit, prec):
    q = np.array(q); q = q[q[:, 0] < prec - 0.5]; k = pmz < prec - 0.5; pmz, pit = pmz[k], pit[k]
    if len(q) == 0 or len(pmz) == 0:
        return 0.0
    used = np.zeros(len(pmz), bool); dot = 0.0
    for mzq, iq in q[np.argsort(-q[:, 1])]:
        i = np.searchsorted(pmz, mzq); best = -1
        for j in (i - 2, i - 1, i, i + 1):
            if 0 <= j < len(pmz) and not used[j] and abs(pmz[j] - mzq) <= 0.01 and (best < 0 or pit[j] > pit[best]):
                best = j
        if best >= 0:
            used[best] = True; dot += iq * pit[best]
    return float(dot / (np.linalg.norm(q[:, 1]) * np.linalg.norm(pit) + 1e-9))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=['validate']); ap.add_argument('rows'); ap.add_argument('--weights', required=True)
    ap.add_argument('--n', type=int, default=2000); ap.add_argument('--libs', default='pluskal_ms2,massbank,mona'); ap.add_argument('--instr', default='Unknown'); ap.add_argument('--adduct', default='[M+H]+')
    a = ap.parse_args()
    import pandas as pd
    lib = pd.read_parquet('/home/ri/Dev/CASMI/work/meta.parquet', columns=['ingest_lib']).ingest_lib.values; libs = set(a.libs.split(','))
    R = []
    for l in open(a.rows):
        try:
            d = json.loads(l)
        except Exception:
            continue
        if d['adduct'] == a.adduct and d.get('ce') == d.get('ce') and d.get('ce') is not None and lib[int(d['name'][1:])] in libs:
            d['lib'] = lib[int(d['name'][1:])]; R.append(d)
    random.Random(1).shuffle(R); R = R[:a.n]; print('spectra', len(R), flush=True)
    spec = importlib.util.spec_from_file_location('gl_runner', f'{PKG}/gl_runner.py'); gl = importlib.util.module_from_spec(spec); spec.loader.exec_module(gl)
    pg = types.ModuleType('pygmtools'); pg.hungarian = lambda *x, **k: None; sys.modules['pygmtools'] = pg
    gl.setup_env(types.SimpleNamespace(pkg=PKG, site=SITE, wheels=None), print)
    import torch
    from ms_pred.glacier import dataset as gl_ds
    sys.path.insert(0, '/home/ri/Dev/CASMI/ms2smiles'); import glacier_ext
    m = gl.load_model(PKG, 'cuda', print); print('load', glacier_ext.load(m, a.weights)); m.to('cuda').eval(); FZ = gl.Featurizer(m)
    grid = sorted(set(GRID)); C = np.full((len(R), len(grid) + 1), np.nan); t0 = time.time()   # last column: the true CE
    jobs = [(i, j, ce) for i, d in enumerate(R) for j, ce in enumerate(grid + [d['ce']])]
    with torch.no_grad():
        for s in range(0, len(jobs), 64):
            items, keep = [], []
            for i, j, ce in jobs[s:s + 64]:
                try:
                    items.append(FZ.item(gl.canon(R[i]['smiles']), R[i]['adduct'], float(ce), a.instr)); keep.append((i, j))
                except Exception:
                    pass
            if not items:
                continue
            raw = m.predict_inten_frag_batch(gl._batch_to_device(gl_ds.IntenDataset.collate_fn(items), 'cuda'))['spec']
            for (i, j), sp in zip(keep, raw):
                u, v = gl.post(sp.float().cpu().numpy()); C[i, j] = cos(R[i]['raw'], u, v, R[i]['prec'])
    print(f'predictions {len(jobs)} in {time.time() - t0:.0f}s', flush=True)
    ok = np.isfinite(C).all(1); C = C[ok]; Rk = [d for d, o in zip(R, ok) if o]
    true = np.array([d['ce'] for d in Rk]); g = np.array(grid, float)
    inf = g[np.argmax(C[:, :-1], 1)]
    err = inf - true; base = np.median(true) - true; lb = np.array([d['lib'] for d in Rk])
    from scipy.stats import spearmanr
    def line(name, k):
        e, b = err[k], base[k]
        return (f'{name:12s} n {k.sum():5d} | inferred: median |err| {np.median(np.abs(e)):5.1f} eV, within 5 eV {np.mean(np.abs(e) <= 5):.2f}, within 10 eV {np.mean(np.abs(e) <= 10):.2f}, '
                f'Spearman {spearmanr(inf[k], true[k])[0]:.2f}, bias {np.median(e):+.1f} | constant median CE: |err| {np.median(np.abs(b)):5.1f}, within 5 {np.mean(np.abs(b) <= 5):.2f} | '
                f'cos at true CE {C[k, -1].mean():.3f}, at inferred {C[k, :-1].max(1).mean():.3f}, best-worst grid {np.mean(C[k, :-1].max(1) - C[k, :-1].min(1)):.3f}')
    print(line('all', np.ones(len(Rk), bool)))
    for L in sorted(set(lb)):
        print(line(L, lb == L))
    for lo, hi in ((0, 15), (15, 25), (25, 40), (40, 400)):
        print(line(f'CE {lo}-{hi}', (true >= lo) & (true < hi)))
    print('corr(true CE, prec)', round(float(np.corrcoef(true, [d['prec'] for d in Rk])[0, 1]), 3))


if __name__ == '__main__':
    main()
