"""npex (enveda-np-examples) vs GLACIER's reachable fragments (user 11-10: use npex to align GLACIER, and what depth 4 would add).
GLACIER predicts only fragments of MAGMA's FragmentEngine (max_tree_depth 3, H shifts up to max_broken_bonds 6). Per npex spectrum
(top 50 peaks >= 0.1%, below precursor - 0.5; 10 ppm / 2 mDa; ion = fragment + adduct shift or +-proton):
  share of real intensity (not sqrt) explained by fragments of tree depth <= d, d = 0..4; cosine ceiling at depth d = sqrt(share)
  (cosine is on sqrt intensities: perfect prediction of the reachable peaks, zero elsewhere)
  GPU phase (--weights): GLACIER cosine (as glacier_ft.py) and the share of predicted intensity per depth class
  arc26 python, PYTHONPATH as label6.sh: python ms2smiles/npex_ceiling.py [--weights w.pt] [--workers 8]
"""
import argparse, json, pickle, sys, time, types, importlib.util
from pathlib import Path
import numpy as np, pandas as pd
from multiprocessing import Pool
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')
W = Path('/home/ri/Dev/CASMI/work'); OUT = Path('/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles/magma_smoke/npex_ceiling')
P = 1.00727646688; WAT = 18.0105647
SH = {'[M+H]+': P, '[M-H]-': -P, '[M-H2O+H]+': P - WAT, '[M-2H2O+H]+': P - 2 * WAT, '[M+Na]+': 22.98922, '[M+CH2O2-H]-': 44.99820,
      '[M+NH4]+': 18.03383, '[M+Cl]-': 34.96940, '[M+K]+': 38.96316, '[M-H2O-H]-': -P - WAT}
NAME = {'[M+CH2O2-H]-': '[M+CHO2]-', '[M-2H2O+H]+': '[M+H-2H2O]+'}
m = pd.read_parquet(W / 'meta.parquet', columns=['struct_idx', 'ingest_lib', 'precursor_mz', 'adduct', 'ce'])
st = pd.read_parquet(W / 'structs.parquet', columns=['normalized_smiles'])
pk = np.load(W / 'peaks.npz'); ip, mzA, itA = pk['indptr'], pk['mz'], pk['intensity']


def spec(q):
    a, b = mzA[ip[q]:ip[q + 1]].astype(float), itA[ip[q]:ip[q + 1]].astype(float); b = b / b.max(); k = b > 0.001; a, b = a[k], b[k]; o = np.argsort(-b)[:50]
    return a[o], b[o]


def frags(smi):
    """neutral fragment masses (with H shifts) and their tree depth, FragmentEngine at depth 4"""
    import ms_pred.magma.fragmentation as FR
    try:
        fe = FR.FragmentEngine(mol_str=smi, max_tree_depth=4, max_broken_bonds=6); fe.generate_fragments()
        ids, _, _, masses, _ = fe.get_frag_masses()
        dep = np.array([fe.frag_to_entry[k]['tree_depth'] for k in ids])
        return smi, masses.astype(float), dep
    except Exception as e:
        return smi, None, repr(e)[:100]


def depth_of(mz, masses, dep, shifts):
    """minimal tree depth of a fragment ion within tolerance of each m/z, 9 = none"""
    out = np.full(len(mz), 9)
    for sh in shifts:
        ion = masses + sh; o = np.argsort(ion); ion, d = ion[o], dep[o]
        for i, x in enumerate(mz):
            t = max(x * 1e-5, 0.002); lo, hi = np.searchsorted(ion, x - t), np.searchsorted(ion, x + t)
            if hi > lo:
                out[i] = min(out[i], int(d[lo:hi].min()))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--weights', nargs='*', default=[]); ap.add_argument('--workers', type=int, default=8); a = ap.parse_args()
    H = pd.read_parquet(W / 'ms2smiles/eval_v4/holdout.parquet'); g = H.drop_duplicates('struct_idx').set_index('struct_idx').group
    x = m[(m.ingest_lib == 'enveda-np-examples') & m.ce.notna() & m.adduct.isin(list(SH)) & (ip[m.index + 1] > ip[m.index])].copy()
    x['group'] = x.struct_idx.map(g).fillna('-'); x['smiles'] = st.normalized_smiles.values[x.struct_idx.values]
    cache = OUT / 'frags_d4.pkl'
    if cache.exists():
        F = pickle.load(open(cache, 'rb'))
    else:
        t = time.time(); sm = sorted(set(x.smiles))
        with Pool(a.workers) as pool:
            F = {s: (ms, d) for s, ms, d in pool.imap_unordered(frags, sm, chunksize=1)}
        pickle.dump(F, open(cache, 'wb')); print(f'fragments of {len(sm)} molecules at depth 4: {time.time() - t:.0f}s, failed {sum(v[0] is None for v in F.values())}', flush=True)
    rows = []
    for q, r in x.iterrows():
        ms, dep = F[r.smiles]
        if ms is None:
            continue
        mz, it = spec(q); k = mz < r.precursor_mz - 0.5
        if not k.any():
            continue
        sh = [SH[r.adduct], P if r.adduct.endswith('+') else -P]
        dr = depth_of(mz[k], ms, dep, sh); w = it[k] / it[k].sum()
        row = dict(q=q, group=r.group, adduct=r.adduct, ce=round(r.ce), npk=int(k.sum()))
        for d in range(5):
            row[f'share_d{d}'] = float(w[dr <= d].sum())
        for d in (0, 1, 2, 3, 4):
            row[f'real_at_d{d}'] = float(w[dr == d].sum())
        rows.append(row)
    R = pd.DataFrame(rows)
    for d in range(5):
        R[f'ceil_d{d}'] = np.sqrt(R[f'share_d{d}'])
    if a.weights:
        spec_ = importlib.util.spec_from_file_location('gl_runner', '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/public_backup/datasets/dmitriigluzdov__casmi26-attributed-v4g-reproduction-assets/casmi26-glacier/gl_runner.py')
        sys.path.insert(0, '/home/ri/Dev/CASMI/ms2smiles'); from ce_infer import cos, PKG, SITE
        gl = importlib.util.module_from_spec(spec_); spec_.loader.exec_module(gl)
        pg = types.ModuleType('pygmtools'); pg.hungarian = lambda *z, **k: None; sys.modules['pygmtools'] = pg
        gl.setup_env(types.SimpleNamespace(pkg=PKG, site=SITE, wheels=None), lambda *z, **k: None)
        import torch
        from ms_pred.glacier import dataset as gl_ds
        import glacier_ext
        md = gl.load_model(PKG, 'cuda', lambda *z, **k: None); FZ = gl.Featurizer(md)
        for wt in a.weights:
            tag = Path(wt).stem; glacier_ext.load(md, wt); md.to('cuda').eval(); md._predict_prepared = False
            cs, pdx = np.full(len(R), np.nan), np.full((len(R), 5), np.nan)
            with torch.no_grad():
                for s in range(0, len(R), 32):
                    items, idx = [], []
                    for i in range(s, min(s + 32, len(R))):
                        r = x.loc[R.q[i]]
                        try:
                            items.append(FZ.item(gl.canon(r.smiles), NAME.get(r.adduct, r.adduct), float(r.ce), 'Unknown')); idx.append(i)
                        except Exception:
                            pass
                    for i, sp in zip(idx, md.predict_inten_frag_batch(gl._batch_to_device(gl_ds.IntenDataset.collate_fn(items), 'cuda'))['spec']):
                        u, v = gl.post(sp.float().cpu().numpy()); r = x.loc[R.q[i]]; mz, it = spec(R.q[i])
                        cs[i] = cos(np.c_[mz, np.sqrt(it)], u, v, r.precursor_mz)
                        kk = u < r.precursor_mz - 0.5
                        if kk.any():
                            ms, dep = F[r.smiles]; dp = depth_of(u[kk], ms, dep, [SH[r.adduct], P if r.adduct.endswith('+') else -P])
                            ww = v[kk] ** 2 / (v[kk] ** 2).sum()
                            pdx[i] = [ww[dp == d].sum() for d in range(4)] + [ww[dp == 9].sum()]
            R[f'cos_{tag}'] = cs
            for d in range(4):
                R[f'pred_at_d{d}_{tag}'] = pdx[:, d]
            R[f'pred_none_{tag}'] = pdx[:, 4]
    R.to_csv(OUT / 'per_spectrum.csv', index=False)
    pd.set_option('display.width', 250)
    cols = ['ceil_d1', 'ceil_d2', 'ceil_d3', 'ceil_d4'] + [c for c in R if c.startswith('cos_')]
    for by in (['ce'], ['adduct'], ['group']):
        t = R.groupby(by)[cols].mean().round(3); t.insert(0, 'n', R.groupby(by).size()); print(t.to_string(), '\n', flush=True)
    t = R[cols].mean().round(3); print('all', len(R), t.to_dict(), flush=True)
    dcols = [f'real_at_d{d}' for d in range(5)] + [c for c in R if c.startswith('pred_')]
    print('\nintensity share by fragment depth (real d0..d4; predicted d0..d3, none) by CE:\n' + R.groupby('ce')[dcols].mean().round(3).to_string(), flush=True)


if __name__ == '__main__':
    main()
