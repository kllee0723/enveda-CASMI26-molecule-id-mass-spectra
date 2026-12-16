"""Why do high-CE QTOF [M+H]+ labels explain so little (part 6 QC: massbank 0.47, riken 0.28, enveda 0.86)? (user 11-10, option 2)
Relabels a sample of part 6 [M+H]+ spectra (massbank, riken) with MAGMA max_tree_depth 3 (default) / 4 / 5 and reports label rate,
explained intensity (qc_build.py metric: labelled fragments +-3 H, 10 ppm or 2 mDa, peaks below precursor - 0.5) and time per spectrum,
plus a sub-formula upper bound (any sub-formula of the molecule, any H count, same tolerance). CPU only.
  arc26 python, PYTHONPATH as label6.sh: python ms2smiles/magma_depth_test.py <ms-pred src> <n per source> <workers> <depths>
"""
import contextlib, importlib.util, io, itertools, json, multiprocessing as mp, sys, time
from pathlib import Path
import h5py, numpy as np, pandas as pd
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')
src, NPER, WK, DEPTHS = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), [int(x) for x in sys.argv[4].split(',')]
PPMS = [int(x) for x in (sys.argv[5] if len(sys.argv) > 5 else '10').split(',')]   # MAGMA ppm_diff; explained uses the same tolerance
PPM = 10
MS = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles/magma_smoke'; OUT = Path(MS + '/magma_depth'); H5 = OUT / 'spec_files.hdf5'
spec = importlib.util.spec_from_file_location('run_magma', f'{src}/ms_pred/magma/run_magma.py'); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
import ms_pred.magma.fragmentation as FR
W = Path('/home/ri/Dev/CASMI/work')
m = pd.read_parquet(W / 'meta.parquet', columns=['struct_idx', 'ingest_lib', 'precursor_mz', 'adduct', 'ce']); st = pd.read_parquet(W / 'structs.parquet', columns=['normalized_smiles'])
p = np.load(W / 'peaks.npz'); ip, mzA, itA = p['indptr'], p['mz'], p['intensity']
PT = Chem.GetPeriodicTable(); H = 1.00782503; P = 1.00727646688
SM, LAB = {}, {}


def raw(r):
    a, b = mzA[ip[r]:ip[r + 1]].astype(float), itA[ip[r]:ip[r + 1]].astype(float); b = b / b.max(); k = b > 0.001; a, b = a[k], b[k]; o = np.argsort(-b)[:50]
    return np.c_[a[o], b[o]]   # m/z, relative intensity (not sqrt)


def explained(smi, frags, sp, prec, ppm=10):
    mol = Chem.MolFromSmiles(smi)
    am = np.array([PT.GetMostCommonIsotopeMass(a.GetAtomicNum()) + a.GetTotalNumHs() * H for a in mol.GetAtoms()])
    ms = np.array([am[[i for i in range(len(am)) if (int(f) >> i) & 1]].sum() for f in frags]) if frags else np.zeros(0)
    mz, w = sp[:, 0], sp[:, 1]; k = mz < prec - 0.5
    if not k.any():
        return None
    ex = np.zeros(len(mz), bool)
    if len(ms):
        ions = (ms[:, None] + P + np.arange(-3, 4)[None, :] * H).ravel()
        ex = np.array([np.any(np.abs(ions - x) <= max(x * ppm * 1e-6, 0.002)) for x in mz])
    return float(w[ex & k].sum() / w[k].sum())


def subformula_bound(smi, sp, prec):
    mol = Chem.AddHs(Chem.MolFromSmiles(smi)); cnt = {}
    for a in mol.GetAtoms():
        cnt[a.GetSymbol()] = cnt.get(a.GetSymbol(), 0) + 1
    heavy = [(PT.GetMostCommonIsotopeMass(PT.GetAtomicNumber(e)), n) for e, n in cnt.items() if e != 'H']
    masses = np.array([0.0])
    for mass, n in heavy:
        masses = (masses[:, None] + mass * np.arange(n + 1)[None, :]).ravel()
    masses = (masses[:, None] + H * np.arange(cnt.get('H', 0) + 1)[None, :]).ravel() + P
    masses = np.sort(masses); mz, w = sp[:, 0], sp[:, 1]; k = mz < prec - 0.5
    j = np.clip(np.searchsorted(masses, mz), 1, len(masses) - 1)
    d = np.minimum(np.abs(masses[j] - mz), np.abs(masses[j - 1] - mz)); ex = d <= np.maximum(mz * 1e-5, 0.002)
    return float(w[ex & k].sum() / w[k].sum()) if k.any() else None


def one(name):
    t = time.time()
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            r = M.magma_augmentation(name, H5, SM, {k: '[M+H]+' for k in SM}, max_peaks=50, debug=False, ppm_diff=PPM, merge_specs=False)
    except Exception:
        r = None
    fr = [str(int(x)) for x in (r[1][0][1].int_frags or [])] if r and r[1] else []
    return name[:-3], fr, time.time() - t


def main():
    e = pd.read_parquet(MS + '/base3/part6/missing.parquet'); lib = m.ingest_lib.values
    e = e[(e.adduct == '[M+H]+') & (ip[e.index.values + 1] > ip[e.index.values])].copy(); e['lib'] = lib[e.index.values]   # 1,607 part 6 spectra have no peaks
    pick = pd.concat([g.sample(min(NPER, len(g)), random_state=1) for s, g in e.groupby('lib') if s in ('massbank', 'riken')])
    print('sample', pick.lib.value_counts().to_dict(), '| CE', pick.ce.describe()[['min', '50%', 'max']].round(0).to_dict(), flush=True)
    with h5py.File(H5, 'w') as h:
        for r in pick.itertuples():
            q = r.Index; name = f'R{q}'; pr = m.precursor_mz.values[q]; sp = raw(q)
            txt = [f'>compound {name}', f'>parentmass {pr:.4f}', '>ionization [M+H]+', '>instrument QTOF', '', f'>collision {r.ce:g}'] + [f'{a:.4f} {b:.4f}' for a, b in sp]
            ds = h.create_dataset(name + '.ms', (1,), dtype=h5py.special_dtype(vlen=str), compression='gzip'); ds[0] = '\n'.join(txt)
            SM[name] = st.normalized_smiles.values[r.struct_idx]; LAB[name] = (q, r.lib)
    sb = {n: subformula_bound(SM[n], raw(q), m.precursor_mz.values[q]) for n, (q, _) in LAB.items()}
    res = []
    global PPM
    for dep, PPM in itertools.product(DEPTHS, PPMS):
        FR.FRAGMENT_ENGINE_PARAMS['max_tree_depth'] = dep; t0 = time.time()
        with mp.get_context('fork').Pool(WK) as pool:
            for name, fr, dt in pool.imap_unordered(one, [x + '.ms' for x in LAB], chunksize=2):
                q, src_ = LAB[name]
                res.append(dict(depth=dep, ppm=PPM, lib=src_, name=name, labelled=bool(fr), n_frags=len(fr), sec=dt,
                                explained=explained(SM[name], fr, raw(q), m.precursor_mz.values[q], PPM) if fr else 0.0, bound=sb[name]))
        print(f'depth {dep} ppm {PPM} done in {time.time() - t0:.0f}s', flush=True)
        d = pd.DataFrame(res); d.to_csv(OUT / 'result.csv', index=False)
        print(d.groupby(['depth', 'ppm', 'lib']).agg(n=('name', 'size'), labelled=('labelled', 'mean'), explained_all=('explained', 'mean'),
              explained_labelled=('explained', lambda x: x[d.loc[x.index, 'labelled']].mean()), bound=('bound', 'mean'),
              sec_median=('sec', 'median'), sec_max=('sec', 'max')).round(3).to_string(), flush=True)


main()
