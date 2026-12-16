"""= glacier_ft_data4.py + per-molecule cache (magma_cache.py, 11-10: fragments enumerated once per molecule, not per spectrum; spectra are dispatched per molecule; GL_CACHE=0 turns it off).
glacier_ft_data4 = glacier_ft_data3.py + Rust MAGMA core (magma_rs.patch(): generate_fragments + get_frag_masses; rust/magma_fast, 11-10: same fragment sets as Python on 1,400 spectra at depth 3 and 4, checked with magma_rs_check.py; GL_RUST=0 turns it off).
glacier_ft_data3 = glacier_ft_data2.py + env GL_DEPTH (MAGMA max_tree_depth; 11-10 high-CE massbank: depth 4 + GL_PPM 50 explains 0.71 vs 0.41 at 3 / 10).
MAGMA labels for the enveda-180 spectra glacier_ft_data.py left out: it chose molecules by their [M+H]+ spectra, so molecules without [M+H]+ never entered training. Same format and settings (10 ppm, one spectrum per file, top 50). Arc26 python; PYTHONPATH as glacier_ft_data.py.
  python ms2smiles/glacier_ft_data2.py <ms-pred src> <dir with missing.parquet> <workers>   -> extra.jsonl
"""
import contextlib, importlib.util, io, json, multiprocessing as mp, os, sys, time
from pathlib import Path
import h5py, numpy as np, pandas as pd
src, d, w = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3])
spec = importlib.util.spec_from_file_location('run_magma', f'{src}/ms_pred/magma/run_magma.py'); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
import ms_pred.magma.fragmentation as _FR; _FR.FRAGMENT_ENGINE_PARAMS['max_tree_depth'] = int(os.environ.get('GL_DEPTH', 3))   # glacier_ft_data3: MAGMA tree depth (default 3)
if os.environ.get('GL_RUST', '1') == '1':
    sys.path.insert(0, str(Path(__file__).parent)); import magma_rs, magma_cache; (magma_cache if os.environ.get('GL_CACHE', '1') == '1' else magma_rs).patch(_FR); print('MAGMA core: Rust' + (', per-molecule cache' if os.environ.get('GL_CACHE', '1') == '1' else ''), flush=True)
W = Path('work'); H5 = d / 'spec_files.hdf5'; NAME = {'[M+CH2O2-H]-': '[M+CHO2]-', '[M-2H2O+H]+': '[M+H-2H2O]+'}
m = pd.read_parquet(W / 'meta.parquet', columns=['struct_idx', 'ingest_lib', 'precursor_mz', 'adduct', 'ce']); st = pd.read_parquet(W / 'structs.parquet', columns=['normalized_smiles']); p = np.load(W / 'peaks.npz'); ip, mz, it = p['indptr'], p['mz'], p['intensity']; SM, AD, LAB = {}, {}, {}


def raw(r):
    a, b = mz[ip[r]:ip[r + 1]].astype(float), it[ip[r]:ip[r + 1]].astype(float); b = b / b.max(); k = b > 0.001; a, b = a[k], b[k]; o = np.argsort(-b)[:50]
    return [[round(float(x), 4), round(float(np.sqrt(y)), 4)] for x, y in zip(a[o], b[o])]


def one(name):
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            r = M.magma_augmentation(name, H5, SM, AD, max_peaks=50, debug=False, ppm_diff=int(os.environ.get('GL_PPM', 10)), merge_specs=False)
    except Exception:
        return None
    if not r or not r[1]:
        return None
    s = r[1][0][1]
    return name[:-3], s.root_canonical_smiles, [str(int(x)) for x in (s.int_frags or [])]


def group(names):
    return [one(n) for n in names]


def main():
    e = pd.read_parquet(d / 'missing.parquet')
    with h5py.File(H5, 'w') as h:
        for r in e.itertuples():
            q = r.Index; name = f'R{q}'; pr = m.precursor_mz.values[q]; txt = [f'>compound {name}', f'>parentmass {pr:.4f}', f'>ionization {NAME.get(r.adduct, r.adduct)}', '>instrument QTOF', '', f'>collision {r.ce:g}'] + [f'{a:.4f} {b:.4f}' for a, b in zip(mz[ip[q]:ip[q + 1]], it[ip[q]:ip[q + 1]])]
            ds = h.create_dataset(name + '.ms', (1,), dtype=h5py.special_dtype(vlen=str), compression='gzip'); ds[0] = '\n'.join(txt); SM[name] = st.normalized_smiles.values[r.struct_idx]; AD[name] = NAME.get(r.adduct, r.adduct); LAB[name] = q
    t0 = time.time(); k = 0
    with mp.get_context('fork').Pool(w) as pool, open(d / 'extra.jsonl', 'w') as f:
        G = {}
        for x in LAB:
            G.setdefault(SM[x], []).append(x + '.ms')   # one task = all spectra of a molecule (cache hits)
        for x in (y for g in pool.imap_unordered(group, list(G.values()), chunksize=2) for y in g):
            if x and x[2]:
                q = LAB[x[0]]; f.write(json.dumps(dict(name=x[0], smiles=x[1], adduct=AD[x[0]], ce=float(m.ce.values[q]), prec=float(m.precursor_mz.values[q]), frags=x[2], raw=raw(q))) + '\n'); k += 1
    print(f'{len(LAB)} spectra, {k} labelled, {time.time() - t0:.0f}s', flush=True)


main()
