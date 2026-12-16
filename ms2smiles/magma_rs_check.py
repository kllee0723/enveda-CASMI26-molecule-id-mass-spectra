"""Independent check of the Rust MAGMA core (magma_rs.py) on the real labelling path (glacier_ft_data3.py: run_magma.magma_augmentation,
GL_DEPTH / GL_PPM): a sample of <src dir>/missing.parquet is labelled with the Python engine and with the Rust engine (same process
setup, Pool of <workers>), and both are compared with each other and with the labels already on disk (<src dir>/extra.jsonl, Python).
  GL_DEPTH=4 GL_PPM=50 python ms2smiles/magma_rs_check.py <ms-pred src> <src dir> <out dir> <n> <workers> [first rows]
"""
import contextlib, importlib.util, io, json, multiprocessing as mp, os, sys, time
from pathlib import Path
import h5py, numpy as np, pandas as pd
src, sd, d, n, w = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]); first = int(sys.argv[6]) if len(sys.argv) > 6 else None
sys.path.insert(0, str(Path(__file__).parent))
spec = importlib.util.spec_from_file_location('run_magma', f'{src}/ms_pred/magma/run_magma.py'); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
import ms_pred.magma.fragmentation as _FR; _FR.FRAGMENT_ENGINE_PARAMS['max_tree_depth'] = int(os.environ.get('GL_DEPTH', 3))
import magma_rs
PY_GEN = _FR.FragmentEngine.generate_fragments; PY_GFM = _FR.FragmentEngine.get_frag_masses
W = Path('work'); H5 = d / 'spec_files.hdf5'; NAME = {'[M+CH2O2-H]-': '[M+CHO2]-', '[M-2H2O+H]+': '[M+H-2H2O]+'}
m = pd.read_parquet(W / 'meta.parquet', columns=['struct_idx', 'ingest_lib', 'precursor_mz', 'adduct', 'ce']); st = pd.read_parquet(W / 'structs.parquet', columns=['normalized_smiles']); p = np.load(W / 'peaks.npz'); ip, mz, it = p['indptr'], p['mz'], p['intensity']; SM, AD, LAB = {}, {}, {}


def one(name):
    t = time.time()
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            r = M.magma_augmentation(name, H5, SM, AD, max_peaks=50, debug=False, ppm_diff=int(os.environ.get('GL_PPM', 10)), merge_specs=False)
    except Exception as ex:
        return name[:-3], 'ERR ' + type(ex).__name__, None, time.time() - t
    if not r or not r[1]:
        return name[:-3], None, None, time.time() - t
    s = r[1][0][1]
    return name[:-3], s.root_canonical_smiles, [str(int(x)) for x in (s.int_frags or [])], time.time() - t


def run(mode):
    _FR.FragmentEngine.generate_fragments = PY_GEN if mode == 'py' else magma_rs.generate_fragments   # rs1 = Rust enumeration only, rs = + Rust get_frag_masses (= magma_rs.patch())
    _FR.FragmentEngine.get_frag_masses = magma_rs.get_frag_masses if mode == 'rs' else PY_GFM
    t0 = time.time()
    with mp.get_context('fork').Pool(w) as pool:
        out = {x[0]: x for x in pool.imap_unordered(one, [x + '.ms' for x in LAB], chunksize=4)}
    return out, time.time() - t0


def main():
    e = pd.read_parquet(sd / 'missing.parquet'); e = (e.iloc[:first] if first else e).sample(n=n, random_state=3); d.mkdir(parents=True, exist_ok=True)
    with h5py.File(H5, 'w') as h:
        for r in e.itertuples():
            q = r.Index; name = f'R{q}'; pr = m.precursor_mz.values[q]; txt = [f'>compound {name}', f'>parentmass {pr:.4f}', f'>ionization {NAME.get(r.adduct, r.adduct)}', '>instrument QTOF', '', f'>collision {r.ce:g}'] + [f'{a:.4f} {b:.4f}' for a, b in zip(mz[ip[q]:ip[q + 1]], it[ip[q]:ip[q + 1]])]
            ds = h.create_dataset(name + '.ms', (1,), dtype=h5py.special_dtype(vlen=str), compression='gzip'); ds[0] = '\n'.join(txt); SM[name] = st.normalized_smiles.values[r.struct_idx]; AD[name] = NAME.get(r.adduct, r.adduct); LAB[name] = q
    disk = {}
    for l in open(sd / 'extra.jsonl'):
        try: x = json.loads(l)
        except Exception: continue
        if x['name'] in LAB: disk[x['name']] = (x['smiles'], x['frags'])
    py, tp = run('py'); r1, t1 = run('rs1'); rs, tr = run('rs'); print(f'rs1 (enumeration only) == rs (patch()): {sum(r1[k][1:3] == rs[k][1:3] for k in LAB)}/{len(LAB)} same order; wall rs1 {t1:.1f}s')
    same = sum(py[k][1:3] == rs[k][1:3] for k in LAB); order = sum(py[k][1] == rs[k][1] and sorted(py[k][2] or []) == sorted(rs[k][2] or []) for k in LAB)
    lab = lambda o: sum(bool(o[k][2]) for k in LAB); err = lambda o: sum(str(o[k][1]).startswith('ERR') for k in LAB)
    dk = [k for k in LAB if k in disk]; dsame = sum((rs[k][1], rs[k][2]) == disk[k] for k in dk); notdisk = sum(bool(rs[k][2]) for k in LAB if k not in disk)
    print(f'depth {_FR.FRAGMENT_ENGINE_PARAMS["max_tree_depth"]} ppm {os.environ.get("GL_PPM", 10)} | spectra {len(LAB)} | labelled py {lab(py)} rs {lab(rs)} | errors py {err(py)} rs {err(rs)}')
    print(f'py == rs: identical (smiles + fragment list, same order) {same}/{len(LAB)}, as sets {order}/{len(LAB)}')
    print(f'rs == labels on disk: {dsame}/{len(dk)}; labelled by rs but not on disk {notdisk}')
    print(f'py (now) == labels on disk (py, earlier run): same order {sum((py[k][1], py[k][2]) == disk[k] for k in dk)}/{len(dk)}, as sets {sum(sorted(py[k][2]) == sorted(disk[k][1]) for k in dk)}/{len(dk)}; rs as sets {sum(sorted(rs[k][2]) == sorted(disk[k][1]) for k in dk)}/{len(dk)}')
    a, b = np.array([py[k][3] for k in LAB]), np.array([rs[k][3] for k in LAB])
    print(f'wall ({w} workers) py {tp:.1f}s rs {tr:.1f}s = {tp / tr:.1f}x | per spectrum median py {np.median(a):.3f}s rs {np.median(b):.3f}s, p99 py {np.quantile(a, .99):.2f}s rs {np.quantile(b, .99):.2f}s, sum py {a.sum():.0f}s rs {b.sum():.0f}s = {a.sum() / b.sum():.1f}x')
    bad = [k for k in LAB if py[k][1:3] != rs[k][1:3]][:5]
    for k in bad: print('DIFF', k, SM[k], AD[k], len(py[k][2] or []), len(rs[k][2] or []), py[k][1], rs[k][1])


main()
