"""GLACIER fine-tune data: MAGMA fragment labels (ms-pred main code, 10 ppm) per real enveda-180 [M+H]+ spectrum, molecules outside eval v4, and real test spectra of eval v4 group A.
Arc26 python; PYTHONPATH = ms-pred main src, glacier shim, ice site.
  python ms2smiles/glacier_ft_data.py <ms-pred src> <out dir> <train molecules> <workers>
Writes train.jsonl (name, smiles, adduct, ce, prec, frags, raw) and test.jsonl (vset, cls, smiles, adduct, ce, prec, raw). raw = sqrt(I / max), top 50 above 0.1%, as MAGMA and GLACIER's training see it.
"""
import contextlib, importlib.util, io, json, multiprocessing as mp, os, sys, time
from pathlib import Path
import h5py, numpy as np, pandas as pd
src, d, n, w = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); d.mkdir(parents=True, exist_ok=True)
spec = importlib.util.spec_from_file_location('run_magma', f'{src}/ms_pred/magma/run_magma.py'); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
W, ADD, H5 = Path('work'), '[M+H]+', d / 'spec_files.hdf5'
# GL_ADDS: labels other adducts of the same molecules instead of [M+H]+ (train.jsonl then holds only these); test.jsonl gets every adduct of the 10, under ms-pred's names
OTHER = [x for x in os.environ.get('GL_ADDS', '').split(',') if x]
NAME = {'[M+CH2O2-H]-': '[M+CHO2]-', '[M-2H2O+H]+': '[M+H-2H2O]+'}
TEST_ADDS = [ADD, '[M-H]-', '[M+Na]+', '[M+CH2O2-H]-', '[M+NH4]+', '[M-H2O+H]+', '[M+Cl]-', '[M+K]+', '[M-2H2O+H]+', '[M-H2O-H]-'] if OTHER else [ADD]
m = pd.read_parquet(W / 'meta.parquet', columns=['struct_idx', 'ingest_lib', 'precursor_mz', 'adduct', 'ce']); st = pd.read_parquet(W / 'structs.parquet', columns=['inchikey14', 'normalized_smiles', 'formula'])
H = pd.read_parquet(W / 'ms2smiles/eval_v4/holdout.parquet'); ex = {x for v in H.mask_keys for x in v}
p = np.load(W / 'peaks.npz'); ip, mz, it = p['indptr'], p['mz'], p['intensity']
SM, AD, LAB = {}, {}, {}
NPX = set()


def raw(r, prec):
    a, b = mz[ip[r]:ip[r + 1]].astype(float), it[ip[r]:ip[r + 1]].astype(float)
    b = b / b.max(); k = b > 0.001; a, b = a[k], b[k]; o = np.argsort(-b)[:50]
    return [[round(float(x), 4), round(float(np.sqrt(y)), 4)] for x, y in zip(a[o], b[o])]


def one(name):
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            r = M.magma_augmentation(name, H5, SM, AD, max_peaks=50, debug=False, ppm_diff=10, merge_specs=False)
    except Exception:
        return None
    if not r or not r[1]:
        return None
    s = r[1][0][1]
    return name[:-3], s.root_canonical_smiles, [str(int(x)) for x in (s.int_frags or [])]


def main():
    e = m[(m.ingest_lib == 'enveda-180') & (m.adduct == ADD) & m.ce.notna()]; e = e[~pd.Series(st.inchikey14.values[e.struct_idx.values], index=e.index).isin(ex)]
    S = pd.Series(e.struct_idx.unique()).sample(min(n, e.struct_idx.nunique()), random_state=7).values; e = e[e.struct_idx.isin(S)]
    if OTHER:
        e = m[(m.ingest_lib == 'enveda-180') & m.adduct.isin(OTHER) & m.ce.notna() & m.struct_idx.isin(S)]
    with h5py.File(H5, 'w') as h:
        for r in e.itertuples():
            name = f'R{r.Index}'; txt = [f'>compound {name}', f'>parentmass {r.precursor_mz:.4f}', f'>ionization {NAME.get(r.adduct, r.adduct)}', '>instrument QTOF', '', f'>collision {r.ce:g}'] + [f'{a:.4f} {b:.4f}' for a, b in zip(mz[ip[r.Index]:ip[r.Index + 1]], it[ip[r.Index]:ip[r.Index + 1]])]
            ds = h.create_dataset(name + '.ms', (1,), dtype=h5py.special_dtype(vlen=str), compression='gzip'); ds[0] = '\n'.join(txt)
            SM[name] = st.normalized_smiles.values[r.struct_idx]; AD[name] = NAME.get(r.adduct, r.adduct); LAB[name] = r
        # enveda-np-examples spectra of group C (their training use spends that group's npex column): labelled in the same way, written to train_npex.jsonl
        C = H[(H.group == 'C') & (H.vset == 'npex')].struct_idx.values
        x = m[(m.ingest_lib == 'enveda-np-examples') & m.adduct.isin(TEST_ADDS) & m.ce.notna() & m.struct_idx.isin(C)]
        for r in x.itertuples():
            name = f'R{r.Index}'; txt = [f'>compound {name}', f'>parentmass {r.precursor_mz:.4f}', f'>ionization {NAME.get(r.adduct, r.adduct)}', '>instrument QTOF', '', f'>collision {r.ce:g}'] + [f'{a:.4f} {b:.4f}' for a, b in zip(mz[ip[r.Index]:ip[r.Index + 1]], it[ip[r.Index]:ip[r.Index + 1]])]
            ds = h.create_dataset(name + '.ms', (1,), dtype=h5py.special_dtype(vlen=str), compression='gzip'); ds[0] = '\n'.join(txt)
            SM[name] = st.normalized_smiles.values[r.struct_idx]; AD[name] = NAME.get(r.adduct, r.adduct); LAB[name] = r; NPX.add(name)
    t0 = time.time(); kept = 0
    fx = open(d / 'train_npex.jsonl', 'w')
    with mp.get_context('fork').Pool(w) as pool, open(d / 'train.jsonl', 'w') as f:
        for x in pool.imap_unordered(one, [x + '.ms' for x in LAB], chunksize=8):
            if x and x[2]:
                r = LAB[x[0]]; (fx if x[0] in NPX else f).write(json.dumps(dict(name=x[0], smiles=x[1], adduct=AD[x[0]], ce=float(r.ce), prec=float(r.precursor_mz), frags=x[2], raw=raw(r.Index, r.precursor_mz))) + '\n'); kept += 1
    fx.close(); print(f'npex of group C: {len(NPX)} spectra', flush=True)
    print(f'train: {n} molecules, {len(LAB)} spectra, {kept} labelled, {time.time() - t0:.0f}s', flush=True)
    A = H[H.group == 'A']; lib = m.ingest_lib.values; add = m.adduct.values; sid = m.struct_idx.values; out = 0
    with open(d / 'test.jsonl', 'w') as f:
        for r in A.itertuples():
            for q in np.flatnonzero((sid == r.struct_idx) & (lib == r.query_lib) & np.isin(add, TEST_ADDS)):
                ce = m.ce.values[q]
                if ce == ce:
                    f.write(json.dumps(dict(vset=r.vset, cls=int(r.cls), smiles=SM.get('', r.smiles), adduct=NAME.get(add[q], add[q]), ce=float(ce), prec=float(m.precursor_mz.values[q]), raw=raw(q, m.precursor_mz.values[q]))) + '\n'); out += 1
    print('test spectra', out, A.vset.value_counts().to_dict(), flush=True)


if __name__ == '__main__':
    main()
