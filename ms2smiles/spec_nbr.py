"""(12-05 user "做") spectral neighbours of every test molecule in a spectral library -> references for the edit-reachable bonus.
Same retrieval as build_rag_data.py: every spectrum -> 1 Da bins (m/z <= 1500), sqrt intensity, L2 norm; cosine within the same ion mode;
structure score = max over (query spectra x the structure's spectra); top K structures per molecule. CPU only (scipy sparse library x dense queries).
Library = the local evaluation's library (local_eval/evalG/train_G.parquet = train minus the group's own rows): class-1 truths stay in it, exactly as in the
evaluation's library stage (the earlier edit test blocked every A/B structure).  Kaggle use: library = train.parquet, queries = test.parquet.
  [SPEC_NBR_CACHE=DIR] python ms2smiles/spec_nbr.py LIBRARY.parquet TEST.parquet OUT.json [K=8]   (DIR: library cache, built on first use)"""
import json, sys, time
import numpy as np, pyarrow.parquet as pq, scipy.sparse as sp
import os, torch
DEV = torch.device(os.environ.get('SPEC_NBR_DEVICE', 'cpu')); QB = int(os.environ.get('SPEC_NBR_QB', '128'))
if DEV.type == 'cpu': torch.set_num_threads(int(os.environ.get('SPEC_NBR_THREADS', '8')))

LIB, TEST, OUT = sys.argv[1:4]; K = int(sys.argv[4]) if len(sys.argv) > 4 else 8; NB = 1501; t0 = time.time()
log = lambda *x: print(f'{time.time() - t0:6.0f}s', *x, flush=True)


def binned(table):
    """list columns -> CSR (rows x NB) of sqrt intensities summed per 1 Da bin, L2-normalised."""
    mz = table.column('ms2_mzs').combine_chunks(); it = table.column('ms2_normalized_intensities').combine_chunks()
    off = mz.offsets.to_numpy(); m = mz.flatten().to_numpy(zero_copy_only=False); v = it.flatten().to_numpy(zero_copy_only=False)
    row = np.repeat(np.arange(len(off) - 1), np.diff(off)); b = np.rint(m).astype(np.int64); ok = (b >= 0) & (b < NB) & np.isfinite(v) & (v > 0)
    X = sp.csr_matrix((np.sqrt(v[ok]).astype(np.float32), (row[ok], b[ok])), shape=(len(off) - 1, NB)); X.sum_duplicates()
    n = np.sqrt(np.asarray(X.multiply(X).sum(1)).ravel()); n[n == 0] = 1
    return sp.diags(1 / n).dot(X).tocsr()


import os
CACHE = os.environ.get('SPEC_NBR_CACHE')   # (12-06 user "可以提前做缓存吗") directory: lib.npz (CSR float16 / int16 + mode / key) + smiles.npy; built once, then only loaded
_CF = ('data', 'indices', 'indptr', 'shape', 'mode', 'key')


def stream(chunk=200000):
    """(12-06 d24m4 smoke: the full-library build peaked at 33.6 GB RSS -> Kaggle OOM kill) streaming version, same result: library read in batches of
    `chunk` spectra, each batch binned and multiplied with the queries at once, only best[mode] = (structures of that mode, sorted keys) x (query
    molecules of that mode) maxima are kept. Structure order / first-occurrence SMILES as the in-memory path (sorted keys, first row in file order)."""
    import pyarrow as pa, pyarrow.compute as pc
    pf = pq.ParquetFile(LIB); meta = pf.read(columns=['ionization_mode', 'inchikey14', 'normalized_smiles'])
    lmode_all = np.array(meta.column('ionization_mode').to_pylist()); keys_all = meta.column('inchikey14').combine_chunks()
    qt = pq.read_table(TEST, columns=['ms2_mzs', 'ms2_normalized_intensities', 'ionization_mode', 'molecule_id'])
    Q = binned(qt).toarray(); qmode = np.array(qt.column('ionization_mode').to_pylist()); qmol = np.array(qt.column('molecule_id').to_pylist())
    st = {}
    for mode in sorted(set(qmode)):
        li = np.where(lmode_all == mode)[0]
        if not len(li): continue
        kk = np.array(keys_all.take(pa.array(li)).to_pylist(), dtype=object)
        skeys, first, code = np.unique(kk, return_index=True, return_inverse=True)   # sorted keys; first occurrence (file order) per structure
        ssmi = meta.column('normalized_smiles').take(pa.array(li[first])).to_pylist()
        qi = np.where(qmode == mode)[0]; mols = sorted(set(qmol[qi]), key=lambda m: list(qmol).index(m)); mcol = {m: j for j, m in enumerate(mols)}
        rowcode = np.full(len(lmode_all), -1, np.int64); rowcode[li] = code
        st[mode] = dict(skeys=skeys, ssmi=ssmi, qi=qi, mols=mols, qm=np.array([mcol[qmol[q]] for q in qi]), rowcode=rowcode,
                        best=np.full((len(skeys), len(mols)), -1.0, np.float32), Qt=torch.from_numpy(Q[qi].T.copy()).to(DEV), n=len(li))
    del meta, keys_all, kk
    off = 0
    for b in pf.iter_batches(batch_size=chunk, columns=['ms2_mzs', 'ms2_normalized_intensities']):
        t = pa.Table.from_batches([b]); X = binned(t); n = X.shape[0]
        for mode, s in st.items():
            rc = s['rowcode'][off:off + n]; rows = np.where(rc >= 0)[0]
            if not len(rows): continue
            Xm = X[rows]; c = rc[rows]
            Xt = torch.sparse_csr_tensor(torch.from_numpy(Xm.indptr.astype(np.int64)), torch.from_numpy(Xm.indices.astype(np.int64)),
                                         torch.from_numpy(Xm.data.astype(np.float32)), size=Xm.shape).to(DEV)
            S = torch.sparse.mm(Xt, s['Qt']).cpu().numpy()                     # rows x query spectra
            Sm = np.full((len(rows), len(s['mols'])), -1.0, np.float32)         # rows x query molecules (max over the molecule's spectra)
            for j in range(len(s['mols'])):
                cols = np.where(s['qm'] == j)[0]; Sm[:, j] = S[:, cols].max(1)
            o = np.argsort(c, kind='stable'); c = c[o]; Sm = Sm[o]; u, st0 = np.unique(c, return_index=True)
            red = np.maximum.reduceat(Sm, st0, axis=0); s['best'][u] = np.maximum(s['best'][u], red)
        off += n; del X, t
    log('library streamed', off, 'spectra')
    res = {}
    for mode, s in st.items():
        for j, m in enumerate(s['mols']):
            sc = s['best'][:, j]; top = np.argsort(-sc)[:K]; res.setdefault(m, []).extend([[float(sc[t]), s['ssmi'][t], s['skeys'][t]] for t in top])
        log('mode', mode, 'library rows', s['n'], 'structures', len(s['skeys']), 'query spectra', len(s['qi']))
    return res


if not CACHE:   # (12-06) default (Kaggle): streaming, low memory
    res = stream(int(os.environ.get('SPEC_NBR_CHUNK', '50000')))   # (12-06) 50k spectra per batch
    out = {m: [[s, smi] for s, smi, _ in sorted(v, key=lambda x: -x[0])[:K]] for m, v in res.items()}
    json.dump(out, open(OUT, 'w')); log('molecules', len(out), '->', OUT); sys.exit(0)
if CACHE and all(os.path.exists(f'{CACHE}/{n}.npy') for n in _CF + ('smiles',)):   # (12-06) one .npy per array (the npz lost indptr / shape once)
    z = {n: np.load(f'{CACHE}/{n}.npy', allow_pickle=False) for n in _CF}
    L = sp.csr_matrix((z['data'].astype(np.float32), z['indices'].astype(np.int32), z['indptr']), shape=tuple(z['shape']))
    lmode = np.where(z['mode'] == 1, 'positive', 'negative'); lkey = z['key'].astype(object); lsmi = np.load(f'{CACHE}/smiles.npy', allow_pickle=True).tolist()
    log('library cache loaded', CACHE)
else:
    lt = pq.read_table(LIB, columns=['ms2_mzs', 'ms2_normalized_intensities', 'ionization_mode', 'inchikey14', 'normalized_smiles'])
    L = binned(lt); lmode = np.array(lt.column('ionization_mode').to_pylist()); lkey = np.array(lt.column('inchikey14').to_pylist(), dtype=object)
    lsmi = lt.column('normalized_smiles').to_pylist(); del lt
    if CACHE:
        os.makedirs(CACHE, exist_ok=True); assert set(lmode) <= {'positive', 'negative'}, set(lmode)
        for n, v in (('data', L.data.astype(np.float32)), ('indices', L.indices.astype(np.int16)), ('indptr', L.indptr), ('shape', np.array(L.shape)),
                     ('mode', (lmode == 'positive').astype(np.int8)), ('key', np.array(lkey, dtype='<U14'))):   # (12-06) fp32 data: fp16 reordered near-ties in 107/400
            np.save(f'{CACHE}/{n}.npy', v)
        np.save(f'{CACHE}/smiles.npy', np.array(lsmi, dtype=object), allow_pickle=True); log('library cache written', CACHE)
log('library', L.shape, 'nnz', L.nnz)
qt = pq.read_table(TEST, columns=['ms2_mzs', 'ms2_normalized_intensities', 'ionization_mode', 'molecule_id'])
Q = binned(qt).toarray(); qmode = np.array(qt.column('ionization_mode').to_pylist()); qmol = np.array(qt.column('molecule_id').to_pylist())
res = {}
for mode in sorted(set(qmode)):
    li = np.where(lmode == mode)[0]
    if not len(li): continue
    keys = lkey[li]; order = np.argsort(keys, kind='stable'); li = li[order]; keys = keys[order]
    starts = np.r_[0, np.where(keys[1:] != keys[:-1])[0] + 1]; skeys = keys[starts]; ssmi = [lsmi[li[s]] for s in starts]
    Lm = L[li]; qi = np.where(qmode == mode)[0]; best = {}
    # (12-06 user "改") torch: SPEC_NBR_DEVICE=cuda on a free GPU, else multi-threaded CPU; per-structure max by segment_reduce (rows sorted by structure)
    Lt = torch.sparse_csr_tensor(torch.from_numpy(Lm.indptr.astype(np.int64)), torch.from_numpy(Lm.indices.astype(np.int64)),
                                 torch.from_numpy(Lm.data.astype(np.float32)), size=Lm.shape).to(DEV)
    lengths = torch.from_numpy(np.diff(np.r_[starts, len(li)])).to(DEV)
    for c in range(0, len(qi), QB):
        qq = qi[c:c + QB]; S = torch.sparse.mm(Lt, torch.from_numpy(Q[qq].T.copy()).to(DEV))       # (library rows of this mode) x (queries)
        Smax = torch.segment_reduce(S, 'max', lengths=lengths, axis=0).cpu().numpy()                 # per structure
        for j, q in enumerate(qq):
            m = qmol[q]; cur = best.get(m)
            best[m] = Smax[:, j] if cur is None else np.maximum(cur, Smax[:, j])
    for m, s in best.items():
        top = np.argsort(-s)[:K]; res.setdefault(m, []).extend([[float(s[t]), ssmi[t], skeys[t]] for t in top])
    log('mode', mode, 'library rows', len(li), 'structures', len(starts), 'query spectra', len(qi))
out = {m: [[s, smi] for s, smi, _ in sorted(v, key=lambda x: -x[0])[:K]] for m, v in res.items()}
json.dump(out, open(OUT, 'w')); log('molecules', len(out), '->', OUT)
