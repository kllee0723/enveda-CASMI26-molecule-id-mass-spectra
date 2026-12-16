"""= glacier_ft_data5.py + memory guard (11-10: one worker grew to 80 GB on a depth-4 molecule and Pool cannot survive a killed worker). Own worker processes instead of Pool; the parent checks each worker every 5 s (RssAnon + VmSwap) and kills one above GL_MEM_GB (default 8) or on one molecule for more than GL_TMAX s (default 120; a normal molecule takes < 1 s, some large ones take minutes at depth 4): its molecule is skipped (skipped.txt) and a new worker starts. extra.jsonl is flushed as it goes.
glacier_ft_data5 = glacier_ft_data4.py + per-molecule cache (magma_cache.py, 11-10: fragments enumerated once per molecule, not per spectrum; spectra are dispatched per molecule; GL_CACHE=0 turns it off).
glacier_ft_data4 = glacier_ft_data3.py + Rust MAGMA core (magma_rs.patch(): generate_fragments + get_frag_masses; rust/magma_fast, 11-10: same fragment sets as Python on 1,400 spectra at depth 3 and 4, checked with magma_rs_check.py; GL_RUST=0 turns it off).
glacier_ft_data3 = glacier_ft_data2.py + env GL_DEPTH (MAGMA max_tree_depth; 11-10 high-CE massbank: depth 4 + GL_PPM 50 explains 0.71 vs 0.41 at 3 / 10).
MAGMA labels for the enveda-180 spectra glacier_ft_data.py left out: it chose molecules by their [M+H]+ spectra, so molecules without [M+H]+ never entered training. Same format and settings (10 ppm, one spectrum per file, top 50). Arc26 python; PYTHONPATH as glacier_ft_data.py.
  python ms2smiles/glacier_ft_data2.py <ms-pred src> <dir with missing.parquet> <workers>   -> extra.jsonl
"""
import contextlib, importlib.util, io, json, multiprocessing as mp, multiprocessing.connection, os, signal, sys, time
from pathlib import Path
import h5py, numpy as np, pandas as pd
src, d, w = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3])
spec = importlib.util.spec_from_file_location('run_magma', f'{src}/ms_pred/magma/run_magma.py'); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
import ms_pred.magma.fragmentation as _FR; _FR.FRAGMENT_ENGINE_PARAMS['max_tree_depth'] = int(os.environ.get('GL_DEPTH', 3))   # glacier_ft_data3: MAGMA tree depth (default 3)
if os.environ.get('GL_RUST', '1') == '1':
    sys.path.insert(0, str(Path(__file__).parent)); import magma_rs, magma_cache; (magma_cache if os.environ.get('GL_CACHE', '1') == '1' else magma_rs).patch(_FR); print('MAGMA core: Rust' + (', per-molecule cache' if os.environ.get('GL_CACHE', '1') == '1' else ''), flush=True)
SHIFT = 1 + float(os.environ.get('GL_SHIFT_PPM', 0)) * 1e-6   # decoy control (label_filter_decoy.py): every peak m/z multiplied, precursor untouched
W = Path('work'); H5 = d / 'spec_files.hdf5'; NAME = {'[M+CH2O2-H]-': '[M+CHO2]-', '[M-2H2O+H]+': '[M+H-2H2O]+'}
m = pd.read_parquet(W / 'meta.parquet', columns=['struct_idx', 'ingest_lib', 'precursor_mz', 'adduct', 'ce']); st = pd.read_parquet(W / 'structs.parquet', columns=['normalized_smiles']); p = np.load(W / 'peaks.npz'); ip, mz, it = p['indptr'], p['mz'], p['intensity']; SM, AD, LAB = {}, {}, {}


def raw(r):
    a, b = mz[ip[r]:ip[r + 1]].astype(float) * SHIFT, it[ip[r]:ip[r + 1]].astype(float); b = b / b.max(); k = b > 0.001; a, b = a[k], b[k]; o = np.argsort(-b)[:50]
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


def work(wid, tq, c):
    while True:
        t = tq.get()
        if t is None:
            return
        c.send(('s', t[0])); c.send(('r', t[0], group(t[1])))   # Connection.send is synchronous: 's' is out before the Rust call (a Queue's feeder thread would wait for the GIL and the parent would watch the wrong molecule)


def mem(pid):
    try:
        return sum(int(l.split()[1]) for l in open(f'/proc/{pid}/status') if l.startswith(('RssAnon:', 'VmSwap:'))) / 1048576
    except Exception:
        return 0.0


def main():
    e = pd.read_parquet(d / 'missing.parquet'); lim = float(os.environ.get('GL_MEM_GB', 8)); tmax = float(os.environ.get('GL_TMAX', 120)); since = {}
    with h5py.File(H5, 'w') as h:
        for r in e.itertuples():
            q = r.Index; name = f'R{q}'; pr = m.precursor_mz.values[q]; txt = [f'>compound {name}', f'>parentmass {pr:.4f}', f'>ionization {NAME.get(r.adduct, r.adduct)}', '>instrument QTOF', '', f'>collision {r.ce:g}'] + [f'{a:.4f} {b:.4f}' for a, b in zip(mz[ip[q]:ip[q + 1]] * SHIFT, it[ip[q]:ip[q + 1]])]
            ds = h.create_dataset(name + '.ms', (1,), dtype=h5py.special_dtype(vlen=str), compression='gzip'); ds[0] = '\n'.join(txt); SM[name] = st.normalized_smiles.values[r.struct_idx]; AD[name] = NAME.get(r.adduct, r.adduct); LAB[name] = q
    t0 = time.time(); k = 0; G = {}
    for x in LAB:
        G.setdefault(SM[x], []).append(x + '.ms')   # one task = all spectra of a molecule (cache hits)
    T = list(G.items()); ctx = mp.get_context('fork'); tq = ctx.Queue()
    for j, (_, v) in enumerate(T):
        tq.put((j, v))
    P, C, cur, left, skipped = {}, {}, {}, len(T), 0

    def spawn(i):
        a, b = ctx.Pipe(duplex=False); P[i] = ctx.Process(target=work, args=(i, tq, b), daemon=True); P[i].start(); b.close(); C[i] = a; cur[i] = None
    for i in range(w):
        spawn(i)
    with open(d / 'extra.jsonl', 'w') as f, open(d / 'skipped.txt', 'w') as sk:
        last = time.time()
        while left:
            for c in mp.connection.wait(list(C.values()), timeout=5):
                i = next(k for k in C if C[k] is c)
                try:
                    x = c.recv()
                except (EOFError, OSError):
                    continue   # dead worker: handled below
                if x[0] == 's':
                    cur[i] = x[1]; since[i] = time.time()
                else:
                    cur[i] = None; left -= 1; dt = time.time() - since[i]
                    if dt > 20:
                        print(f'{dt:.0f} s, {len(T[x[1]][1])} spectra, {sum(bool(y and y[2]) for y in x[2])} labelled: {T[x[1]][0]}', flush=True)
                    for y in x[2]:
                        if y and y[2]:
                            q = LAB[y[0]]; f.write(json.dumps(dict(name=y[0], smiles=y[1], adduct=AD[y[0]], ce=float(m.ce.values[q]), prec=float(m.precursor_mz.values[q]), frags=y[2], raw=raw(q))) + '\n'); k += 1
            if time.time() - last > 5:
                last = time.time(); f.flush()
                for i in list(P):
                    if C[i].poll():
                        continue   # unread messages: look again next round
                    g = mem(P[i].pid); dead = not P[i].is_alive(); slow = cur[i] is not None and time.time() - since[i] > tmax
                    if (g > lim and cur[i] is not None) or slow or dead:
                        if not dead:
                            os.kill(P[i].pid, signal.SIGKILL)
                        P[i].join(); C[i].close(); j = cur[i]
                        if j is not None:
                            left -= 1; skipped += 1; sk.write(f'{T[j][0]}\t{len(T[j][1])}\t{g:.1f}\n'); sk.flush(); print(f'skipped ({"dead" if dead else f"{g:.1f} GB" if g > lim else "slow"}): {len(T[j][1])} spectra, {T[j][0]}', flush=True)
                        spawn(i)
    for i in P:
        tq.put(None)
    print(f'{len(LAB)} spectra, {k} labelled, {skipped} molecules skipped, {time.time() - t0:.0f}s', flush=True)


main()
