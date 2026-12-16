"""Test-time pipeline helpers (Kaggle and local), the steps of sim_v13g_seeds/run.sh without the eval-only parts.
  nbrs:  seeds = the ranked candidates of a submission csv (top --k per molecule); PubChem rows of the fingerprint cache
         (pubchem_cache.py parts: packed Morgan r2 2048) ordered by Tanimoto to the nearest seed, T >= --tmin, up to
         --cap per molecule (as seed_select_report.py) -> structures.jsonl {"smiles", "mol"}
         python tt_pipe.py nbrs --sub submission.csv --cache DIR [DIR ...] --pc PUBCHEM_TIER_DIR --out structures.jsonl
  plan:  acq_plan.py with the reference tables of tt_ref_build.py: nitrogen structures get the (adduct, CE) set of a
         similar enveda-180 molecule, no-nitrogen ones that of a similar no-nitrogen enveda-np-examples molecule
         python tt_pipe.py plan --structures structures.jsonl --ref tt_ref.pkl --out plan.jsonl
  mix:   simulated rows + real rows (--real_share of the simulated count) -> formula_first_rows.py -> canon_mix.py build
         python tt_pipe.py mix --sim a.jsonl --real real.jsonl --out train.jsonl
"""
import argparse, json, os, pickle, random, subprocess, sys, time
from pathlib import Path
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))


def fp_bits(smiles):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator as G
    RDLogger.DisableLog('rdApp.*')
    g = G.GetMorganGenerator(radius=2, fpSize=2048); out = []
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        out.append(None if m is None else np.packbits(g.GetFingerprintAsNumPy(m)))
    return out


def unpack(x, dev):
    """(n, 256) uint8 on the device -> (n, 2048) fp16 bits, bit order of np.packbits"""
    import torch
    sh = torch.arange(7, -1, -1, device=dev, dtype=torch.uint8)
    return ((x[:, :, None] >> sh) & 1).reshape(x.shape[0], -1).half()


def _seed_list(a):
    import pandas as pd
    sub = pd.read_csv(a.sub, dtype=str, keep_default_na=False); mol, smi = [], []
    for mid, s in zip(sub.molecule_id, sub.smiles):
        for x in [x for x in s.split(';') if x and x != 'C'][:a.k]:
            mol.append(mid); smi.append(x)
    return mol, smi


def nbrs(a):
    """per seed the --top nearest rows (Morgan cache parts or the midx index); --worker/--n_workers split the parts,
    each worker writes <out>.w<k>.npz; with --n_workers 1 (or 'select' afterwards) the structures file is written"""
    import torch
    t0 = time.time(); dev = 'cuda'; mol, smi = _seed_list(a)
    fps = midx_seeds(smi, a.code, a.bits, a.prior) if a.fp == 'midx' else [None if f is None else np.unpackbits(f).astype(bool) for f in fp_bits(smi)]
    keep = [i for i, f in enumerate(fps) if f is not None]; mol = [mol[i] for i in keep]
    S = torch.tensor(np.stack([fps[i] for i in keep]), device=dev).half(); ns = S.sum(1, dtype=torch.float32)
    print(f'{len(keep)} seeds ({a.fp}, {S.shape[1]} bits) of {len(set(mol))} molecules ({time.time() - t0:.0f}s)', flush=True)
    TOP = a.top; bv = torch.zeros((len(keep), 0), device=dev); br = torch.zeros((len(keep), 0), dtype=torch.long, device=dev); nrow = 0

    def scan(x, rows):  # x (n, bits) fp16 on the device, rows (n,) int64 tensor
        nonlocal bv, br
        nx = x.sum(1, dtype=torch.float32)
        for s in range(0, len(S), a.sblock):
            d = (x @ S[s:s + a.sblock].T).float(); d = d / (nx[:, None] + ns[s:s + a.sblock][None, :] - d + 1e-9)
            v, j = torch.topk(d.T, min(TOP, x.shape[0]), dim=1)
            vv = torch.cat([bv[s:s + a.sblock], v], 1); rr = torch.cat([br[s:s + a.sblock], rows[j]], 1); o = torch.topk(vv, min(TOP, vv.shape[1]), dim=1)
            if s == 0:
                nb_v, nb_r = [o.values], [torch.gather(rr, 1, o.indices)]
            else:
                nb_v.append(o.values); nb_r.append(torch.gather(rr, 1, o.indices))
        bv, br = torch.cat(nb_v), torch.cat(nb_r)

    if a.fp == 'midx':
        sp, parts = midx_parts(a.prior); parts = parts[a.worker::a.n_workers]; nb = sp['packed_bytes']; sh = torch.arange(7, -1, -1, device=dev, dtype=torch.uint8)
        for pi, (st, n, arr) in enumerate(parts):
            dense, ok = midx_decode(arr, n, nb, dev); rows_all = torch.arange(st, st + n, device=dev)
            for i in range(0, n, a.chunk):
                k_ = ok[i:i + a.chunk]; d_ = dense[i:i + a.chunk][k_]; x = ((d_[:, :, None] >> sh) & 1).reshape(d_.shape[0], -1)[:, :sp['bits']].half()
                scan(x, rows_all[i:i + a.chunk][k_]); del x, d_
            nrow += n; del dense
            if pi % 20 == 0:
                print(f'part {pi + 1}/{len(parts)}: {nrow:,} rows ({time.time() - t0:.0f}s)', flush=True)
    else:
        files = sorted([p for d in a.cache for p in Path(d).glob('part_*.fp.npy')], key=lambda p: int(p.name.split('.')[0].split('_')[1]))[a.worker::a.n_workers]
        for f in files:
            X = np.load(f, mmap_mode='r'); R = np.load(str(f).replace('.fp.npy', '.row.npy')); nrow += len(R)
            for i in range(0, len(R), a.chunk):
                x = unpack(torch.from_numpy(np.ascontiguousarray(X[i:i + a.chunk])).to(dev), dev); scan(x, torch.from_numpy(R[i:i + a.chunk]).to(dev)); del x
            print(f'{f.name}: {nrow:,} rows ({time.time() - t0:.0f}s)', flush=True)
    np.savez(f'{a.out}.w{a.worker}.npz', v=bv.cpu().numpy().astype(np.float32), r=br.cpu().numpy(), mol=np.array(mol))
    print(f'scan done: {nrow:,} rows, worker {a.worker}/{a.n_workers} ({time.time() - t0:.0f}s)', flush=True)
    if a.n_workers == 1:
        select(a)


def select(a):
    """merge the worker files: per molecule the rows by T to the nearest seed, T >= --tmin, up to --cap"""
    import glob as G
    t0 = time.time(); Z = [np.load(f) for f in sorted(G.glob(f'{a.out}.w*.npz'))]
    mol = Z[0]['mol']; v = np.concatenate([z['v'] for z in Z], 1); r = np.concatenate([z['r'] for z in Z], 1)
    off = np.load(f'{a.pc}/pubchem_tier__pc_off.npy', mmap_mode='r'); smi = np.load(f'{a.pc}/pubchem_tier__pc_smiles.npy', mmap_mode='r'); n = 0; seen = set(); mids = sorted(set(mol.tolist())); T = []
    with open(a.out, 'w') as fo:
        for m in mids:
            k = np.flatnonzero(mol == m); vv = v[k].ravel(); rr = r[k].ravel(); w = vv >= a.tmin; vv, rr = vv[w], rr[w]
            o = np.argsort(-vv, kind='stable'); u, ind = np.unique(rr[o], return_index=True); oo = np.sort(ind)[:a.cap]
            for x, t in zip(rr[o][oo], vv[o][oo]):
                s = bytes(smi[int(off[x]):int(off[x + 1])]).decode()
                if s not in seen:
                    seen.add(s); fo.write(json.dumps({'smiles': s, 'mol': m, 't': round(float(t), 4)}) + '\n'); n += 1; T.append(t)
    print(f'nbrs done: {n:,} structures for {len(mids)} molecules, T median {np.median(T):.3f} q10 {np.percentile(T, 10):.3f} ({time.time() - t0:.0f}s)', flush=True)


def midx_seeds(smiles, code, bits_path, prior):
    """midx fingerprints of the seeds (v3 casmi.chem.raw_fingerprint[fp_bits] = the 'public' view of the prior's
    fingerprint index) mapped to the index's native bit order; None for unparsable SMILES"""
    sys.path.insert(0, code)
    from casmi import chem
    bits = np.load(bits_path); sp = json.load(open(f'{prior}/INDEX.json'))['collections']['pubchem']; nv = sp['views']['public']['native_positions']
    sel = np.memmap(f'{prior}/{nv["file"]}', mode='r', dtype=nv['dtype'], shape=tuple(nv['shape']), offset=int(nv['offset'])).astype(np.int64)
    out = []
    for s in smiles:
        r = chem.raw_fingerprint(s)
        if r is None:
            out.append(None); continue
        pub = np.asarray(r)[bits].astype(bool); nat = np.zeros(sp['bits'], bool); nat[sel] = pub; out.append(nat)
    return out


def midx_parts(prior):
    sp = json.load(open(f'{prior}/INDEX.json'))['collections']['pubchem']
    def arr(rec):
        return np.memmap(f'{prior}/{rec["file"]}', mode='r', dtype=rec['dtype'], shape=tuple(rec['shape']), offset=int(rec['offset']))
    return sp, [(p['start'], p['rows'], {k: arr(v) for k, v in p['arrays'].items()}) for p in sp['parts']]


def midx_decode(a, n, nbytes, dev):
    """one index part -> dense packed native fingerprints (n, nbytes) uint8 on the device, and the valid mask"""
    import torch
    m = torch.from_numpy(np.ascontiguousarray(a['word_mask'])).to(dev); w = torch.from_numpy(np.ascontiguousarray(a['words'])).to(dev)
    sh = torch.arange(8, device=dev, dtype=torch.uint8)  # bitorder little
    present = ((m[:, :, None] >> sh) & 1).reshape(n, -1)[:, :nbytes].bool()
    dense = torch.zeros(n * nbytes, dtype=torch.uint8, device=dev); dense[present.reshape(-1).nonzero().squeeze(1)] = w
    ok = torch.from_numpy(np.ascontiguousarray(a['status'])).to(dev) == 0
    return dense.reshape(n, nbytes), ok


def midxcheck(a):
    """the seed fingerprints of this RDKit equal the index rows (tier SMILES of --n spread rows)"""
    sp, parts = midx_parts(a.prior); off = np.load(f'{a.pc}/pubchem_tier__pc_off.npy', mmap_mode='r'); smi = np.load(f'{a.pc}/pubchem_tier__pc_smiles.npy', mmap_mode='r')
    rows = np.linspace(0, sp['rows'] - 1, a.n).astype(np.int64); bad = 0; tot = 0
    for r in rows:
        k = np.searchsorted([p[0] for p in parts], r, side='right') - 1; st, n, arr = parts[k]; i = r - st
        if arr['status'][i] != 0:
            continue
        lo, hi = int(arr['word_off'][i]), int(arr['word_off'][i + 1]); m = np.unpackbits(arr['word_mask'][i], bitorder='little')[:sp['packed_bytes']].astype(bool)
        d = np.zeros(sp['packed_bytes'], np.uint8); d[m] = arr['words'][lo:hi]; ref = np.unpackbits(d, count=sp['bits'], bitorder='big').astype(bool)
        f = midx_seeds([bytes(smi[int(off[r]):int(off[r + 1])]).decode()], a.code, a.bits, a.prior)[0]; tot += 1; bad += f is None or not (f == ref).all()
    from rdkit import rdBase
    print(f'midx check: {tot - bad}/{tot} rows equal (RDKit {rdBase.rdkitVersion})', flush=True)
    assert bad <= max(1, tot // 20), 'seed fingerprints differ from the index'


def _fp_job(job):
    off_p, smi_p, lo, hi = job
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator as G
    RDLogger.DisableLog('rdApp.*')
    off = np.load(off_p, mmap_mode='r'); smi = np.load(smi_p, mmap_mode='r'); g = G.GetMorganGenerator(radius=2, fpSize=2048)
    fp = np.zeros((hi - lo, 256), np.uint8); ok = np.zeros(hi - lo, bool)
    for n, i in enumerate(range(lo, hi)):
        m = Chem.MolFromSmiles(bytes(smi[int(off[i]):int(off[i + 1])]).decode())
        if m is not None:
            fp[n] = np.packbits(g.GetFingerprintAsNumPy(m)); ok[n] = True
    return lo, fp, ok


def fpbuild(a):
    """fingerprint cache part from the mounted PubChem tier SMILES (rows --lo .. --hi), same format as pubchem_cache.py"""
    from multiprocessing import Pool
    t0 = time.time(); o = Path(a.out); o.mkdir(parents=True, exist_ok=True); off_p, smi_p = f'{a.pc}/pubchem_tier__pc_off.npy', f'{a.pc}/pubchem_tier__pc_smiles.npy'
    hi = min(a.hi, len(np.load(off_p, mmap_mode='r')) - 1); jobs = [(off_p, smi_p, i, min(i + 5000, hi)) for i in range(a.lo, hi, 5000)]; FP, OK = [], []
    with Pool(a.workers) as p:
        for lo, fp, ok in p.imap(_fp_job, jobs):
            FP.append(fp[ok]); OK.append(np.arange(lo, lo + len(ok))[ok])
    np.save(o / f'part_{a.part}.fp.npy', np.concatenate(FP)); np.save(o / f'part_{a.part}.row.npy', np.concatenate(OK).astype(np.int64))
    print(f'fpbuild done: {hi - a.lo:,} rows, {sum(len(x) for x in OK):,} ok, {time.time() - t0:.0f}s ({(hi - a.lo) / (time.time() - t0):.0f}/s, {a.workers} workers)', flush=True)


def plan(a):
    from multiprocessing import Pool
    from scipy.spatial import cKDTree
    sys.path[:0] = [HERE]
    import acq_plan as Q
    from rdkit import Chem
    t0 = time.time(); ref = pickle.load(open(a.ref, 'rb'))
    S = [json.loads(l)['smiles'] for l in open(a.structures)]
    with Pool(a.workers) as p:
        Z = p.map(Q.feat, S, chunksize=200)
    hasN = [Chem.MolFromSmiles(s) is not None and any(x.GetAtomicNum() == 7 for x in Chem.MolFromSmiles(s).GetAtoms()) for s in S]
    n = {True: 0, False: 0}
    with open(a.out, 'w') as f:
        for flag, P, X, K, seed in ((True, ref['P'], ref['X'], ref['K'], 3), (False, ref['PN'], ref['XN'], ref['KN'], 4)):
            ok = [i for i, z in enumerate(Z) if z is not None and hasN[i] == flag]
            if not ok:
                continue
            d, idx = cKDTree(X).query(np.array([Z[i] for i in ok]), k=K, workers=a.workers); rng = np.random.default_rng(seed); ch = idx[np.arange(len(ok)), rng.integers(0, K, len(ok))]
            for i, c in zip(ok, ch):
                f.write(json.dumps({'smiles': S[i], 'spectra': P[c]}) + '\n'); n[flag] += 1
    print(f'plan done: {n[True]:,} nitrogen + {n[False]:,} no-nitrogen structures, {sum(len(json.loads(l)["spectra"]) for l in open(a.out)):,} spectra ({time.time() - t0:.0f}s)', flush=True)


def mix(a):
    t0 = time.time(); L = open(a.sim).readlines(); R = open(a.real).readlines(); random.Random(3).shuffle(R); k = int(len(L) * a.real_share)
    if a.real_only:  # control: as many rows as sim + real would give, all real
        k = int(len(L) * (1 + a.real_share)); L = []; assert k <= len(R), (k, len(R))
    tmp = a.out + '.in.jsonl'; ff = a.out + '.ff.jsonl'
    open(tmp, 'w').writelines(L + R[:k])
    py = sys.executable
    subprocess.run([py, '-W', 'ignore', f'{HERE}/formula_first_rows.py', ff, tmp], check=True, cwd=HERE)
    N = sum(1 for _ in open(ff))
    subprocess.run([py, '-W', 'ignore', f'{HERE}/canon_mix.py', 'build', '--src', ff, '--n', str(N), '--seed', '71', '--out', a.out], check=True, cwd=HERE)
    print(f'mix done: sim {len(L):,} + real {k:,} -> {sum(1 for _ in open(a.out)):,} rows ({time.time() - t0:.0f}s)', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd')
    ap.add_argument('--sub'); ap.add_argument('--cache', nargs='+'); ap.add_argument('--pc'); ap.add_argument('--out'); ap.add_argument('--k', type=int, default=25)
    ap.add_argument('--top', type=int, default=800); ap.add_argument('--tmin', type=float, default=0.4); ap.add_argument('--cap', type=int, default=500)
    ap.add_argument('--chunk', type=int, default=65536); ap.add_argument('--sblock', type=int, default=1000)
    ap.add_argument('--structures'); ap.add_argument('--ref'); ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--sim'); ap.add_argument('--real'); ap.add_argument('--real_share', type=float, default=0.5); ap.add_argument('--real_only', action='store_true')
    ap.add_argument('--fp', default='morgan', choices=['morgan', 'midx']); ap.add_argument('--prior'); ap.add_argument('--code'); ap.add_argument('--bits'); ap.add_argument('--worker', type=int, default=0); ap.add_argument('--n_workers', type=int, default=1)
    ap.add_argument('--n', type=int, default=40); ap.add_argument('--lo', type=int, default=0); ap.add_argument('--hi', type=int, default=10**12); ap.add_argument('--part', type=int, default=900)
    a = ap.parse_args(); {'nbrs': nbrs, 'select': select, 'midxcheck': midxcheck, 'plan': plan, 'mix': mix, 'fpbuild': fpbuild}[a.cmd](a)
