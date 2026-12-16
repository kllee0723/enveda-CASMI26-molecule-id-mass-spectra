"""Repair of the simulated part of an fpnet_sim_prep.py work dir (11-11): the simulator writes canonical SMILES, the plan of the npex-range cache holds PubChem SMILES, so the
plan-SMILES lookup of fpnet_sim_prep.py matched only ~1/4 of the simulated records (COCONUT matched, npex range did not). Here every record is matched through the RDKit canonical
SMILES of work/train_structs.parquet (all simulated structures are in it). Rewrites spec_meta / spec_off / spec_mz / spec_it (real part kept as is), atomically per file.
usage: fpnet_sim_prep_fix.py <out dir> <code dir> <cache dir> [<cache dir> ...]"""
import glob, json, os, sys, time
import numpy as np, pandas as pd
from multiprocessing import Pool
out, code = sys.argv[1], sys.argv[2]; sys.path.insert(0, code)
from casmi import chem
from rdkit import Chem, RDLogger; RDLogger.DisableLog('rdApp.*')
W = out + '/work'; T = out + '/tmp_fix'; ALIAS = {'[M+H-2H2O]+': '[M-2H2O+H]+', '[M+CHO2]-': '[M+CH2O2-H]-'}; GID = {}
log = lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True)
def can(s):
    m = Chem.MolFromSmiles(s); return Chem.MolToSmiles(m) if m is not None else None
def shard(job):
    k, path = job; gid, ad, ce, prec, n, mz, it = [], [], [], [], [], [], []; rec = hit = 0
    for l in open(path):
        try: d = json.loads(l)
        except Exception: continue
        rec += 1; g = GID.get(d['smiles'])
        if g is None: g = GID.get(can(d['smiles']))
        if g is None: continue
        hit += 1
        for s in d['spectra']:
            p = np.array(s['pk'], np.float64)
            if len(p) < 3: continue
            a = ALIAS.get(s['adduct'], s['adduct']); v = p[:, 1] ** 2; v /= v.max(); keep = (v >= 1e-3) & (p[:, 0] <= s['p'] + 2.0)
            if keep.sum() < 3 or a not in chem.ADDUCT_IX: continue
            gid.append(g); ad.append(chem.ADDUCT_IX[a]); ce.append(float(s['ce'])); prec.append(float(s['p'])); n.append(int(keep.sum())); mz.append(p[keep, 0].astype(np.float32)); it.append(v[keep].astype(np.float32))
    np.savez(f'{T}/sh_{k}.npz', gid=np.array(gid, np.int64), ad=np.array(ad, np.int16), ce=np.array(ce, np.float32), prec=np.array(prec, np.float64), n=np.array(n, np.int32),
             mz=np.concatenate(mz) if mz else np.zeros(0, np.float32), it=np.concatenate(it) if it else np.zeros(0, np.float32))
    return k, len(gid), rec, hit
def main():
    global GID
    os.makedirs(T, exist_ok=True); st = pd.read_parquet(W + '/train_structs.parquet', columns=['sid', 'smiles', 'sim']); hold = set(pd.read_parquet(W + '/split.parquet').sid)
    with Pool(10) as p: c = p.map(can, st.smiles.tolist(), chunksize=20000)
    GID = {k: int(s) for k, s in zip(c, st.sid) if k is not None and s not in hold}; GID.update({k: int(s) for k, s in zip(st.smiles, st.sid) if s not in hold}); log('lookup', len(GID))
    jobs = []
    for d in sys.argv[3:]:
        for p in sorted(glob.glob(d + '/adduct_*')): jobs += sorted(glob.glob(glob.escape(p) + '/shard_*.jsonl'))
    tot = rec = hit = 0
    with Pool(10) as p:
        for k, n, r, h in p.imap_unordered(shard, list(enumerate(jobs))): tot += n; rec += r; hit += h
    log('shards', len(jobs), 'records', rec, 'matched', hit, f'({hit / rec:.4f})', 'spectra', tot); assert hit / rec > 0.95, 'match rate too low: nothing written'
    meta = pd.read_parquet(W + '/spec_meta.parquet'); real = (meta.lib != 11).values; n_real = int(real.sum()); assert real[:n_real].all(); meta = meta.iloc[:n_real]
    off = np.load(W + '/spec_off.npy')[:n_real + 1]; base = int(off[-1]); mzs, its, offs, M, seen = [np.load(W + '/spec_mz.npy', mmap_mode='r')[:base]], [np.load(W + '/spec_it.npy', mmap_mode='r')[:base]], [off], [], set()
    for k in range(len(jobs)):
        z = np.load(f'{T}/sh_{k}.npz')
        if not len(z['gid']): continue
        key = list(zip(z['gid'].tolist(), z['ad'].tolist(), np.round(z['ce']).astype(int).tolist())); keep = np.array([x not in seen for x in key]); seen.update(key)
        e = np.cumsum(z['n']); s0 = e - z['n']; sel = np.flatnonzero(keep); idx = np.concatenate([np.arange(s0[i], e[i]) for i in sel]) if len(sel) else np.zeros(0, np.int64)
        mzs.append(z['mz'][idx]); its.append(z['it'][idx]); offs.append(base + np.cumsum(z['n'][sel])); base += int(z['n'][sel].sum())
        M.append(pd.DataFrame(dict(sid=z['gid'][sel], adduct_ix=z['ad'][sel], mode=np.where(np.array([chem.ADDUCT_LIST[a][-1] for a in z['ad'][sel]]) == '+', 1, -1).astype(np.int8), precursor_mz=z['prec'][sel], ce_mean=z['ce'][sel].astype(np.float64), ce_n=1, lib=np.int8(11))))
    sim = pd.concat(M, ignore_index=True); meta2 = pd.concat([meta, sim], ignore_index=True); meta2['ce_n'] = meta2.ce_n.fillna(1).astype(np.int64); meta2['lib'] = meta2.lib.astype(np.int8)
    np.save(W + '/spec_mz.new.npy', np.concatenate(mzs)); np.save(W + '/spec_it.new.npy', np.concatenate(its)); np.save(W + '/spec_off.new.npy', np.concatenate(offs).astype(np.int64)); meta2.to_parquet(W + '/spec_meta.new.parquet', index=False)
    assert len(meta2) + 1 == sum(map(len, offs)) and base == sum(map(len, mzs))
    for f in ('spec_mz', 'spec_it', 'spec_off'): os.replace(f'{W}/{f}.new.npy', f'{W}/{f}.npy')
    os.replace(W + '/spec_meta.new.parquet', W + '/spec_meta.parquet')
    log('spectra real', n_real, '+ simulated', len(sim), '(structures', sim.sid.nunique(), ') peaks', base, '| CE', sim.ce_mean.round().value_counts().head(8).to_dict()); log('all done')
main()
