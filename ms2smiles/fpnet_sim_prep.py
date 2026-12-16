"""Training data for an FPNet with simulated spectra (11-10, user): the public FPNet (casmi26-v3-models code, train_fpnet.py of casmi26-fold-safe-fpnet) saw real spectra only and has seen
enveda-np-examples. Here: its work/ layout (casmi.traindata.Data) = real spectra of train.parquet + GLACIER simulations from the simulation caches, with every eval v4 molecule
(groups A, B, C: work/ms2smiles/eval_v4/holdout.parquet, mask_keys) in fold 'hold'.
  work/train_structs.parquet  public table + one row per simulated structure that is no training structure (sid continues)
  work/pool_*                 public v2 pool (train + COCONUT) + the simulated structures that are not in it (src 4), mass-sorted; fingerprints by casmi.chem, the public fp_bits
  work/spec_*                 casmi.build.build_spec_cache(train.parquet) + simulated spectra (lib 11; cache intensities are sqrt -> squared; 0.1% floor, peaks <= precursor + 2)
  work/split.parquet          sid, fold ('hold'), group, vset
Caches: one directory per adduct (the current one, else its .old_base2 copy), shards of {smiles, nm, spectra: [{adduct, ce, p, pk}]}; --n limits a cache to the first n structures of its plan_sorted.jsonl.
  arc26 python: python ms2smiles/fpnet_sim_prep.py <out dir> <code dir> <cache dir>[:n] [<cache dir>[:n] ...]      CPU only"""
import glob, json, os, sys, time
import numpy as np, pandas as pd
from multiprocessing import Pool
out, code = sys.argv[1], sys.argv[2]; sys.path.insert(0, code)
from casmi import chem, structs, build
V2 = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/public_backup/datasets/dmitriigluzdov__casmi26-attributed-v4g-reproduction-assets/casmi26-v2-pool/'
W = out + '/work'; T = out + '/tmp'; ALIAS = {'[M+H-2H2O]+': '[M-2H2O+H]+', '[M+CHO2]-': '[M+CH2O2-H]-'}; GID = {}
log = lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True)


def shard(job):
    k, path = job; gid, ad, ce, prec, n, mz, it = [], [], [], [], [], [], []
    for l in open(path):
        try:
            d = json.loads(l)
        except Exception:
            continue
        g = GID.get(d['smiles'])
        if g is None: continue
        for s in d['spectra']:
            p = np.array(s['pk'], np.float64)
            if len(p) < 3: continue
            a = ALIAS.get(s['adduct'], s['adduct']); v = p[:, 1] ** 2; v /= v.max(); keep = (v >= 1e-3) & (p[:, 0] <= s['p'] + 2.0)
            if keep.sum() < 3 or a not in chem.ADDUCT_IX: continue
            gid.append(g); ad.append(chem.ADDUCT_IX[a]); ce.append(float(s['ce'])); prec.append(float(s['p'])); n.append(int(keep.sum())); mz.append(p[keep, 0].astype(np.float32)); it.append(v[keep].astype(np.float32))
    np.savez(f'{T}/sh_{k}.npz', gid=np.array(gid, np.int64), ad=np.array(ad, np.int16), ce=np.array(ce, np.float32), prec=np.array(prec, np.float64), n=np.array(n, np.int32),
             mz=np.concatenate(mz) if mz else np.zeros(0, np.float32), it=np.concatenate(it) if it else np.zeros(0, np.float32))
    return k, len(gid)


def main():
    global GID
    os.makedirs(W, exist_ok=True); os.makedirs(T, exist_ok=True)
    st = pd.read_parquet(V2 + 'train_structs.parquet'); pool = pd.read_parquet(V2 + 'pool_meta.parquet'); pfp = np.load(V2 + 'pool_fp.npy'); bits = np.load(V2 + 'fp_bits.npy')
    H = pd.read_parquet('work/ms2smiles/eval_v4/holdout.parquet'); mask = {k for v in H.mask_keys for k in v} | set(H.inchikey14) | set(H.scorer_key.dropna())
    # 1. simulated structures and shard files
    S, jobs = [], []
    for c in sys.argv[3:]:
        d, n = (c.split(':') + [None])[:2]; lim = int(n) if n else None; smi = [json.loads(l)['smiles'] for i, l in enumerate(open(d + '/plan_sorted.jsonl')) if lim is None or i < lim]; S += smi
        ads = {}
        for p in sorted(glob.glob(d + '/adduct_*')):
            a = os.path.basename(p)[7:]; old = a.endswith('.old_base2'); a = ALIAS.get(a.replace('.old_base2', ''), a.replace('.old_base2', ''))
            if '.old' in a: continue
            if a not in ads or not old: ads[a] = p
        for a, p in ads.items(): jobs += sorted(glob.glob(glob.escape(p) + '/shard_*.jsonl'))   # escape: the adduct names hold [ ]
        log(d, len(smi), 'structures', {a: os.path.basename(p) for a, p in ads.items()})
    S = list(dict.fromkeys(S)); log('simulated structures', len(S), 'shards', len(jobs)); assert jobs
    # 2. keys, formulas, fingerprints
    df, raw = structs.process_smiles(S, workers=16, desc='sim structs'); df['smiles_in'] = [S[i] for i in df.orig_index]; df = df[~df.key.isin(mask)]; raw = raw[df.index.values]; df = df.reset_index(drop=True)
    first = ~df.key.duplicated(); log('structures ok', len(df), 'distinct keys', int(first.sum()), '(eval molecules dropped)')
    fp = np.packbits(structs.unpack_bits(raw[first.values], bits), axis=1); u = df[first].reset_index(drop=True)
    chk = pool.sample(200, random_state=0); d2, r2 = structs.process_smiles(list(chk.smiles), workers=8, desc='check'); same = (np.packbits(structs.unpack_bits(r2, bits), axis=1) == pfp[chk.index.values[d2.orig_index.values]]).all(1).mean(); log('fingerprint check against the public pool:', same); assert same > 0.98, same
    new = ~u.key.isin(set(pool.key)); add = u[new]; P2 = pd.concat([pool[['key', 'smiles', 'formula', 'mass', 'n_heavy', 'src']], add[['key', 'smiles', 'formula', 'mass', 'n_heavy']].assign(src=4)], ignore_index=True); F2 = np.concatenate([pfp, fp[new.values]])
    o = np.argsort(P2.mass.values, kind='stable'); P2 = P2.iloc[o].reset_index(drop=True); P2['pid'] = np.arange(len(P2)); P2.to_parquet(W + '/pool_meta.parquet', index=False); np.save(W + '/pool_fp.npy', F2[o]); np.save(W + '/fp_bits.npy', bits); log('pool', len(pool), '->', len(P2)); del F2, pfp, raw
    k2s = dict(zip(st.key, st.sid)); ns = u[~u.key.isin(k2s)].reset_index(drop=True); ns['sid'] = len(st) + np.arange(len(ns)); k2s.update(zip(ns.key, ns.sid))
    st2 = pd.concat([st.assign(sim=0), ns[['key', 'smiles', 'formula', 'mass', 'n_heavy', 'rawkey', 'sid']].assign(inchikey14=ns.key, sim=1)], ignore_index=True); assert (st2.sid.values == np.arange(len(st2))).all(); st2.to_parquet(W + '/train_structs.parquet', index=False)
    log('structures', len(st), '->', len(st2), '| simulated structures that are training structures:', int(u.key.isin(set(st.key)).sum()))
    sp = st2[st2.key.isin(mask) | st2.inchikey14.isin(mask)][['sid', 'inchikey14', 'key']].assign(fold='hold'); g = H.drop_duplicates('inchikey14').set_index('inchikey14'); sp['group'] = sp.inchikey14.map(g.group); sp['vset'] = sp.inchikey14.map(g.vset); sp.to_parquet(W + '/split.parquet', index=False); log('hold structures', len(sp), sp.group.value_counts(dropna=False).to_dict())
    # 3. real spectra
    build.build_spec_cache('data/train.parquet', W, W + '/train_structs.parquet')
    # 4. simulated spectra
    GID = {s: int(k2s[k]) for s, k in zip(df.smiles_in, df.key)}; t0 = time.time(); tot = 0
    with Pool(16) as p:
        for k, n in p.imap_unordered(shard, list(enumerate(jobs))): tot += n
    log('simulated spectra', tot, f'{time.time() - t0:.0f}s')
    meta = pd.read_parquet(W + '/spec_meta.parquet'); off = np.load(W + '/spec_off.npy'); mzs, its, M, base = [np.load(W + '/spec_mz.npy')], [np.load(W + '/spec_it.npy')], [], int(off[-1]); offs = [off]; n_real = len(meta); seen = set()
    for k in range(len(jobs)):
        z = np.load(f'{T}/sh_{k}.npz')
        if not len(z['gid']): continue
        key = list(zip(z['gid'].tolist(), z['ad'].tolist(), np.round(z['ce']).astype(int).tolist())); keep = np.array([x not in seen for x in key]); seen.update(key)   # an adduct simulated in two directories: first one wins
        e = np.cumsum(z['n']); s0 = e - z['n']; sel = np.flatnonzero(keep); idx = np.concatenate([np.arange(s0[i], e[i]) for i in sel]) if len(sel) else np.zeros(0, np.int64)
        mzs.append(z['mz'][idx]); its.append(z['it'][idx]); offs.append(base + np.cumsum(z['n'][sel])); base += int(z['n'][sel].sum())
        M.append(pd.DataFrame(dict(sid=z['gid'][sel], adduct_ix=z['ad'][sel], mode=np.where(np.array([chem.ADDUCT_LIST[a][-1] for a in z['ad'][sel]]) == '+', 1, -1).astype(np.int8), precursor_mz=z['prec'][sel], ce_mean=z['ce'][sel].astype(np.float64), ce_n=1, lib=np.int8(11))))
    sim = pd.concat(M, ignore_index=True); meta2 = pd.concat([meta, sim], ignore_index=True); meta2['ce_n'] = meta2.ce_n.fillna(1).astype(np.int64); meta2['lib'] = meta2.lib.astype(np.int8)
    meta2.to_parquet(W + '/spec_meta.parquet', index=False); np.save(W + '/spec_off.npy', np.concatenate(offs).astype(np.int64)); np.save(W + '/spec_mz.npy', np.concatenate(mzs)); np.save(W + '/spec_it.npy', np.concatenate(its))
    log('spectra real', n_real, '+ simulated', len(sim), '(structures', sim.sid.nunique(), ') peaks', base, '| adducts', sim.adduct_ix.map(lambda a: chem.ADDUCT_LIST[a]).value_counts().to_dict(), '| CE', sim.ce_mean.round().value_counts().head(8).to_dict()); log('all done')


main()
