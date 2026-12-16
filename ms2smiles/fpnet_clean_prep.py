"""(11-21 user "模拟完后训fpnet base版 ... 按从头训来准备 / COCONUT 模拟谱可以沿用旧的，但npex近邻应该更新") Clean-split FPNet base data,
derived from fpnet_sim_prep.py (work/ layout of casmi.traindata.Data):
  split    eval v4 A + B molecules (exclude_ab_v1 reason 'heldout' + their mask_keys / scorer keys) -> fold 'hold' (group A / B, evaluated);
           every other exclude_ab_v1 structure (A/B neighbours: fingerprint / spectral) -> fold 'drop' (never trained, not evaluated);
           group C and its neighbours stay in training (keep_npex_c rule), npex at natural frequency (rule 10, base).
  sims     assembled finals (smiles, nm, spectra [{adduct, ce, ces, merged, p, pk}]): npex range re-simulated with the clean C production GLACIER
           (sim_clean/{npex,ext2m}/final) + COCONUT kept from sim3_v5final/coconut (old production weights, user 11-21); exclude_ab_v1 structures dropped;
           merged spectra keep their CE list length (ce_n) and are de-duplicated by (structure, adduct, mean CE, ce_n).
Train with fpnet_sim_train2.py --holdout hold,drop.
  arc26 python: python ms2smiles/fpnet_clean_prep.py <out dir> <code dir> <final dir> [<final dir> ...]      CPU only"""
import glob, gzip, json, os, sys, time
import numpy as np, pandas as pd
from multiprocessing import Pool
out, code = sys.argv[1], sys.argv[2]; sys.path.insert(0, code)
from casmi import chem, structs, build
V2 = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/public_backup/datasets/dmitriigluzdov__casmi26-attributed-v4g-reproduction-assets/casmi26-v2-pool/'
W = out + '/work'; T = out + '/tmp'; ALIAS = {'[M+H-2H2O]+': '[M-2H2O+H]+', '[M+CHO2]-': '[M+CH2O2-H]-'}; GID = {}
log = lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True)


def shard(job):
    k, path = job; gid, ad, ce, prec, n, mz, it, cn = [], [], [], [], [], [], [], []
    for l in (gzip.open(path, 'rt') if path.endswith('.gz') else open(path)):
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
            gid.append(g); ad.append(chem.ADDUCT_IX[a]); ce.append(float(s['ce'])); cn.append(len(s.get('ces') or [s['ce']])); prec.append(float(s['p'])); n.append(int(keep.sum())); mz.append(p[keep, 0].astype(np.float32)); it.append(v[keep].astype(np.float32))
    np.savez(f'{T}/sh_{k}.npz', gid=np.array(gid, np.int64), ad=np.array(ad, np.int16), ce=np.array(ce, np.float32), prec=np.array(prec, np.float64), n=np.array(n, np.int32), cn=np.array(cn, np.int32),
             mz=np.concatenate(mz) if mz else np.zeros(0, np.float32), it=np.concatenate(it) if it else np.zeros(0, np.float32))
    return k, len(gid)


def _smiles_of(path):
    return [json.loads(l)['smiles'] for l in gzip.open(path, 'rt')]


def main():
    global GID
    os.makedirs(W, exist_ok=True); os.makedirs(T, exist_ok=True)
    st = pd.read_parquet(V2 + 'train_structs.parquet'); pool = pd.read_parquet(V2 + 'pool_meta.parquet'); pfp = np.load(V2 + 'pool_fp.npy'); bits = np.load(V2 + 'fp_bits.npy')
    HG = list(os.environ.get('HOLD_GROUPS', 'AB'))   # (11-22 user "剔除ab近邻，加回a和a近邻") HOLD_GROUPS=B: hold B + drop B neighbours only, A and A-only neighbours train
    H = pd.read_parquet('work/ms2smiles/eval_v4/holdout.parquet'); H = H[H.group.isin(HG)]
    holdk = {k for v in H.mask_keys for k in v} | set(H.inchikey14) | set(H.scorer_key.dropna())
    X = pd.read_parquet('work/ms2smiles/eval_v4/exclude_ab_v1.parquet'); X = X[X.groups.map(lambda g: any(x in g for x in HG))]; log('HOLD_GROUPS', HG); mask = set(X.inchikey14) | holdk; dropk = mask - holdk
    if os.environ.get('NO_EXCLUDE') == '1':   # (11-22 user "包含所有可用数据的fpnet生产版…不剔除任何数据") production: nothing held out or dropped
        holdk, mask, dropk = set(), set(), set(); log('NO_EXCLUDE=1: production data, no hold / drop, every simulated structure kept')
    log('A/B hold keys', len(holdk), '| exclude_ab_v1', len(X), '| drop-only keys', len(dropk))
    # 1. simulated structures and shard files
    S, jobs = [], []
    for d in sys.argv[3:]:
        fs = sorted(glob.glob(d + '/final_*.jsonl.gz')); assert fs, d; jobs += fs
        with Pool(int(os.environ.get('PREP_WORKERS', 16))) as p: smi = [x for part in p.map(_smiles_of, fs) for x in part]
        S += smi; log(d, len(fs), 'files', len(smi), 'structures')
    S = list(dict.fromkeys(S)); log('simulated structures', len(S), 'shards', len(jobs)); assert jobs
    # 2. keys, formulas, fingerprints. (11-22 user "为什么不使用缓存") SMILES already processed by earlier preps (STRUCT_CACHE_DIRS = their work dirs:
    #    train_structs sim rows give key / rawkey / formula / mass / n_heavy, pool_fp the same selected bits) are reused; only the rest go through RDKit
    #    (fingerprints unpacked in 200k blocks: 6.1M x 16,551 raw bits at 1 byte / bit = 100 GB swap thrash on 11-22). The result is cached in W.
    cols = ['smiles', 'formula', 'mass', 'n_heavy', 'key', 'rawkey']; CP, CF = W + '/sim_structs_cache.parquet', W + '/sim_structs_cache_fp.npy'
    if os.path.exists(CP) and os.path.exists(CF):
        df = pd.read_parquet(CP); fpa = np.load(CF)
        assert len(fpa) == len(df) and df.n_in.iloc[0] == len(S) and all(S[i] == t for i, t in zip(df.orig_index.values[::50000], df.smiles_in.values[::50000])), 'stale structure cache'
        df = df.drop(columns='n_in'); log('structure cache reused', len(df))
    else:
        cd, cf = [], []
        for cw in [x for x in os.environ.get('STRUCT_CACHE_DIRS', '').split(',') if x]:
            assert np.array_equal(np.load(cw + '/fp_bits.npy'), bits), cw
            ts = pd.read_parquet(cw + '/train_structs.parquet', columns=cols + ['sim']); ts = ts[ts.sim == 1].drop(columns='sim')
            pk = pd.read_parquet(cw + '/pool_meta.parquet', columns=['key']).key.values; k2p = pd.Series(np.arange(len(pk)), index=pk); k2p = k2p[~k2p.index.duplicated()]
            ts = ts[ts.key.isin(k2p.index) & ts.smiles.notna()].reset_index(drop=True); pfc = np.load(cw + '/pool_fp.npy', mmap_mode='r')
            cd.append(ts); cf.append(np.asarray(pfc[np.sort(k2p.loc[ts.key].values)])[np.argsort(np.argsort(k2p.loc[ts.key].values, kind='stable'), kind='stable')]); log('cache', cw, len(ts))
        C = pd.concat(cd, ignore_index=True) if cd else pd.DataFrame(columns=cols); CFP = np.concatenate(cf) if cf else np.zeros((0, (len(bits) + 7) // 8), np.uint8)
        keep = ~C.smiles.duplicated().values; C = C[keep].reset_index(drop=True); CFP = CFP[keep]
        idx = pd.Index(C.smiles.values).get_indexer(S); hit = np.where(idx >= 0)[0]; miss = np.where(idx < 0)[0]; log('structure cache hits', len(hit), '/', len(S), '-> RDKit for', len(miss))
        dh = C.iloc[idx[hit]].reset_index(drop=True); dh['orig_index'] = hit; fh = CFP[idx[hit]]; del C, CFP
        rng_ = np.random.default_rng(0); sm = rng_.choice(len(dh), size=min(300, len(dh)), replace=False) if len(dh) else np.zeros(0, int)
        if len(sm):   # cached values must equal a fresh RDKit run
            d3, r3 = structs.process_smiles(list(dh.smiles.values[sm]), workers=8, desc='cache check'); f3 = np.packbits(structs.unpack_bits(r3, bits), axis=1); j = sm[d3.orig_index.values]
            ok = ((d3.key.values == dh.key.values[j]) & (d3.formula.values == dh.formula.values[j]) & (f3 == fh[j]).all(1)).mean(); log('cache check vs RDKit (key + formula + fingerprint):', ok); assert ok > 0.99, ok
        dm, rm = structs.process_smiles([S[i] for i in miss], workers=int(os.environ.get('PREP_WORKERS', 16)), desc='sim structs')
        fm = np.concatenate([np.packbits(structs.unpack_bits(rm[i:i + 200000], bits), axis=1) for i in range(0, len(rm), 200000)]) if len(rm) else np.zeros((0, fh.shape[1]), np.uint8); del rm
        dm['orig_index'] = miss[dm.orig_index.values]
        df = pd.concat([dh[cols + ['orig_index']], dm[cols + ['orig_index']]], ignore_index=True); fpa = np.concatenate([fh, fm]); del fh, fm
        o = np.argsort(df.orig_index.values, kind='stable'); df = df.iloc[o].reset_index(drop=True); fpa = fpa[o]; df['smiles_in'] = [S[i] for i in df.orig_index]
        df.assign(n_in=len(S)).to_parquet(CP, index=False); np.save(CF, fpa); log('structure cache written', CP)
    df = df[~df.key.isin(mask)]; fpa = fpa[df.index.values]; df = df.reset_index(drop=True)
    first = ~df.key.duplicated(); log('structures ok', len(df), 'distinct keys', int(first.sum()), '(eval molecules dropped)')
    fp = fpa[first.values]; del fpa; u = df[first].reset_index(drop=True)
    chk = pool.sample(200, random_state=0); d2, r2 = structs.process_smiles(list(chk.smiles), workers=8, desc='check'); same = (np.packbits(structs.unpack_bits(r2, bits), axis=1) == pfp[chk.index.values[d2.orig_index.values]]).all(1).mean(); log('fingerprint check against the public pool:', same); assert same > 0.98, same
    new = ~u.key.isin(set(pool.key)); add = u[new]; P2 = pd.concat([pool[['key', 'smiles', 'formula', 'mass', 'n_heavy', 'src']], add[['key', 'smiles', 'formula', 'mass', 'n_heavy']].assign(src=4)], ignore_index=True); F2 = np.concatenate([pfp, fp[new.values]])
    o = np.argsort(P2.mass.values, kind='stable'); P2 = P2.iloc[o].reset_index(drop=True); P2['pid'] = np.arange(len(P2)); P2.to_parquet(W + '/pool_meta.parquet', index=False); np.save(W + '/pool_fp.npy', F2[o]); np.save(W + '/fp_bits.npy', bits); log('pool', len(pool), '->', len(P2)); del F2, pfp   # raw freed after the block unpack (11-22)
    k2s = dict(zip(st.key, st.sid)); ns = u[~u.key.isin(k2s)].reset_index(drop=True); ns['sid'] = len(st) + np.arange(len(ns)); k2s.update(zip(ns.key, ns.sid))
    st2 = pd.concat([st.assign(sim=0), ns[['key', 'smiles', 'formula', 'mass', 'n_heavy', 'rawkey', 'sid']].assign(inchikey14=ns.key, sim=1)], ignore_index=True); assert (st2.sid.values == np.arange(len(st2))).all(); st2.to_parquet(W + '/train_structs.parquet', index=False)
    log('structures', len(st), '->', len(st2), '| simulated structures that are training structures:', int(u.key.isin(set(st.key)).sum()))
    sp = st2[st2.key.isin(mask) | st2.inchikey14.isin(mask)][['sid', 'inchikey14', 'key']].copy(); ish = sp.key.isin(holdk) | sp.inchikey14.isin(holdk)
    sp['fold'] = np.where(ish, 'hold', 'drop'); g = H.drop_duplicates('inchikey14').set_index('inchikey14'); sp['group'] = np.where(ish, sp.inchikey14.map(g.group), None); sp['vset'] = np.where(ish, sp.inchikey14.map(g.vset), None)
    sp.to_parquet(W + '/split.parquet', index=False); log('split: hold', int(ish.sum()), sp[ish].group.value_counts(dropna=False).to_dict(), '| drop', int((~ish).sum()))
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
        key = list(zip(z['gid'].tolist(), z['ad'].tolist(), np.round(z['ce']).astype(int).tolist(), z['cn'].tolist())); keep = np.array([x not in seen for x in key]); seen.update(key)   # an adduct simulated in two directories: first one wins
        e = np.cumsum(z['n']); s0 = e - z['n']; sel = np.flatnonzero(keep); idx = np.concatenate([np.arange(s0[i], e[i]) for i in sel]) if len(sel) else np.zeros(0, np.int64)
        mzs.append(z['mz'][idx]); its.append(z['it'][idx]); offs.append(base + np.cumsum(z['n'][sel])); base += int(z['n'][sel].sum())
        M.append(pd.DataFrame(dict(sid=z['gid'][sel], adduct_ix=z['ad'][sel], mode=np.where(np.array([chem.ADDUCT_LIST[a][-1] for a in z['ad'][sel]]) == '+', 1, -1).astype(np.int8), precursor_mz=z['prec'][sel], ce_mean=z['ce'][sel].astype(np.float64), ce_n=z['cn'][sel].astype(np.int64), lib=np.int8(11))))
    sim = pd.concat(M, ignore_index=True); meta2 = pd.concat([meta, sim], ignore_index=True); meta2['ce_n'] = meta2.ce_n.fillna(1).astype(np.int64); meta2['lib'] = meta2.lib.astype(np.int8)
    meta2.to_parquet(W + '/spec_meta.parquet', index=False); np.save(W + '/spec_off.npy', np.concatenate(offs).astype(np.int64)); np.save(W + '/spec_mz.npy', np.concatenate(mzs)); np.save(W + '/spec_it.npy', np.concatenate(its))
    log('spectra real', n_real, '+ simulated', len(sim), '(structures', sim.sid.nunique(), ') peaks', base, '| adducts', sim.adduct_ix.map(lambda a: chem.ADDUCT_LIST[a]).value_counts().to_dict(), '| CE', sim.ce_mean.round().value_counts().head(8).to_dict()); log('all done')


main()
