"""Engine 2 (cell 32, two-ranker BIO + AFIX) with cached rankers (user 11-12: speed up midx stage by stage, identical output).
Same as the frozen eng_runner.py, except that the 12 HistGradientBoosting rankers (4 ours + 8 prvsiyan, ~500 s locally on 24
threads, the bulk of the stage) are loaded from a pickle when its key matches: sha256 of the training npz, all ranker
parameters and the sklearn version. They depend only on shipped npz files, never on the test data. On a mismatch they are
trained as before (and the cache is written when --write_cache is given).
  python eng2_fast.py ENG_DIR test.parquet train.parquet sample.csv out.json CACHE_DIR [--write_cache]"""
import os, sys, json, time, hashlib, pickle
import numpy as np

if __name__ == '__main__':
    eng_dir, test, train, sample, out, cache_dir = sys.argv[1:7]
    write_cache = '--write_cache' in sys.argv[7:]
    sys.path.insert(0, eng_dir); os.chdir(eng_dir)
    import casmi_engine as E
    import sklearn
    _orig_find = E.find
    def _find(n):                                  # v4g ships its own fp_bits.npy (10,226 bits): take prvsiyan's 6,930
        if n == 'fp_bits.npy':
            return os.path.join(os.path.dirname(_orig_find('coco_fp.npy')), 'fp_bits.npy')
        return _orig_find(n)
    E.find = _find
    E.RANK.W_A = (0.35, 0.55); E.RANK.SEEDS = (0, 1); E.CFG.N_ANALOG = 200

    def sha(p):
        h = hashlib.sha256()
        with open(p, 'rb') as f:
            for b in iter(lambda: f.read(1 << 24), b''): h.update(b)
        return h.hexdigest()

    def cached(name, fit, path, params):
        key = hashlib.sha256(json.dumps([sha(path), params, sklearn.__version__], sort_keys=True, default=str).encode()).hexdigest()[:16]
        f = os.path.join(cache_dir, f'{name}_{key}.pkl')
        if os.path.exists(f):
            t = time.time(); res = pickle.load(open(f, 'rb'))
            print(f'ENG2 CACHE HIT {name} {f} ({time.time() - t:.1f}s)', flush=True); return res
        print(f'ENG2 CACHE MISS {name} key {key} (sklearn {sklearn.__version__}): training', flush=True)
        res = fit(path)
        if write_cache:
            os.makedirs(cache_dir, exist_ok=True); pickle.dump(res, open(f + '.tmp', 'wb'), protocol=4); os.replace(f + '.tmp', f)
            print(f'ENG2 CACHE WRITTEN {f}', flush=True)
        return res

    _fit, _fit_pv = E.fit_rankers, E.fit_pv_rankers
    E.fit_rankers = lambda p: cached('ours', _fit, p, dict(W_A=E.RANK.W_A, SEEDS=E.RANK.SEEDS, GBM=E.RANK.GBM))
    E.fit_pv_rankers = lambda p: cached('pv', _fit_pv, p, dict(priors=(0.30, 0.60), seeds=(0, 1, 2, 3), GBM=E.CFG.GBM))

    _fpc = os.environ.get('ENG2_FP_CACHE')
    if _fpc and os.path.exists(_fpc):   # user 11-12 16:25: training-structure fingerprints from an offline cache (eng2_fpcache.py)
        import inspect
        _src = inspect.getsource(E.build_pool)
        _old = "    with MPool(workers) as mp:\n        res = mp.map(fp_and_mass, list(tr.smi), chunksize=500)\n"
        assert _src.count(_old) == 1, 'build_pool changed: fingerprint cache not applied'
        _new = ("    res = _fp_cached(list(tr.ik), list(tr.smi), workers)\n")
        def _fp_cached(iks, smis, workers, _path=_fpc):
            z = np.load(_path, allow_pickle=False)
            idx = {k: i for i, k in enumerate(z['ik'])}; zs, zf, zm, zo = z['smi'], z['fp'], z['mass'], z['ok']
            out, miss = [None] * len(iks), []
            for j, (k, s_) in enumerate(zip(iks, smis)):
                i = idx.get(k)
                if i is not None and zs[i] == s_: out[j] = (zf[i], float(zm[i])) if zo[i] else None
                else: miss.append(j)
            if miss:
                from multiprocessing import Pool as _P
                with _P(workers) as mp:
                    for j, r in zip(miss, mp.map(E.fp_and_mass, [smis[j] for j in miss], chunksize=500)): out[j] = r
            print(f'ENG2 FP CACHE {_path}: {len(iks) - len(miss):,} hits, {len(miss):,} computed', flush=True)
            return out
        E._fp_cached = _fp_cached
        exec(compile(_src.replace(_old, _new, 1), '<build_pool cached>', 'exec'), E.__dict__)
    _cw = int(os.environ.get('ENG2_CHAN_WORKERS', '0'))
    if _cw > 1:   # user 11-12 19:25: channels are ~74% of engine 2 on a T4 (molecule loop on one core) -> FPNet logits in the parent (GPU),
        def _chan_one(arg):   # library / analogue search per molecule in fork()ed workers (numba + numpy only, no CUDA); same order and arithmetic
            specs, precs, modes, target = arg
            lib, ana, anapol = E.molecule_channels(_CH['L'], _CH['I'], specs, precs, modes, target)
            cand = E.pool_window(target, E.CFG.PPM_WIN)
            if len(cand) == 0: cand = E.pool_window(target, E.CFG.PPM_FALLBACK)
            return lib, ana, anapol, cand
        _CH = {}
        def _compute_channels_par(L, I, models, te):
            import pv_fp, multiprocessing as _mp
            mols = list(te.groupby("molecule_id", sort=True)); pre = []
            for gi, (mid, sub) in enumerate(mols):
                specs = []
                for r in sub.itertuples():
                    a_ = np.asarray(r.ms2_mzs, np.float32); b_ = np.asarray(r.ms2_normalized_intensities, np.float32)
                    k_ = a_ <= float(r.precursor_mz) + 2.0
                    a_, b_ = a_[k_], b_[k_]
                    specs.append((a_, b_ / b_.max() if len(b_) and b_.max() > 0 else b_))
                nms = E.pv.neutral_mass(sub.precursor_mz.values.astype(np.float64), sub.adduct.astype(str).values); nms = nms[np.isfinite(nms)]
                if not len(nms): pre.append((mid, None)); continue
                target = float(np.median(nms)); modes = np.where(sub.ionization_mode.astype(str).values == "positive", 1.0, -1.0)
                ces = np.array([E.parse_ce(v) for v in sub.collision_energy_ev.values], np.float32)
                zlog = pv_fp.molecule_logits(models, specs, sub.precursor_mz.values.astype(np.float32), list(sub.adduct.astype(str).values),
                                             list(sub.instrument_type.astype(str).values), ces, modes)
                pre.append((mid, dict(specs=specs, precs=sub.precursor_mz.values.astype(np.float64), modes=modes, target=target, zlog=zlog,
                                      adducts=list(sub.adduct.astype(str).values))))
            E.log(f"  channels: logits for {len(mols)} molecules (GPU), library / analogue search on {_cw} workers")
            _CH['L'], _CH['I'] = L, I; jobs = [(p['specs'], p['precs'], p['modes'], p['target']) for _, p in pre if p is not None]
            with _mp.get_context('fork').Pool(_cw) as pool:
                res = pool.map(_chan_one, jobs, chunksize=1)
            it = iter(res); recs = []
            for mid, p in pre:
                rec = dict(mid=mid, cand=np.zeros(0, np.int64))
                if p is not None:
                    lib, ana, anapol, cand = next(it); zlog = p['zlog']
                    u, lmax, lmean, lsh, lcnt = lib
                    pos = {int(x): i for i, x in enumerate(u)}
                    ci = np.array([pos.get(int(c), -1) for c in cand], np.int64); has = ci >= 0
                    rec.update(target=p['target'], cand=cand, zlog=None if zlog is None else zlog.astype(np.float32), specs=p['specs'],
                               mode=float(np.mean(p['modes'])), modes=p['modes'], adducts=p['adducts'], ana=ana, anapol=anapol)
                    for nm_, arr in (("lib", lmax), ("lib_mean", lmean), ("libsh", lsh), ("lib_cnt", lcnt)):
                        v = np.zeros(len(cand), np.float32); v[has] = arr[ci[has]]; rec[nm_] = v
                recs.append(rec)
            E.log(f"  channels done ({len(recs)} molecules)")
            return mols, recs
        E.compute_channels = _compute_channels_par
    _pt = int(os.environ.get('ENG2_PREDICT_THREADS', '0'))
    if _pt:   # user 11-12 14:30: per-tree HGB predict on ~120 rows is dominated by OpenMP overhead (155 molecules: 782k calls, 412 s)
        from threadpoolctl import threadpool_limits
        _score0 = E.score_molecules
        def _score_lim(*x, **k):
            with threadpool_limits(limits=_pt, user_api='openmp'):
                return _score0(*x, **k)
        E.score_molecules = _score_lim
    if os.environ.get('ENG2_PROFILE'):                # user 11-12 13:55: where does score_molecules spend its time?
        def _score_prof(recs, rankers, blocks, use_fp):
            tf = tp = 0.0; n = 0; out = {}
            for r in recs:
                if not len(r["cand"]): continue
                t = time.time(); rr_ = r if use_fp else dict(r, zlog=None); cfp = E.pool_fps(r["cand"])
                Xm = np.hstack([E.BLOCKS[b](rr_, cfp) for b in blocks]).astype(np.float32); t2 = time.time()
                out[r["mid"]] = np.mean([m.predict_proba(Xm)[:, 1] for m in rankers], axis=0); t3 = time.time()
                tf += t2 - t; tp += t3 - t2; n += len(r["cand"])
            print(f'ENG2 PROFILE {len(rankers)} rankers, {len(out)} molecules, {n} candidates: features {tf:.1f}s, predict {tp:.1f}s', flush=True)
            return out
        E.score_molecules = _score_prof
    if '--fit_only' in sys.argv:   # user 11-12 16:30: build the ranker cache in an env matching Kaggle (sklearn 1.6.1) without running the engine
        E.fit_rankers(E.find('sim_rank_rows_nofp.npz')); E.fit_pv_rankers(E.find('rank_train.npz')); sys.exit(0)
    import glob
    fp_models = sorted(p for p in glob.glob('/kaggle/input/**/fp_*.pt', recursive=True) if 'casmi26-fp-models-v2' in p)
    print('engine fp models', fp_models, flush=True)
    T0 = time.time()
    subs, recs, S = E.main(test, train, sample, E.find('sim_rank_rows_nofp.npz'), E.find('rank_train.npz'), fp_models,
                           workers=os.cpu_count(), w_pv=0.88, limit=int(os.environ.get('ENG2_LIMIT', '0')))
    bl = E.blend_scores(S['pv'], S['ours'], 0.88)
    res = {}
    for r in recs:
        mid = r['mid']
        if mid not in bl:
            continue
        order = np.argsort(-bl[mid], kind='mergesort')[:80]
        smis, keys, seen = [], [], set()
        for c in r['cand'][order]:
            s = E.POOL['smiles'][c]; k = E.canon_key(s)
            if k is None or k in seen:
                continue
            seen.add(k); smis.append(s); keys.append(k)
            if len(smis) >= 40:
                break
        res[str(mid)] = dict(smiles=smis, keys=keys)
    json.dump(res, open(out, 'w'))
    print('engine lists', len(res), f'{time.time()-T0:.0f}s', flush=True)
