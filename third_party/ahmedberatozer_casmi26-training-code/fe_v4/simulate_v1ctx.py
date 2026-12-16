"""sim1x: simulation on the v3.6 backbone -- the v1 engine (work/analysis/v1fe/code = kaggle/ds_models/code + fpnet6 +
dreams_model), FPNet A in the engine bank, moderate generation (EngineCfg(generate=True)), the sim1 query distribution
(folds np / nplib / syn / plusk; regimes c1 / c2 / c3; up to 2 query libraries for c1 / c2, 1 for c3) -- with per-query
contexts dumped for the fe_v4 families (analogs, generation log, A/B/D model views via fpnet6 on v6-style items).

Query spectra are passed to the engine exactly like the v3.6 notebook builds them from test.parquet rows (ce = mean or
nan, ce_n = number of CE values or 1). fp16 autocast forced (Kaggle T4). Draws are seeded per structure
(default_rng([seed, sid])) -> independent of sharding; meta stores qidx / ppm / target for replays.

  python work/analysis/fe_v4/simulate_v1ctx.py --out work/analysis/v1fe/sim1x/rows --shard 0 --nshard 6
Output: <out>_<shard>.npz (X v1 94 features, y, g, features) + _meta.parquet, and <ctxdir>/ctx_s<shard>_cNNN.pkl.
Resumable (parts every --part_every structures).
"""
import os, sys, time, glob, json, pickle, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
os.chdir(R)
V1CODE = os.path.join(R, 'work', 'analysis', 'v1fe', 'code')
sys.path.insert(0, V1CODE)
import casmi                                   # the v1 engine package (+ fpnet6, dreams_model)
assert os.path.abspath(casmi.__file__).startswith(os.path.abspath(V1CODE)), casmi.__file__
sys.path.insert(1, HERE)
import numpy as np, pandas as pd, torch
from casmi import fpnet, fpnet6, chem
from casmi.library import Library
from casmi.pool import Pool
from casmi.engine import Engine, EngineCfg, FEATURES

for mod in (fpnet, fpnet6):                    # fp16 autocast on CUDA (Kaggle T4 precision)
    _o = mod.autocast_dtype
    mod.autocast_dtype = (lambda o: (lambda device='cuda': (lambda d: d if d == torch.float32 else torch.float16)(o(device))))(_o)
import v1engine

NQ_DIST = {1: 0.15, 2: 0.22, 3: 0.25, 4: 0.15, 5: 0.08, 6: 0.06, 8: 0.05, 12: 0.03, 16: 0.01}
NP_PREF = (2, 3, 4, 5, 6, 7, 10)
MODELS_FE = ['work/fpnet_a.pt', 'work/fpnet_b.pt', 'work/analysis/dreams_ft/s2/pilot_d1_step20k_ema.pt']


def pick_spectra(rng, idx, L, n):
    if len(idx) <= n:
        return idx
    ce = L.meta.ce_mean.values
    keys = [(int(L.adduct_ix[i]), round(float(ce[i]) if not np.isnan(ce[i]) else -1, 0)) for i in idx]
    order = rng.permutation(len(idx))
    seen = set(); chosen = []
    for o in order:
        if keys[o] not in seen:
            seen.add(keys[o]); chosen.append(idx[o])
        if len(chosen) == n:
            break
    if len(chosen) < n:
        cs = set(chosen)
        rest = [idx[o] for o in order if idx[o] not in cs]
        chosen += rest[:n - len(chosen)]
    return np.array(chosen)


class Ctx:
    def __init__(self, L, P):
        self.L, self.P = L, P
        split = pd.read_parquet('work/split.parquet')
        self.fold_of = dict(zip(split.sid.values, split.fold.values))
        st = pd.read_parquet('work/train_structs.parquet', columns=['sid', 'key', 'mass'])
        self.skey = st.key.values; self.smass = st.mass.values
        pp = L.meta.precursor_error_ppm.values[L.lib == 9]
        self.ppm_pool = pp[np.abs(pp) < 8]
        self.nq_vals = np.array(list(NQ_DIST.keys())); p = np.array(list(NQ_DIST.values())); self.nq_p = p / p.sum()
        o = np.argsort(L.sid, kind='mergesort'); self._o = o
        s_sorted = L.sid[o]
        self._lo = np.searchsorted(s_sorted, np.arange(len(self.smass)), 'left')
        self._hi = np.searchsorted(s_sorted, np.arange(len(self.smass)), 'right')

    def spec_idx(self, sid):
        return np.sort(self._o[self._lo[sid]:self._hi[sid]])

    def draw(self, sid, seed, regimes, qlibs=2):
        L, P = self.L, self.P
        rng = np.random.default_rng([int(seed), int(sid)])
        spec_idx = self.spec_idx(sid)
        libs = np.unique(L.lib[spec_idx])
        truth_pid = P.key2pid.get(self.skey[sid], -1)
        if truth_pid < 0 or len(libs) == 0:
            return []
        pref = sorted(libs, key=lambda l: (0 if l == 9 else 1 if l in NP_PREF else 2, rng.random()))
        per_lib = {}
        for l in pref[:qlibs]:
            q = spec_idx[L.lib[spec_idx] == l]
            n = int(rng.choice(self.nq_vals, p=self.nq_p))
            q = pick_spectra(rng, q, L, n)
            ppm = float(rng.choice(self.ppm_pool))
            ok = all(int(L.adduct_ix[i]) < len(chem.ADDUCT_LIST) and chem.ADDUCT_LIST[int(L.adduct_ix[i])] != '<unk>' for i in q)
            per_lib[int(l)] = (np.asarray(q, np.int64), ppm, ok)
        out = []
        for reg in regimes:
            if reg == 'c1' and len(libs) < 2:
                continue
            use = pref[:qlibs] if reg in ('c1', 'c2') else pref[:1]
            for l in use:
                q, ppm, ok = per_lib[int(l)]
                if not ok:
                    continue
                out.append(dict(sid=int(sid), regime=reg, T=float('nan'), qlib=int(l), qidx=q, ppm=ppm,
                                target=float(self.smass[sid]) * (1 + ppm * 1e-6), truth_pid=int(truth_pid), seed=int(seed)))
        return out

    def args(self, q):
        L = self.L; sid = q['sid']; reg = q['regime']
        if reg == 'c1':
            exclude = (L.sid == sid) & (L.lib == q['qlib']); ex_sid, ex_lib = sid, q['qlib']
        else:
            exclude = L.sid == sid; ex_sid, ex_lib = sid, -1
        drop = q['truth_pid'] if reg == 'c3' else -1
        return dict(exclude=exclude, exclude_sid=ex_sid, exclude_lib=ex_lib, drop_pid=drop)

    def spectra(self, qidx):
        """Query spectra exactly like the v3.6 notebook builds them from test rows (ce_n = #CE values, else 1)."""
        L = self.L; ce = L.meta.ce_mean.values; cen = L.meta.ce_n.values
        return [dict(mz=np.asarray(L.mz[L.off[i]:L.off[i + 1]], np.float64), it=np.asarray(L.it[L.off[i]:L.off[i + 1]], np.float64),
                     mode=int(L.mode[i]), adduct=chem.ADDUCT_LIST[int(L.adduct_ix[i])], prec=float(L.prec[i]),
                     ce=float(ce[i]), ce_n=int(cen[i]) if cen[i] > 0 else 1) for i in qidx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='work/analysis/v1fe/sim1x/rows'); ap.add_argument('--ctx', default='work/analysis/v1fe/sim1x/ctx')
    ap.add_argument('--folds', default='np,nplib,syn,plusk'); ap.add_argument('--regimes', default='c1,c2,c3')
    ap.add_argument('--shard', type=int, default=0); ap.add_argument('--nshard', type=int, default=1)
    ap.add_argument('--seed', type=int, default=21); ap.add_argument('--part_every', type=int, default=40)
    ap.add_argument('--max_structs', type=int, default=0); ap.add_argument('--sids', default='')
    ap.add_argument('--engine_models', default='work/fpnet_a.pt', help='comma list for the ENGINE bank (DreamsFP ok via fpnet6)')
    ap.add_argument('--no_ctx', action='store_true', help='rows only (no family contexts / model views)')
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True); os.makedirs(a.ctx, exist_ok=True)
    torch.set_num_threads(max(1, int(os.environ.get('OMP_NUM_THREADS', '2'))))
    t00 = time.time()
    L = Library('work'); P = Pool('work')
    tfp = np.load('work/train_fp_sel.npy')
    em = [x for x in a.engine_models.split(',') if x]
    bank = (fpnet.ModelBank(em, device='cuda') if em == ['work/fpnet_a.pt'] else fpnet6.ModelBank(em, device='cuda'))
    assert bank.dtype == torch.float16, bank.dtype
    E1 = Engine(L, P, tfp, EngineCfg(generate=True), bank)
    V = v1engine.V1FE(E1, [] if a.no_ctx else MODELS_FE, [], device='cuda')
    ctx = Ctx(L, P)
    regimes = a.regimes.split(',')
    split = pd.read_parquet('work/split.parquet')
    sids = np.array([int(s) for s in a.sids.split(',')]) if a.sids else np.sort(split[split.fold.isin(a.folds.split(','))].sid.values)
    sids = sids[a.shard::a.nshard]
    if a.max_structs:
        sids = sids[:a.max_structs]
    done, part, gid = set(), 0, 0
    for p in sorted(glob.glob(f'{a.out}_{a.shard}_p[0-9][0-9][0-9]_meta.parquet')):
        m = pd.read_parquet(p)
        done |= set(m.sid.tolist()); gid = max(gid, int(m.gid.max()) + 1); part = max(part, int(p[-16:-13]) + 1)
    done_file = f'{a.out}_{a.shard}_done_sids.txt'
    if os.path.exists(done_file):
        done |= set(int(x) for x in open(done_file).read().split())
    print(f'[sim1x] shard {a.shard}: {len(sids)} structures, {len(done)} done, seed {a.seed}, init {time.time()-t00:.0f}s', flush=True)
    rows_X, rows_y, rows_g, meta, recs, pending = [], [], [], [], [], []
    t0 = time.time(); nq = 0; n_new = 0

    def commit():
        if meta:
            np.savez_compressed(f'{a.out}_{a.shard}_p{part:03d}.npz', X=np.concatenate(rows_X), y=np.concatenate(rows_y),
                                g=np.concatenate(rows_g), features=np.array(FEATURES))
            pd.DataFrame(meta).to_parquet(f'{a.out}_{a.shard}_p{part:03d}_meta.parquet', index=False)
            if not a.no_ctx:
                with open(f'{a.ctx}/ctx_s{a.shard}_c{part:03d}.pkl', 'wb') as fh:
                    pickle.dump(recs, fh, protocol=5)
        with open(done_file, 'a') as fd:
            fd.write(''.join(f'{s}\n' for s in pending))

    for sid in sids:
        sid = int(sid)
        if sid in done:
            continue
        for q in ctx.draw(sid, a.seed, regimes):
            tq = time.time()
            if a.no_ctx:
                import hooks_v1
                hooks_v1.reset(E1)
                C, X, info = E1.run(ctx.spectra(q['qidx']), q['target'], **ctx.args(q)); rec = {}
            else:
                C, X, F, names, info, rec = V.run(ctx.spectra(q['qidx']), q['target'], want_record=True, **ctx.args(q))
            if len(C.pid) == 0:
                continue
            tk = ctx.skey[sid]
            y = np.array([k == tk for k in C.key], np.int8)
            rows_X.append(X.astype(np.float32)); rows_y.append(y); rows_g.append(np.full(len(y), gid, np.int32))
            tpos = np.flatnonzero(y)
            meta.append(dict(gid=gid, shard=a.shard, sid=sid, fold=ctx.fold_of[sid], src=int(P.src[q['truth_pid']]),
                             regime=q['regime'], T=q['T'], qlib=q['qlib'], qidx=[int(i) for i in q['qidx']], ppm=q['ppm'],
                             target=q['target'], seed=q['seed'], n_query=len(q['qidx']), n_cand=len(C.pid),
                             has_truth=int(len(tpos) > 0), truth_gen=int(bool((y * C.is_gen).sum() > 0)),
                             lib_max=float(info.get('lib_max', 0.0)), top_sim=float(info.get('top_sim', 0.0)),
                             fzmax=float(info.get('fzmax', 0.0)), n_gen=int(C.is_gen.sum()), t_query=time.time() - tq))
            rec.update(shard=a.shard, gid=gid)
            recs.append(rec)
            gid += 1; nq += 1
        pending.append(sid); n_new += 1
        if n_new % a.part_every == 0:
            commit(); part += 1
            rows_X, rows_y, rows_g, meta, recs, pending = [], [], [], [], [], []
        if n_new % 10 == 0:
            el = time.time() - t0; left = len(sids) - len(done) - n_new
            print(f'  shard {a.shard}: {n_new + len(done)}/{len(sids)} structs, {nq} queries, {el:.0f}s '
                  f'({el/max(nq,1):.2f}s/q, ETA {left*el/n_new/3600:.2f}h)', flush=True)
    commit()
    # merge parts
    parts = sorted(glob.glob(f'{a.out}_{a.shard}_p[0-9][0-9][0-9].npz'))
    Xs, ys, gs, ms = [], [], [], []
    for p in parts:
        with np.load(p, allow_pickle=True) as z:
            Xs.append(z['X']); ys.append(z['y']); gs.append(z['g'])
        ms.append(pd.read_parquet(p.replace('.npz', '_meta.parquet')))
    if parts:
        np.savez_compressed(f'{a.out}_{a.shard}.npz', X=np.concatenate(Xs), y=np.concatenate(ys), g=np.concatenate(gs),
                            features=np.array(FEATURES))
        pd.concat(ms, ignore_index=True).to_parquet(f'{a.out}_{a.shard}_meta.parquet', index=False)
    print(f'[sim1x] done shard {a.shard}: {nq} new queries {time.time()-t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
