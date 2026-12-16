"""(11-17 user "结合之前的分数和本地实验，估算本地验证环境各参数是否合理？是否需要调整" -> "继续") Calibrate the local e2e validation against LB.
Groups:  S        = v4ab_sub molecules seen by the 0.8B models (fold != 0, real spectra in training; answers_seen.csv seen08), databases as they are
         U in DB  = eval v3 (611, unseen by mix3 / mix4, real spectra), truth in PubChem (real popularity) [and COCONUT in the 'co' variant], not pool
         U class3 = eval v3, truth in no database
Runs (logs/dbcal_run.sh, --dump_all): mix4m (mix4, formula model), mix4o / mix3o (formula mix = the LB flow), mix3f / mix4f (new fused flow).
LB points: mix4o no DB?  no -> mix4m no DB 0.241 (kernel mix4-nodb), mix4o DB 2/0.25 0.306, mix3o DB 2/0.25 0.299 (no F2).
Fit LB = wS S + wD U_inDB + w3 U_class3, weights >= 0 summing to 1 (least squares over the 3 points), plus the residuals.
  CASMI venv: python ms2smiles/dbcal_eval.py"""
import itertools, os, sys
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, '/home/ri/Dev/CASMI/ms2smiles')
import db_rerank as DB, db_rerank_c3 as C3, dbopt_eval as E
L = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/local_eval/dbopt'
_FL, _SK = None, {}


def items(tag):
    """[(group, tier, score, pc, co, pool, pop, truth)] for S (v4ab seen), U-inDB and U-class3 (eval v3)."""
    global _FL
    out = []
    for s in ('v4ab_sub', 'v3'):
        A = pd.read_csv(f"{L}/{s}/{os.environ.get('DBCAL_ANS', 'answers_seen.csv')}").set_index('molecule_id'); R = DB.load_dumps([f'{L}/{s}/{tag}.all.jsonl'])   # (11-18) DBCAL_ANS=answers_seen_clean.csv
        keys = {r[0] for v in R.values() for r in v}; F = E.flags(keys)
        us = sorted({r[1] for v in R.values() for r in v} - set(_SK))
        if us:
            with Pool(8) as p: _SK.update(zip(us, p.map(C3.skey, us, chunksize=200)))
        for m, v in R.items():
            if m not in A.index: continue
            a = A.loc[m]
            if s == 'v4ab_sub' and a.seen08 != 'seen': continue
            t = a.inchikey14; tr = np.array([_SK.get(r[1]) == t for r in v])
            tier = np.array([r[2] for r in v], float); sc = np.array([r[3] for r in v], float)
            pc = np.array([r[0] in F['pc'] for r in v], float); pop = np.array([F['pc'].get(r[0], 0.0) for r in v], float)
            co = np.array([r[0] in F['co'] for r in v], float); po = np.array([r[0] in F['pool'] for r in v], float)
            tpop = pop[tr].max() if tr.any() else 0.0
            if s == 'v4ab_sub':
                c = co.copy(); c[tr] = float(bool(a.in_coconut)); out.append(('S', tier, sc, pc, c, po, pop, tr)); continue
            for g in ('U in DB', 'U in DB+COCONUT', 'U class 3'):
                p_, c_, o_, q_ = pc.copy(), co.copy(), po.copy(), pop.copy(); o_[tr] = 0
                if g == 'U class 3': p_[tr] = 0; q_[tr] = 0; c_[tr] = 0
                else: p_[tr] = 1; q_[tr] = tpop; c_[tr] = 1.0 if g == 'U in DB+COCONUT' else 0.0
                out.append((g, tier, sc, p_, c_, o_, q_, tr))
    return out


def mrr(it, bpc, bco, bpo, pw, anyb=None):
    res = {}
    for g, tier, sc, p_, c_, o_, q_, tr in it:
        key = sc + (anyb * ((p_ + c_ + o_) > 0) if anyb is not None else bpc * p_ + bco * c_ + bpo * o_) + pw * q_
        o = np.lexsort((-key, tier))[:25]; h = np.where(tr[o])[0]; res.setdefault(g, []).append(1 / (h[0] + 1) if len(h) else 0.0)
    return {g: float(np.mean(v)) for g, v in res.items()}


def main():
    SUF = os.environ.get('DBCAL_SUF', '')   # (11-18) 'C' = the cleaned-set runs
    I = {t: items(t + SUF) for t in ('mix4m', 'mix4o', 'mix3o')}
    I = {t: I[t] for t in I}
    pts = [('mix4 no DB (model formulas)', mrr(I['mix4m'], 0, 0, 0, 0, anyb=0.0), 0.241),
           ('mix4 DB 2/0.25 (mix formulas)', mrr(I['mix4o'], 0, 0, 0, 0.25, anyb=2.0), 0.306),
           ('mix3 DB 2/0.25 (mix formulas)', mrr(I['mix3o'], 0, 0, 0, 0.25, anyb=2.0), 0.299)]
    T = pd.DataFrame({n: d for n, d, _ in pts}).T; T['LB'] = [lb for *_, lb in pts]; pd.set_option('display.width', 220)
    print('local MRR@25 by group (n:', {g: sum(1 for x in I['mix4o'] if x[0] == g) for g in ('S', 'U in DB', 'U class 3')}, ')'); print(T.round(3).to_string())
    X = T[['S', 'U in DB', 'U class 3']].values; y = T.LB.values; best = None
    for wS in np.arange(0, 1.0001, 0.01):
        for wD in np.arange(0, 1.0001 - wS, 0.01):
            w = np.array([wS, wD, 1 - wS - wD]); e = X @ w - y; s = float((e ** 2).sum())
            if best is None or s < best[0]: best = (s, w, e)
    s, w, e = best
    print(f'fit: S {w[0]:.2f}, U in DB {w[1]:.2f}, U class 3 {w[2]:.2f} | residuals {np.round(e, 3)} | rmse {np.sqrt(s / 3):.3f}')
    for wS in (0.10, 0.16, 0.27):   # fixed class-1 share (cosine probe ~0.16; 11-16 fit 0.27)
        bb = min(((float(((X @ np.array([wS, wD, 1 - wS - wD]) - y) ** 2).sum()), wD) for wD in np.arange(0, 1.0001 - wS, 0.01)))
        ww = np.array([wS, bb[1], 1 - wS - bb[1]]); print(f'  S fixed {wS:.2f}: U in DB {ww[1]:.2f}, class 3 {ww[2]:.2f}, residuals {np.round(X @ ww - y, 3)}')


if __name__ == '__main__':
    main()
