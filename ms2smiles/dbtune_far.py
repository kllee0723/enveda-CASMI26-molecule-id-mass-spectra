"""(11-17, after the LB calibration in dbcal_eval.py) Database re-ranking re-tuned in the LB-calibrated local environment: eval v3 molecules unseen by the
0.8B models AND far from training (far60: max Tanimoto to training < 0.6, 107; far65 adds 0.6-0.65, 58 more, as a stability check). Scenarios: in DB
(truth in PubChem with its real popularity; variant 'in DB + COCONUT' = also in COCONUT) and class 3 (truth in no database). LB fit: 0.54 in DB +
0.46 class 3 (k = 0.68 scale does not change the ranking of settings). Grid over per-source bonuses (b_pc, b_co, b_pool) and popularity weight.
Input: logs/dbcal_run.sh dumps (mix3f / mix4f = new fused formula flow).   CASMI venv: python ms2smiles/dbtune_far.py mix3f mix4f"""
import itertools, sys
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, '/home/ri/Dev/CASMI/ms2smiles')
import db_rerank as DB, db_rerank_c3 as C3, dbopt_eval as E
L = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/local_eval'
BPC = [0.0, 0.25, 0.5, 1.0, 2.0]; BCO = [0.0, 0.5, 1.0, 2.0]; BPOOL = [0.0, 0.25, 0.5, 1.0, 2.0]; PW = [0.0, 0.1, 0.25, 0.5, 1.0]
WD, W3 = 0.54, 0.46


def items(tag, SK):
    A = pd.read_csv(f'{L}/dbopt/v3/answers_seen.csv').set_index('molecule_id')
    f60 = set(pd.read_csv(f'{L}/v3/e2e/answers_far60.csv').molecule_id); f65 = set(pd.read_csv(f'{L}/v3/e2e/answers_far65.csv').molecule_id)
    R = DB.load_dumps([f'{L}/dbopt/v3/{tag}.all.jsonl']); F = E.flags({r[0] for v in R.values() for r in v})
    us = sorted({r[1] for v in R.values() for r in v} - set(SK))
    with Pool(8) as p: SK.update(zip(us, p.map(C3.skey, us, chunksize=300)))
    out = []
    for m, v in R.items():
        far = 'far60' if m in f60 else 'far65' if m in f65 else None
        if far is None: continue
        t = A.loc[m, 'inchikey14']; tr = np.array([SK.get(r[1]) == t for r in v])
        tier = np.array([r[2] for r in v], float); sc = np.array([r[3] for r in v], float)
        pc = np.array([r[0] in F['pc'] for r in v], float); pop = np.array([F['pc'].get(r[0], 0.0) for r in v], float)
        co = np.array([r[0] in F['co'] for r in v], float); po = np.array([r[0] in F['pool'] for r in v], float); tpop = pop[tr].max() if tr.any() else 0.0
        for g in ('in DB', 'in DB + COCONUT', 'class 3'):
            p_, c_, o_, q_ = pc.copy(), co.copy(), po.copy(), pop.copy(); o_[tr] = 0
            if g == 'class 3': p_[tr] = 0; q_[tr] = 0; c_[tr] = 0
            else: p_[tr] = 1; q_[tr] = tpop; c_[tr] = float(g == 'in DB + COCONUT')
            out.append((far, g, tier, sc, p_, c_, o_, q_, tr))
    return out


def rr(it, bpc, bco, bpo, pw, anyb=None):
    r = []
    for far, g, tier, sc, p_, c_, o_, q_, tr in it:
        key = sc + (anyb * ((p_ + c_ + o_) > 0) if anyb is not None else bpc * p_ + bco * c_ + bpo * o_) + pw * q_
        o = np.lexsort((-key, tier))[:25]; h = np.where(tr[o])[0]; r.append(1 / (h[0] + 1) if len(h) else 0.0)
    return np.array(r)


def summ(it, v):
    far = np.array([x[0] for x in it]); g = np.array([x[1] for x in it]); d = {}
    for name, sel in (('far60', far == 'far60'), ('far65 all', far != None)):
        m = lambda gg: v[sel & (g == gg)].mean()
        d[f'{name} in DB'] = m('in DB'); d[f'{name} class 3'] = m('class 3'); d[f'{name} +COCONUT'] = m('in DB + COCONUT')
        d[f'{name} W'] = WD * m('in DB') + W3 * m('class 3'); d[f'{name} W co'] = WD * (m('in DB') + m('in DB + COCONUT')) / 2 + W3 * m('class 3')
    return d


def main():
    SK = {}; pd.set_option('display.width', 250)
    G = {}
    for tag in sys.argv[1:]:
        it = items(tag, SK)
        ref = {'no DB': summ(it, rr(it, 0, 0, 0, 0, anyb=0.0)), 'one bonus 2 / 0.25 (shipped)': summ(it, rr(it, 0, 0, 0, 0.25, anyb=2.0)),
               'dbopt 0.5/2/0.5/0.25': summ(it, rr(it, 0.5, 2.0, 0.5, 0.25))}
        print(f'===== {tag}: n far60 {sum(1 for x in it if x[0] == "far60") // 3}, far65 all {len(it) // 3}'); print(pd.DataFrame(ref).T.round(3).to_string())
        rows = []
        for cfg in itertools.product(BPC, BCO, BPOOL, PW):
            rows.append(dict(cfg=cfg, **summ(it, rr(it, *cfg))))
        Rg = pd.DataFrame(rows).set_index('cfg'); G[tag] = Rg
        print(Rg.sort_values('far60 W', ascending=False).head(8).round(3).to_string())
    if len(G) > 1:
        M = sum(g[['far60 W', 'far65 all W', 'far60 W co']] for g in G.values()) / len(G); M['score'] = M[['far60 W', 'far65 all W']].mean(axis=1)
        print('===== mean over', list(G)); print(M.sort_values('score', ascending=False).head(10).round(3).to_string())
        for c in [(0, 0, 0, 0), (0.5, 2.0, 0.5, 0.25)]: print(c, M.loc[[c]].round(3).values.tolist() if c in M.index else '-')


if __name__ == '__main__':
    main()
