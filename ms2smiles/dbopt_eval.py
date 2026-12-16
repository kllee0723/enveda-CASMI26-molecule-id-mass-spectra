"""(11-17 user "固定用新公式得到的分子式组，采样smiles，相同方法改进优化查库流程。最大化查库mrr") Database re-ranking of e2e-only lists, tuned with
class 3 simulated. Input: infer_e2e --dump_all (mix3, fused dual-prior formulas, logs/dbopt_run.sh) on local_eval/dbopt/{v4ab_sub, simext}.
Candidate features (local copies as db_rerank_c3): in PubChem (tier + delta + growth) with popularity (lsid + lpmid), in COCONUT, in the public pool.
Order: tier first (rank_samples), then score + b_pc inPC + b_co inCOCONUT + b_pool inPool + pw popularity; cut 25; MRR@25.
Scenarios (the truth's own flags; decoys keep their real flags):
  class 1      : v4ab cls 1 (127), as is
  COCONUT      : v4ab COCONUT not class 1, truth in COCONUT (PubChem flags real), not in the pool
  PubChem only : simext (300 ext2m / ext3m, unseen by mix3), truth in PubChem (real popularity), not COCONUT / pool
  class 3      : simext, truth in no database
Weighted = 0.27 / 0.26 / 0.11 / 0.36 (11-16 LB fit).   CASMI venv: python ms2smiles/dbopt_eval.py [tag=mix3f]"""
import itertools, json, sys
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, '/home/ri/Dev/CASMI/ms2smiles')
import db_rerank as DB, db_rerank_c3 as C3
L = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/local_eval/dbopt'
BPC = [0.0, 0.25, 0.5, 1.0, 2.0]; BCO = [0.0, 0.25, 0.5, 1.0, 2.0]; BPOOL = [0.0, 0.25, 0.5, 1.0]; PW = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5]
W = {'class 1': 0.27, 'COCONUT': 0.26, 'PubChem only': 0.11, 'class 3': 0.36}


def flags(keys):
    out = {}
    for name, files in [('pc', ['pc_ik14.npy', 'delta_pc_ik14.npy', 'growth_pc_ik14.npy']), ('pool', ['pool_meta.parquet']), ('co', ['coco_meta.pkl'])]:
        DB.first = lambda n, files=files: C3.LOCAL.get(n) if n in files else None
        out[name], _ = DB.lookup(keys)
    return out


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else 'mix3f'
    rows, ans = {}, {}
    for s in ('v4ab_sub', 'simext'):
        A = pd.read_csv(f'{L}/{s}/answers.csv').set_index('molecule_id'); R = DB.load_dumps([f'{L}/{s}/{tag}.all.jsonl'])
        for m, v in R.items():
            if m not in A.index: continue
            a = A.loc[m]; rows[m] = v
            ans[m] = (a.inchikey14, ['class 1'] if s == 'v4ab_sub' and a.cls == 1 else ['COCONUT'] if s == 'v4ab_sub' else ['PubChem only', 'class 3'])
    F = flags({r[0] for v in rows.values() for r in v}); print({k: len(v) for k, v in F.items()}, 'keys in each source', flush=True)
    us = sorted({r[1] for v in rows.values() for r in v})
    with Pool(12) as p: SK = dict(zip(us, p.map(C3.skey, us, chunksize=200)))
    # per molecule-scenario arrays: tier, score, inPC, inCO, inPOOL, pop, is_truth
    items = []
    for m, v in rows.items():
        t, scens = ans[m]
        tier = np.array([r[2] for r in v], float); sc = np.array([r[3] for r in v], float); tr = np.array([SK.get(r[1]) == t for r in v])
        pc = np.array([r[0] in F['pc'] for r in v], float); pop = np.array([F['pc'].get(r[0], 0.0) for r in v], float)
        co = np.array([r[0] in F['co'] for r in v], float); po = np.array([r[0] in F['pool'] for r in v], float)
        tpop = pop[tr].max() if tr.any() else 0.0
        for s in scens:
            p_, o_, c_, q_ = pc.copy(), po.copy(), co.copy(), pop.copy()
            if s == 'COCONUT': c_[tr] = 1; o_[tr] = 0
            if s == 'PubChem only': p_[tr] = 1; q_[tr] = tpop; c_[tr] = 0; o_[tr] = 0
            if s == 'class 3': p_[tr] = 0; q_[tr] = 0; c_[tr] = 0; o_[tr] = 0
            items.append((s, tier, sc, p_, c_, o_, q_, tr))
    def rr(bpc, bco, bpo, pw, anyb=None):
        out = []
        for s, tier, sc, p_, c_, o_, q_, tr in items:
            key = sc + (anyb * ((p_ + c_ + o_) > 0) if anyb is not None else bpc * p_ + bco * c_ + bpo * o_) + pw * q_
            o = np.lexsort((-key, tier))[:25]; h = np.where(tr[o])[0]
            out.append(1 / (h[0] + 1) if len(h) else 0.0)
        return np.array(out)
    S = np.array([x[0] for x in items])
    def summ(v):
        d = {k: float(v[S == k].mean()) for k in W}; d['weighted'] = sum(W[k] * d[k] for k in W); return d
    def mrr(*cfg): return summ(rr(*cfg))
    out = []
    for cfg in itertools.product(BPC, BCO, BPOOL, PW):
        out.append(dict(cfg=cfg, **mrr(*cfg)))
    def mrr_any(b, pw): return summ(rr(0, 0, 0, pw, anyb=b))   # db_rerank as shipped: one bonus for membership in any source
    R = pd.DataFrame(out).set_index('cfg'); pd.set_option('display.width', 200)
    ref = pd.DataFrame({'no DB': mrr_any(0, 0), 'db_rerank 2 / 0.25 (now)': mrr_any(2, 0.25), 'db_rerank 0.5 / 0.1': mrr_any(0.5, 0.1), 'chosen per source 1 / 2 / 0.5, pop 0.5': mrr(1.0, 2.0, 0.5, 0.5)}).T
    print(f'{tag}: MRR@25, n =', {k: sum(1 for x in items if x[0] == k) for k in W}); print('reference (one bonus for any database):'); print(ref.round(3).to_string())
    print('top 15 (b_pc, b_co, b_pool, pw):'); print(R.sort_values('weighted', ascending=False).head(15).round(3).to_string())
    R.to_parquet(f'{L}/grid_{tag}.parquet')
    # paired bootstrap (molecules resampled within each scenario group) of the best config vs the shipped 2 / 0.25
    best = R.weighted.idxmax(); a = rr(*best); b = rr(0, 0, 0, 0.25, anyb=2.0); rng = np.random.default_rng(0); idx = {k: np.where(S == k)[0] for k in W}; bs = []
    for _ in range(2000):
        bs.append(sum(W[k] * (a[j] - b[j]).mean() for k, i in idx.items() for j in [rng.choice(i, len(i))]))
    print('best', best, 'minus shipped 2 / 0.25: weighted', round(summ(a)['weighted'] - summ(b)['weighted'], 4), '95% CI', np.percentile(bs, [2.5, 97.5]).round(4))
    print('by group:', {k: round(summ(a)[k] - summ(b)[k], 3) for k in W})


if __name__ == '__main__':
    main()
