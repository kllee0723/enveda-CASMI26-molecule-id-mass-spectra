"""(11-17 user "库内加分…重新加入class3模拟，再调参！") db_rerank.py (e2e-only post-pass: tier, then score + bonus * member + pop_w * popularity,
cut to 25) re-tuned with class 3 in the mix. The old tuning (e2e_db_128.py, bonus 2, pop 0.25) was judged on tims, whose truths are all in the databases.
Input: an infer_e2e --dump_all file (all distinct structures [raw ik14, smiles, tier, score]) on local_eval/<set>; membership / popularity exactly as
db_rerank.lookup (PubChem tier + delta + growth, public pool, COCONUT; local copies). Scenarios per molecule:
  as is   : the databases as they are (local caveat: the public pool holds every local eval structure, so every truth is a member)
  class 3 : the truth is not a member and has no popularity (a structure in no database)
Mixture = 0.27 class 1 (as is) + 0.26 COCONUT (as is) + 0.11 PubChem only (as is) + 0.36 class 3 (all molecules, truth removed), the 11-16 LB fit.
  CASMI venv: python ms2smiles/db_rerank_c3.py v4ab v7"""
import json, sys
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, '/home/ri/Dev/CASMI/ms2smiles')
import db_rerank as DB
PB = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/public_backup/datasets'
LOCAL = {'pc_ik14.npy': PB + '/dmitriigluzdov__casmi26-pubchem-popularity-prior/pc_ik14.npy',
         'delta_pc_ik14.npy': PB + '/dmitriigluzdov__casmi26-pubchem-popularity-prior/delta_pc_ik14.npy',
         'growth_pc_ik14.npy': PB + '/dmitriigluzdov__casmi26-pubchem-popularity-prior/growth_pc_ik14.npy',
         'pool_meta.parquet': PB + '/dmitriigluzdov__casmi26-attributed-v4g-reproduction-assets/casmi26-v2-pool/pool_meta.parquet',
         'coco_meta.pkl': PB + '/dmitriigluzdov__casmi26-attributed-v4g-reproduction-assets/coconut-casmi26-candidates/coco_meta.pkl'}
DB.first = lambda name: LOCAL.get(name)
BONUS = [0.0, 0.25, 0.5, 1.0, 2.0]; POP = [0.0, 0.05, 0.1, 0.25]


def skey(s):
    sys.path.insert(0, '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/fpnet_cmp/v3/code')
    from casmi import chem
    return chem.score_key(s)


def main():
    ds, tag = sys.argv[1], sys.argv[2]; D = f'/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/local_eval/{ds}'
    A = pd.read_csv(D + '/answers.csv').set_index('molecule_id'); rows = DB.load_dumps([f'{D}/{tag}.all.jsonl'])
    db, src = DB.lookup({r[0] for v in rows.values() for r in v}); print('membership sources', src, '| keys in db', len(db), flush=True)
    us = sorted({r[1] for v in rows.values() for r in v})
    with Pool(14) as p: SK = dict(zip(us, p.map(skey, us, chunksize=200)))
    grp = {m: ('class1' if a.cls == 1 else 'coconut' if a.in_coconut else 'pubchem_only') for m, a in A.iterrows()}
    res = []
    for m, v in rows.items():
        if m not in A.index: continue
        t = A.loc[m, 'inchikey14']; truth_raw = {r[0] for r in v if SK.get(r[1]) == t}
        for scen in ('as is', 'class 3'):
            for b in BONUS:
                for pw in POP:
                    def s(r):
                        mem = r[0] in db and not (scen == 'class 3' and r[0] in truth_raw)
                        pop = db.get(r[0], 0.0) if mem else 0.0
                        return (r[2], -(r[3] + b * mem + pw * pop))
                    o = sorted(v, key=s)[:25]; hit = [j for j, r in enumerate(o) if SK.get(r[1]) == t]
                    res.append(dict(m=m, grp=grp[m], vset=A.loc[m, 'vset'], scen=scen, b=b, pw=pw, rr=1 / (hit[0] + 1) if hit else 0.0))
    R = pd.DataFrame(res); pd.set_option('display.width', 220)
    T = R[R.scen == 'as is'].groupby(['b', 'pw', 'grp']).rr.mean().unstack()
    T['class3 (all, truth removed)'] = R[R.scen == 'class 3'].groupby(['b', 'pw']).rr.mean()
    T['MIX'] = 0.27 * T.class1 + 0.26 * T.coconut + 0.11 * T.pubchem_only + 0.36 * T['class3 (all, truth removed)']
    print(f'{ds} / {tag}: MRR@25 by bonus (b) and popularity weight (pw); class 3 = every molecule with its truth out of the databases')
    print(T.round(3).to_string())
    V = R[R.scen == 'class 3'].groupby(['b', 'pw', 'vset']).rr.mean().unstack().round(3); print('class 3 scenario by subset'); print(V.to_string())


if __name__ == '__main__':
    main()
