"""(11-20 user "有副作用吗？没有直接加上？") Adaptive formula sampling, simulated on existing mix45avg dumps: for molecules whose vote-32 top formula
(the prompt formula 1 of the debug file) has vote share >= tau, the rank-2/3 formula samples (96 of 256, 37.5 %) are not drawn -> sample rows whose
formula differs from formula 1 are removed (remaining shares kept: conservative, the real run could give their budget to formula 1 or save it).
PubChem candidates unchanged (still from the 3 prompt formulas). Key = the v2 line (improvement 1, share 10; npex A+B + GLACIER 0.5).
Reports per tau: molecules affected (sampling time saved ~ 37.5 % of their sampling), truths lost, LB-model change (paired bootstrap).
  CASMI venv: python ms2smiles/adaptive_formula_eval.py   (data: logs/adaptive_formula/run.sh)"""
import json, sys
from collections import Counter
from multiprocessing import Pool
import numpy as np, pandas as pd
src = open('/home/ri/Dev/CASMI/ms2smiles/mix45_pcf_eval.py').read(); exec(src[:src.index('# ---------------------------------------------------------------- far60')])
AF = f'{C}/local_eval/adaptive_formula'; rng = np.random.default_rng(0)


def fml(s):
    from rdkit import Chem, RDLogger; from rdkit.Chem.rdMolDescriptors import CalcMolFormula; RDLogger.DisableLog('rdApp.*')
    m = Chem.MolFromSmiles(s); return CalcMolFormula(m) if m is not None else None


def vote_share(vote_f, dbg):
    import infer_e2e as IE
    out = {}
    for l in open(vote_f):
        d = json.loads(l); f1 = str(dbg.get(d['m'], '')).split(';')[0]
        cnt = IE.vote_counts(d['samples'], d['nmass'])
        out[d['m']] = cnt.get(f1, 0) / max(1, len(d['samples']))
    return out


def run_set(name, A, R, Cd, LP, G, dbg, vs, lbm, beta):
    M = [m for m in A.index if m in R and LP.get(m) and m in vs]; I = [rng.integers(0, len(M), len(M)) for _ in range(2000)]
    smi = sorted({r[1] for m in M for r in R[m]})
    with Pool(12) as p: F = dict(zip(smi, p.map(fml, smi, chunksize=500)))
    Fl = E.flags({r[0] for m in M for r in R[m]} | {x[0] for m in M for x in Cd.get(m, [])})
    b = lbm(prep(R, Cd, LP, G, Fl, M), M, beta); v_all = np.array([vs[m] for m in M])
    print(f'\n=== {name}: {len(M)} molecules | baseline LB model {b.mean():.4f} | vote share of formula 1: median {np.median(v_all):.2f}, '
          f'>=0.9 {np.mean(v_all >= 0.9):.2f}')
    for tau in (0.5, 0.7, 0.8, 0.9, 1.0):
        R2, aff, lost = {}, 0, 0
        for m in M:
            f1 = str(dbg.get(m, '')).split(';')[0]
            if vs[m] >= tau:
                aff += 1; keep = [r for r in R[m] if F.get(r[1]) == f1] or R[m]
                lost += A.loc[m].inchikey14 in {r[0] for r in R[m]} and A.loc[m].inchikey14 not in {r[0] for r in keep}; R2[m] = keep
            else: R2[m] = R[m]
        v = lbm(prep(R2, Cd, LP, G, Fl, M), M, beta); d = v - b; ci = np.percentile([d[i].mean() for i in I], [2.5, 97.5])
        print(f'  tau {tau}: affected {aff}/{len(M)} ({aff / len(M):.0%} -> sampling time -{0.375 * aff / len(M):.0%}) | truths lost {lost} | '
              f'LB model {v.mean():.4f} d {d.mean():+.4f} [{ci[0]:+.4f},{ci[1]:+.4f}] better {(d > 1e-9).sum()} worse {(d < -1e-9).sum()}', flush=True)


MODEL = sys.argv[1] if len(sys.argv) > 1 else 'mix45avg'   # (11-20) 'mix4': the 0.433 line's own data
A = pd.read_csv(f'{L}/answers_seen_clean.csv').set_index('molecule_id'); A = A.loc[[m for m in json.load(open(f'{O}/far60_ids.json')) if m in A.index]]
if MODEL == 'mix4':
    dbg = dict(pd.read_parquet(f'{L}/mix4fC.debug.parquet')[['molecule_id', 'formulas']].values)
    run_set('far60 (mix4)', A, DB.load_dumps([f'{L}/mix4fC.all.jsonl']), json.load(open(f'{L}/pcf10k_cands.json')), lp_far60_mix4(), None,
            dbg, vote_share(f'{AF}/far60_mix4.vote32.jsonl', dbg), lambda P, M, be: 0.68 * (0.54 * run(P, A, M, 'indb', 10, 0) + 0.23 * run(P, A, M, 'c3', 10, 0)), 0)
    A = pd.read_csv(f'{N}/answers.csv').set_index('molecule_id'); dbg = dict(pd.read_parquet(f'{N}/mix4f.debug.parquet')[['molecule_id', 'formulas']].values)
    G = {m: zs(d) for m, d in json.load(open(f'{N}/gl_cos.json')).items()}
    run_set('npex A+B (mix4, GLACIER 0.5)', A, DB.load_dumps([f'{N}/mix4f.all.jsonl']), json.load(open(f'{N}/pcf_cands.json')), json.load(open(f'{N}/pcf_mix4.csv.lp.json')), G,
            dbg, vote_share(f'{AF}/npexab_mix4.vote32.jsonl', dbg), lambda P, M, be: 0.665 * (0.54 * run(P, A, M, 'indb', 10, be) + 0.46 * run(P, A, M, 'c3', 10, be)), 0.5)
    sys.exit(0)
A = pd.read_csv(f'{L}/answers_seen_clean.csv').set_index('molecule_id'); A = A.loc[[m for m in json.load(open(f'{O}/far60_ids.json')) if m in A.index]]
dbg = dict(pd.read_parquet(f'{L}/mix45avgfC.debug.parquet')[['molecule_id', 'formulas']].values)
run_set('far60', A, DB.load_dumps([f'{L}/mix45avgfC.all.jsonl']), json.load(open(f'{O}/far60_m45_cands.json')), json.load(open(f'{O}/far60_m45_lp.csv.lp.json')), None,
        dbg, vote_share(f'{AF}/far60.vote32.jsonl', dbg), lambda P, M, be: 0.68 * (0.54 * run(P, A, M, 'indb', 10, 0) + 0.23 * run(P, A, M, 'c3', 10, 0)), 0)
A = pd.read_csv(f'{N}/answers.csv').set_index('molecule_id'); dbg = dict(pd.read_parquet(f'{O}/npexab_m45.debug.parquet')[['molecule_id', 'formulas']].values)
G = {m: zs(d) for m, d in json.load(open(f'{O}/npexab_m45_gl_cos.json')).items()}
run_set('npex A+B (GLACIER 0.5)', A, DB.load_dumps([f'{O}/npexab_m45.all.jsonl']), json.load(open(f'{O}/npexab_m45_cands.json')), json.load(open(f'{O}/npexab_m45_lp.csv.lp.json')), G,
        dbg, vote_share(f'{AF}/npexab.vote32.jsonl', dbg), lambda P, M, be: 0.665 * (0.54 * run(P, A, M, 'indb', 10, be) + 0.46 * run(P, A, M, 'c3', 10, be)), 0.5)
