"""(11-20 user "本地测一下效果 / 没有副作用的话下次提交起作为默认") Adduct-implied element constraints as a hard filter on the 0.430 line's candidates
(mix4 samples + PubChem same-formula candidates, improvement-1 key, + GLACIER 0.5 on npex A+B). A candidate must satisfy the constraint of EVERY
adduct among the molecule's spectra:
  A  water loss : [M-H2O+H]+ / [M-H2O-H]- -> O >= 1 ; [M-2H2O+H]+ -> O >= 2
  B  A + [M-H]- -> at least one of O / N / S
  C  B + [M+H]+ -> at least one of N / O / S
Reports truths violating each rule (the side effect: they would be removed) and the LB-model change (paired bootstrap).
  CASMI venv: python ms2smiles/adduct_filter_eval.py"""
import json, sys
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, '/home/ri/Dev/CASMI/ms2smiles')
src = open('/home/ri/Dev/CASMI/ms2smiles/mix45_pcf_eval.py').read(); exec(src[:src.index('# ---------------------------------------------------------------- far60')])
RULES = ('A', 'B', 'C')


def counts(s):
    from rdkit import Chem, RDLogger; RDLogger.DisableLog('rdApp.*')
    m = Chem.MolFromSmiles(s)
    if m is None: return None
    c = {}
    for a in m.GetAtoms(): c[a.GetSymbol()] = c.get(a.GetSymbol(), 0) + 1
    return c


def need(adducts, rule):
    o = 0; het = False; het_pos = False
    for a in adducts:
        if a in ('[M-H2O+H]+', '[M-H2O-H]-'): o = max(o, 1)
        if a == '[M-2H2O+H]+': o = max(o, 2)
        if rule in 'BC' and a == '[M-H]-': het = True
        if rule == 'C' and a == '[M+H]+': het_pos = True
    return o, het or het_pos


def ok(c, req):
    if c is None: return True   # unparsable: keep (as the ranking does)
    o, het = req
    if c.get('O', 0) < o: return False
    if het and not (c.get('O', 0) or c.get('N', 0) or c.get('S', 0)): return False
    return True


def evaluate(name, A, M, P, smi_of, adducts, lbm):
    allsmi = sorted({s for m in M for s in smi_of[m].values()} | {A.loc[m].smiles for m in M})
    with Pool(12) as p: CNT = dict(zip(allsmi, p.map(counts, allsmi, chunksize=500)))
    b = lbm(P); rng = np.random.default_rng(0); I = [rng.integers(0, len(M), len(M)) for _ in range(2000)]
    print(f'\n=== {name}: {len(M)} molecules | baseline LB model {b.mean():.4f}')
    for rule in RULES:
        req = {m: need(adducts.get(m, ()), rule) for m in M}
        bad_truth = [m for m in M if not ok(CNT.get(A.loc[m].smiles), req[m])]
        Q = {}; removed = 0
        for m in M:
            ks, X = P[m]; keep = np.array([ok(CNT.get(smi_of[m].get(k)), req[m]) for k in ks]); removed += (~keep).sum()
            Q[m] = (ks[keep], X[keep]) if keep.any() else (ks, X)
        v = lbm(Q); d = v - b; ci = np.percentile([d[i].mean() for i in I], [2.5, 97.5])
        print(f'  rule {rule}: molecules constrained {sum(any(req[m]) for m in M)} | candidates removed {removed} | TRUTHS violating {len(bad_truth)} {bad_truth[:5]} | '
              f'LB model {v.mean():.4f} d {d.mean():+.4f} [{ci[0]:+.4f},{ci[1]:+.4f}] better {(d > 1e-9).sum()} worse {(d < -1e-9).sum()}', flush=True)


def smimap(R, Cc, M):
    out = {}
    for m in M:
        d = {k: s for k, s, *_ in R.get(m, [])}
        for x in Cc.get(m, []): d.setdefault(x[0], x[1])
        out[m] = d
    return out


# far60 (no GLACIER)
A = pd.read_csv(f'{L}/answers_seen_clean.csv').set_index('molecule_id'); R4 = DB.load_dumps([f'{L}/mix4fC.all.jsonl']); C4 = json.load(open(f'{L}/pcf10k_cands.json')); LP4 = lp_far60_mix4()
M = [m for m in json.load(open(f'{O}/far60_ids.json')) if m in A.index and LP4.get(m) and m in R4]
Fl = E.flags({r[0] for m in M for r in R4.get(m, [])} | {x[0] for m in M for x in C4.get(m, [])}); P = prep(R4, C4, LP4, None, Fl, M)
t = pd.read_parquet(f'{L}/test_far60C.parquet', columns=['molecule_id', 'adduct']); ad = t.groupby('molecule_id').adduct.apply(lambda x: tuple(sorted(set(x.dropna())))).to_dict()
evaluate('far60 (0.430 line minus GLACIER)', A, M, P, smimap(R4, C4, M), ad, lambda Q: 0.68 * (0.54 * run(Q, A, M, 'indb', 10, 0) + 0.23 * run(Q, A, M, 'c3', 10, 0)))
# npex A+B (GLACIER 0.5 = the 0.430 key)
A = pd.read_csv(f'{N}/answers.csv').set_index('molecule_id'); R4 = DB.load_dumps([f'{N}/mix4f.all.jsonl']); C4 = json.load(open(f'{N}/pcf_cands.json'))
LP4 = json.load(open(f'{N}/pcf_mix4.csv.lp.json')); G4 = {m: zs(d) for m, d in json.load(open(f'{N}/gl_cos.json')).items()}
M = [m for m in A.index if LP4.get(m) and m in R4]
Fl = E.flags({r[0] for m in M for r in R4.get(m, [])} | {x[0] for m in M for x in C4.get(m, [])}); P = prep(R4, C4, LP4, G4, Fl, M)
t = pd.read_parquet(f'{N}/test.parquet', columns=['molecule_id', 'adduct']); ad = t.groupby('molecule_id').adduct.apply(lambda x: tuple(sorted(set(x.dropna())))).to_dict()
evaluate('npex A+B (0.430 key)', A, M, P, smimap(R4, C4, M), ad, lambda Q: 0.665 * (0.54 * run(Q, A, M, 'indb', 10, 0.5) + 0.46 * run(Q, A, M, 'c3', 10, 0.5)))
