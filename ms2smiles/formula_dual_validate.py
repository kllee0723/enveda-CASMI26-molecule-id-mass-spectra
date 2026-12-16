"""(11-17 user "再试几种不同的组合（之前的几个测试集）,验证一下这个公式。需要有模拟class3") Validate the dual-prior formula score
  explained + wp ln(1 + PubChem count) + wk ln(1 + Kaggle prior count (COCONUT + train)) + w vote share
on every saved vote dump (32 no-formula samples): simtest v7 (npex / ext2m / ext3m), pcnptest v7, mix100 v7 + mix3, mix100b mix3, v4ab v7 + mix4.
Scenarios per molecule:
  as is      : out-of-library sets (ext / pcnp) PubChem leave-one-out (own structure removed), Kaggle as is (they are in neither COCONUT nor train);
               library sets (COCONUT, v4ab) raw counts
  class3 LOO : own structure removed from both priors (PubChem -1; Kaggle -1 when the molecule is in COCONUT / train): structure in no database
  class3 0   : the true formula's count set to 0 in both priors (formula never seen anywhere: worst case)
Schemes: old flow (vote top 1, then formula.py with Kaggle 0.1), PubChem only (0.03, 0, 1), dual (wp, wk, w) variants. Metric: true formula @1 / @3.
  CASMI venv: python ms2smiles/formula_dual_validate.py"""
import json, math, sys
from collections import Counter
from multiprocessing import Pool
import pandas as pd
sys.path.insert(0, '/home/ri/Dev/CASMI/ms2smiles')
import formula_prior_eval as FPE
from formula import parse_formula
from infer_e2e import _formula_rules_ok
L = FPE.C0 + '/local_eval'
COMBOS = [('simtest', 'v7', f'{L}/simtest/answers.csv', f'{L}/formchk/simtest/texts.json', f'{L}/formchk/simtest/vote32.jsonl'),
          ('pcnptest', 'v7', f'{L}/pcnptest/answers.csv', f'{L}/formchk/pcnptest/texts.json', f'{L}/formchk/pcnptest/vote32.jsonl'),
          ('mix100', 'v7', f'{L}/mix100/answers.csv', f'{L}/mix100/texts.json', f'{L}/mix100/v7_vote32.jsonl'),
          ('mix100', 'mix3', f'{L}/mix100/answers.csv', f'{L}/mix100/texts_mix3.json', f'{L}/mix100/mix3_vote32.jsonl'),
          ('mix100b', 'mix3', f'{L}/mix100b/answers.csv', f'{L}/mix100b/run2/texts_mix3.json', f'{L}/mix100b/run2/mix3_vote32.jsonl'),
          ('v4ab', 'v7', f'{L}/formchk/answers.csv', f'{L}/formchk/formula_texts.json', f'{L}/formchk/v7_vote32.jsonl'),
          ('v4ab', 'mix4', f'{L}/formchk/answers.csv', f'{L}/formchk/formula_texts.json', f'{L}/formchk/mix4_vote32.jsonl')]
SCHEMES = {'PubChem only 0.03/0/1': (0.03, 0.0, 1.0), 'dual 0.03/0.05/1': (0.03, 0.05, 1.0), 'dual 0.01/0.05/1': (0.01, 0.05, 1.0),
           'dual 0.03/0.03/1': (0.03, 0.03, 1.0), 'dual 0.03/0.1/1': (0.03, 0.1, 1.0), 'dual 0.03/0.05/2': (0.03, 0.05, 2.0)}


def votes(path):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, rdMolDescriptors as D
    RDLogger.DisableLog('rdApp.*'); VO = {}
    for l in open(path):
        d = json.loads(l); c = Counter()
        for s in d['samples']:
            smi = s.strip().split('\n')[-1].strip(); mol = Chem.MolFromSmiles(smi) if smi else None
            if mol is not None and abs(Descriptors.ExactMolWt(mol) - d['nmass']) / d['nmass'] * 1e6 <= 10:
                f = D.CalcMolFormula(mol)
                if _formula_rules_ok(parse_formula(FPE.norm(f))): c[f] += 1
        VO[d['m']] = c
    return VO


def group(ds, a):
    if ds == 'v4ab': return 'v4ab class1' if a.cls == 1 else 'v4ab COCONUT' if a.in_coconut else 'v4ab other'
    return a.get('set', ds)


def main():
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors as D
    RDLogger.DisableLog('rdApp.*')
    jobs, meta = [], []
    for ds, model, ans, tx, vp in COMBOS:
        A = pd.read_csv(ans).set_index('molecule_id'); T = json.load(open(tx)); VO = votes(vp)
        for m, a in A.iterrows():
            if m not in T: continue
            g = group(ds, a); lib = ds == 'v4ab' or g == 'coconut'
            jobs.append((m, T[m], VO.get(m, Counter()), FPE.norm(D.CalcMolFormula(Chem.MolFromSmiles(a.smiles)))))
            meta.append(dict(combo=f'{ds} / {model}', grp=g, lib=lib))
    with Pool(16) as p: res = p.map(FPE.one, jobs, chunksize=2)
    rows = []
    for (m, out, share), j, x in zip(res, jobs, meta):
        t = j[3]; P0 = {k: v[1] + (1 if k == t else 0) for k, v in out['pubchem'].items()}   # raw PubChem (undo FPE's leave-one-out)
        K0 = {k: v[1] for k, v in out['cur'].items()}; E = {k: v[0] for k, v in out['pubchem'].items()}
        top1 = sorted(share, key=lambda f: -share[f])[:1]
        for scen in ('as is', 'class3 LOO', 'class3 0'):
            P, K = dict(P0), dict(K0)
            if t in P:
                if scen == 'as is' and not x['lib']: P[t] = max(0, P[t] - 1)
                if scen == 'class3 LOO': P[t] = max(0, P[t] - 1); K[t] = max(0, K[t] - 1) if x['lib'] else K[t]
                if scen == 'class3 0': P[t] = 0; K[t] = 0
            old = list(dict.fromkeys(top1 + sorted(E, key=lambda f: -(E[f] + 0.1 * math.log1p(K[f])))))
            r = dict(combo=x['combo'], grp=x['grp'], scen=scen); ranks = {'old flow': old}
            for name, (wp, wk, w) in SCHEMES.items():
                ranks[name] = sorted(E, key=lambda f: -(E[f] + wp * math.log1p(P[f]) + wk * math.log1p(K[f]) + w * share.get(f, 0.0)))
            for name, rk in ranks.items():
                r[name + ' @1'] = t in rk[:1]; r[name + ' @3'] = t in rk[:3]
            rows.append(r)
    R = pd.DataFrame(rows); R.to_parquet(L + '/formchk/dual_validate_rows.parquet')
    cols = [c for c in R.columns if '@' in c]; pd.set_option('display.width', 300); pd.set_option('display.max_rows', 300); pd.set_option('display.max_columns', 30)
    S = R.groupby(['scen', 'combo', 'grp'])[cols].mean(); S['n'] = R.groupby(['scen', 'combo', 'grp']).size()
    for k in ('@1', '@3'):
        c = [x for x in cols if x.endswith(k)]; print(f'===== true formula {k}'); print(S[c + ['n']].rename(columns=lambda s: s.replace(' ' + k, '')).round(2).to_string())


if __name__ == '__main__':
    main()
