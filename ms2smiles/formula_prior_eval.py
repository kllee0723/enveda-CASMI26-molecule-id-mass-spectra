"""(11-17 user "ln(1 + 分子式在 COCONUT 和训练集里出现的次数)" -> "跑") Formula prior for molecules outside the training set: coverage of the true
formula on local_eval/simtest (450 PubChem npex neighbours) and pcnptest (300 PubChem-NP), 12-layer v7 votes (32 no-formula samples).
Candidates = formula.py enumeration UNION vote formulas passing formula.py's rules (as fuse_formulas). Score = explained + wp * ln(1 + prior)
+ w * vote share, for priors: cur = formula_prior.json (COCONUT + train), pubchem = PubChem tier formula counts with the answer's own structure
removed (leave-one-out: every test structure is a PubChem row), and wp / w grids. Also the current list (vote top 1, then formula.py with cur).
Inputs from infer_e2e dumps in local_eval/formchk/<set>/ (E2E_FORMS_TEXTS = texts.json, E2E_VOTE_DUMP = vote32.jsonl).
  CASMI venv: python ms2smiles/formula_prior_eval.py simtest pcnptest"""
import collections, json, math, sys
from collections import Counter
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, '/home/ri/Dev/CASMI/ms2smiles'); sys.path.insert(0, '/home/ri/Dev/CASMI')
from formula import FormulaPredictor, prompt_inputs, _explained, formula_string, parse_formula
from infer_e2e import _formula_rules_ok
C0 = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi'; FC = C0 + '/local_eval/formchk'
PCUR = Counter(json.load(open(C0 + '/kaggle_e2e_dreams12v7/formula_prior.json'))); PPC = Counter(json.load(open(C0 + '/pubchem_formula_count.json')))
FPS = {'cur': FormulaPredictor(PCUR, w_prior=0.1), 'pubchem': FormulaPredictor(PPC, w_prior=0.1)}
norm = lambda f: formula_string(parse_formula(f))


def one(args):
    m, text, votes, truth = args
    nm, pos, mz, it = prompt_inputs(text); out = {}
    for name, fp in FPS.items():
        C = {norm(f): [e, fp.prior.get(f, 0)] for f, e, *_ in fp.candidates(nm, mz, it, pos)}
        for f in votes:
            k = norm(f)
            if k not in C and _formula_rules_ok(parse_formula(k)):
                e = _explained(k, mz, it, pos); C[k] = [0.0 if e != e else e, fp.prior.get(k, 0)]
        if name == 'pubchem' and truth in C: C[truth][1] = max(0, C[truth][1] - 1)   # leave-one-out
        out[name] = C
        M = {k: list(v) for k, v in C.items()}
        if truth in M: M[truth][1] = 0   # (user "搜不到会影响ln那部分") class-3 worst case: the true formula never seen in the prior
        out[name + '_masked'] = M
    tot = sum(votes.values()) or 1; share = Counter()
    for f, n in votes.items(): share[norm(f)] += n / tot
    return m, out, dict(share)


def main():
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, rdMolDescriptors as D
    RDLogger.DisableLog('rdApp.*')
    jobs, meta = [], {}
    for ds in sys.argv[1:]:
        A = pd.read_csv(f'{C0}/local_eval/{ds}/answers.csv').set_index('molecule_id'); T = json.load(open(f'{FC}/{ds}/texts.json'))
        VO = {}
        for l in open(f'{FC}/{ds}/vote32.jsonl'):
            d = json.loads(l); c = Counter()
            for s in d['samples']:
                smi = s.strip().split('\n')[-1].strip(); mol = Chem.MolFromSmiles(smi) if smi else None
                if mol is not None and abs(Descriptors.ExactMolWt(mol) - d['nmass']) / d['nmass'] * 1e6 <= 10: c[D.CalcMolFormula(mol)] += 1
            VO[d['m']] = c
        for m, a in A.iterrows():
            mol = Chem.MolFromSmiles(a.smiles); t = norm(D.CalcMolFormula(mol))
            meta[m] = dict(ds=ds, grp=a.get('set', ds), truth=t, heavy=Descriptors.ExactMolWt(mol) >= 500)
            jobs.append((m, T[m], VO.get(m, Counter()), t))
    with Pool(14) as p: res = p.map(one, jobs, chunksize=4)
    rows = []
    for m, out, share in res:
        x = meta[m]; t = x['truth']; r = dict(grp=x['grp'], heavy=x['heavy'], in_pool=t in out['cur'])
        top_vote = sorted(share, key=lambda f: -share[f])[:1]
        for pv in ('cur', 'cur_masked'):
            Cc = out[pv]; order = sorted(Cc, key=lambda f: -(Cc[f][0] + 0.1 * math.log1p(Cc[f][1]))); cur = list(dict.fromkeys(top_vote + order))
            for k in (1, 3, 5): r[f'current ({pv}) @{k}'] = t in cur[:k]
        Ccur = out['cur']
        r['truth prior 0 (cur)'] = Ccur.get(t, [0, 0])[1] == 0; r['truth prior 0 (pubchem, LOO)'] = out['pubchem'].get(t, [0, 0])[1] == 0
        for pr in ('cur', 'pubchem', 'cur_masked', 'pubchem_masked'):
            C = out[pr]
            for wp in (0.0, 0.03, 0.1):
                for w in (0.0, 0.5, 1.0):
                    if pr != 'cur' and wp == 0.0: continue   # same as cur at wp 0
                    rk = sorted(C, key=lambda f: -(C[f][0] + wp * math.log1p(C[f][1]) + w * share.get(f, 0.0)))
                    for k in (1, 3, 5): r[f'{pr} wp{wp:g} w{w:g} @{k}'] = t in rk[:k]
        rows.append(r)
    R = pd.DataFrame(rows); pd.set_option('display.width', 250); pd.set_option('display.max_rows', 200)
    print('truth in candidate pool (enumeration + votes):', round(R.in_pool.mean(), 3), '| truth formula prior 0: cur', round(R['truth prior 0 (cur)'].mean(), 3), '| pubchem LOO', round(R['truth prior 0 (pubchem, LOO)'].mean(), 3))
    cols = [c for c in R.columns if '@' in c]
    T = pd.concat([R.groupby('grp')[cols].mean(), R.groupby('heavy')[cols].mean().rename(index={False: '<500 Da', True: '>=500 Da'}), R[cols].mean().to_frame('ALL').T]).T.round(3)
    T.columns = [f'{c} (n {n})' for c, n in zip(T.columns, list(R.groupby('grp').size()) + list(R.groupby('heavy').size()) + [len(R)])]
    print(T.to_string())


if __name__ == '__main__':
    main()
