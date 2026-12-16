"""Dual-mode (canonical / random spelling) continuation of a plain-prompt model, after the v5 mixfull experiment
(2026-11-02: half 'Canonical SMILES of the molecule:' prompts with canonical answers, half plain prompts with random
spellings; sampling 32 + 32 under the two prompts gave fold-0 0.163 vs 0.143-0.148 for 64 under either alone).

  build: a random --n slice of a training file; each row with probability 1/2 gets the canonical prompt and the RDKit
         canonical answer, else the plain prompt and a fresh random spelling. Formula-first answers ('<formula>\\n<SMILES>')
         keep their formula line.
  eval:  fold-0 MRR@25 of the plain samples (first --n_plain of eval_ff.py's gen_ff_predf_v3_n64.jsonl), of --n_canon
         samples under the canonical prompt, and of both pooled, ranked as eval_ff.py (rank_samples + F2).
  val:   the validation rows in the same four modes as the training rows: each row independently with or without the
         formula (without: formula line removed, answer '<formula>\\n<SMILES>') and canonical prompt + canonical answer or
         plain prompt + random spelling; a shuffled --n subset goes to <out stem>_<n>.jsonl for a fixed eval_loss set.
  python ms2smiles/canon_mix.py build --src train_v7_ff.jsonl --n 170000 --out mix.jsonl
  python ms2smiles/canon_mix.py val --src work/ms2smiles/val_fold0_v2.jsonl --n 500 --out work/ms2smiles/val_fold0_v3.jsonl
  python ms2smiles/canon_mix.py eval --ckpt CK --out_dir CK/ff_eval --tag T --log mrr.log
"""
import argparse, json, os, random, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'ms2smiles')); sys.path.insert(0, str(ROOT))
LAST = 'SMILES of the molecule:'
CANON = 'Canonical ' + LAST


def build(a):
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    rows = open(a.src).readlines()
    rng = random.Random(a.seed)
    rng.shuffle(rows)
    out, n_can, drop = [], 0, 0
    for l in rows:
        if len(out) >= a.n:
            break
        d = json.loads(l)
        u, ans = d['messages'][1]['content'], d['messages'][2]['content'].strip()
        lines = ans.split('\n')
        m = Chem.MolFromSmiles(lines[-1])
        if m is None or not u.endswith(LAST):
            drop += 1
            continue
        if rng.random() < 0.5:
            d['messages'][1]['content'] = u[:-len(LAST)] + CANON
            lines[-1] = Chem.MolToSmiles(m)
            n_can += 1
        else:
            lines[-1] = Chem.MolToSmiles(m, doRandom=True, canonical=False)
        d['messages'][2]['content'] = '\n'.join(lines)
        out.append(json.dumps(d, ensure_ascii=False) + '\n')
    with open(a.out, 'w') as f:
        f.writelines(out)
    print(f'{len(out)} rows -> {a.out} (canonical share {n_can / len(out):.3f}, dropped {drop})')


def build_val(a):
    import re
    from collections import Counter
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors
    RDLogger.DisableLog('rdApp.*')
    form_line = re.compile(r'^Molecular formula: .*\n', re.M)
    rows = open(a.src).readlines()
    rng = random.Random(a.seed)
    rng.shuffle(rows)
    out, mode = [], Counter()
    for l in rows:
        d = json.loads(l)
        u, ans = d['messages'][1]['content'], d['messages'][2]['content'].strip().split()[-1]
        m = Chem.MolFromSmiles(ans)
        assert m is not None and u.endswith(LAST) and form_line.search(u), l[:200]
        canon, has_f = rng.random() < 0.5, rng.random() < 0.5
        smi = Chem.MolToSmiles(m) if canon else Chem.MolToSmiles(m, doRandom=True, canonical=False)
        if canon:
            u = u[:-len(LAST)] + CANON
        if not has_f:
            u = form_line.sub('', u, count=1)
            smi = f'{rdMolDescriptors.CalcMolFormula(m)}\n{smi}'
        d['messages'][1]['content'], d['messages'][2]['content'] = u, smi
        d['has_formula'], d['canon_mode'] = has_f, canon
        mode[('canon' if canon else 'random', 'formula' if has_f else 'no_formula')] += 1
        out.append(json.dumps(d, ensure_ascii=False) + '\n')
    with open(a.out, 'w') as f:
        f.writelines(out)
    sub = Path(a.out).with_name(f'{Path(a.out).stem}_{a.n}.jsonl')
    with open(sub, 'w') as f:
        f.writelines(out[:a.n])
    print(f'{len(out)} rows -> {a.out}, first {a.n} -> {sub}; modes {dict(mode)}')


def grpo_prompts(a):
    """GRPO rows ({messages, solution}): each row with probability 1/2 gets the canonical prompt (the answers are judged
    by molecule, so `solution` stays as it is)."""
    rng, n, c = random.Random(a.seed), 0, 0
    with open(a.out, 'w') as f:
        for l in open(a.src):
            d = json.loads(l)
            u = d['messages'][1]['content']
            assert u.endswith(LAST)
            if rng.random() < 0.5:
                d['messages'][1]['content'] = u[:-len(LAST)] + CANON
                c += 1
            n += 1
            f.write(json.dumps(d, ensure_ascii=False) + '\n')
    print(f'{n} prompts -> {a.out} (canonical share {c / n:.3f})')


def evaluate(a):
    import numpy as np
    from multiprocessing import Pool
    import eval_ff as E
    from train_fp import WORK
    V = Path(os.environ['EVAL_VDIR']) if os.environ.get('EVAL_VDIR') else ROOT / 'work/ms2smiles'  # EVAL_VDIR: eval files with instrument lines
    od = Path(a.out_dir)
    od.mkdir(parents=True, exist_ok=True)
    src = V / 'val_eval_predf_fold0_v3.jsonl'
    cval = od / 'val_eval_predf_v3_canon.jsonl'
    if not cval.exists():
        with open(cval, 'w') as f:
            for l in open(src):
                d = json.loads(l)
                assert d['messages'][1]['content'].endswith(LAST)
                d['messages'][1]['content'] = d['messages'][1]['content'][:-len(LAST)] + CANON
                f.write(json.dumps(d, ensure_ascii=False) + '\n')
    gp = od / 'gen_ff_predf_v3_n64.jsonl'        # plain samples from eval_ff.py
    if not gp.exists():
        E.gen(a.ckpt, str(src), 64, str(gp), a.gpu_mem, a.think)
    gc = od / f'gen_canon_v3_n{a.n_canon}.jsonl'
    E.gen(a.ckpt, str(cval), a.n_canon, str(gc), a.gpu_mem, a.think)
    pred = {}
    for n in ('tims', 'npall', 'npex', 'nplib'):
        z = np.load(WORK / f'pred_fold0_F2_{n}.npz'); pred.update(dict(zip(z['struct_idx'].tolist(), z['prob'].astype(np.float32))))
    sets = {'plain': [], 'canon': [], 'mix': []}
    vs = []
    for lp, lc, lv in zip(open(gp), open(gc), open(src)):
        dp, dc, dv = json.loads(lp), json.loads(lc), json.loads(lv)
        assert dp['struct_idx'] == dc['struct_idx'] == dv['struct_idx']
        u = dv['messages'][1]['content']; f = E.PF_RE.search(u)
        common = (float(E.MASS_RE.search(u).group(1)), {f.group(1)} if f else set(), dp['target'], pred.get(dp['struct_idx']))
        rp, rc = dp['responses'][:a.n_plain], dc['responses'][:a.n_canon]
        sets['plain'].append((dp['responses'][:64],) + common)
        sets['canon'].append((dc['responses'],) + common)
        sets['mix'].append((rp + rc,) + common)
        vs.append(dp['vset'])
    vs = np.array(vs)
    with Pool(12) as p:
        res = {k: np.array(p.map(E.score_mrr, v, chunksize=4)) for k, v in sets.items()}
    names = {'plain': 'plain 64', 'canon': f'canonical {a.n_canon}', 'mix': f'plain {a.n_plain} + canonical {a.n_canon}'}
    line = f'{a.tag} [eval v3]: ' + ' | '.join(f'{names[k]} MRR {r.mean():.4f} (' + ' '.join(f'{s} {r[vs == s].mean():.4f}' for s in ('tims', 'np', 'npex')) + ')'
                                      for k, r in res.items())
    print(line, flush=True)
    with open(a.log, 'a') as f:
        f.write(line + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['build', 'val', 'grpo', 'eval'])
    ap.add_argument('--src'); ap.add_argument('--out'); ap.add_argument('--n', type=int, default=170000)
    ap.add_argument('--seed', type=int, default=11)
    ap.add_argument('--ckpt'); ap.add_argument('--out_dir'); ap.add_argument('--tag'); ap.add_argument('--log')
    ap.add_argument('--n_plain', type=int, default=32); ap.add_argument('--n_canon', type=int, default=32)
    ap.add_argument('--gpu_mem', type=float, default=0.85)
    ap.add_argument('--think', action='store_true', help='eval: thinking model (generation prompt opens the block)')
    a = ap.parse_args()
    {'build': build, 'val': build_val, 'grpo': grpo_prompts, 'eval': evaluate}[a.cmd](a)


if __name__ == '__main__':
    main()
