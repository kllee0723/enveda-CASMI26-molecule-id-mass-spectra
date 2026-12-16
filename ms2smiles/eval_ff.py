"""Fold-0 check of a formula-first checkpoint (prompts without a formula answer '<formula>\\n<SMILES>').

  MRR    val_eval_predf_fold0_v3 (the molecules unseen in training; v2 also held 198 npex molecules that are in the training rows) (predicted-formula prompts), n samples, ranked as infer_e2e (rank_samples + F2);
         a formula prefix, should one appear, is stripped first
  vote   val_eval_nof_fold0_v3 (no formula), n_nof samples: formula top-1 accuracy of the majority written prefix vs
         the majority formula of the right-mass SMILES (the two-stage vote), the share of prefixed answers, the
         per-sample accuracy and top-3 hit of the written prefix, and how often the SMILES has the written formula
Generates with generate_vllm.py (arc26 venv) unless the files exist, then scores (CASMI venv); one summary line is
appended to --log.
  python ms2smiles/eval_ff.py --ckpt <dir> --tag <name> --log <file> [--gpu_mem 0.25]
"""
import argparse, json, os, re, subprocess, sys, time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FORM_RE = re.compile(r'(?:[A-Z][a-z]?\d*)+')
MASS_RE = re.compile(r'Neutral monoisotopic mass: ([\d.]+) Da')
PF_RE = re.compile(r'Molecular formula: ([A-Za-z0-9]+)')
AV = '/home/ri/Dev/arc26/.venv/bin/python'


def split_ff(s):
    """(written formula or None, SMILES) of one answer (after its thinking block, if any)"""
    t = s.split('</think>')[-1].strip().split()
    if len(t) >= 2 and FORM_RE.fullmatch(t[0]):
        return t[0], t[1]
    return None, (t[0] if t else '')


def score_mrr(args):
    resp, nm, forms, target, p = args
    sys.path.insert(0, str(ROOT / 'ms2smiles')); sys.path.insert(0, str(ROOT))
    from infer_e2e import rank_samples
    from rdkit import Chem
    t = Chem.MolToInchiKey(Chem.MolFromSmiles(target))[:14]
    _, iks = rank_samples([split_ff(s)[1] for s in resp], nm, forms, 10.0, p, 10.0)
    return 1 / (iks.index(t) + 1) if t in iks[:25] else 0.0


def score_vote(args):
    resp, nm, target = args
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, rdMolDescriptors
    RDLogger.DisableLog('rdApp.*')
    truth = rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(target))
    written, voted = Counter(), Counter()
    n_cons = n_valid = 0   # prefixed answers with a valid SMILES / those whose SMILES has the written formula
    for s in resp:
        f, smi = split_ff(s)
        if f:
            written[f] += 1
        m = Chem.MolFromSmiles(smi) if smi else None
        if m is not None:
            try:
                mf = rdMolDescriptors.CalcMolFormula(m)
                if f:
                    n_valid += 1; n_cons += mf == f
                if abs(Descriptors.ExactMolWt(m) - nm) / nm * 1e6 <= 10:
                    voted[mf] += 1
            except Exception:
                pass
    w = written.most_common(1)[0][0] if written else None
    v = voted.most_common(1)[0][0] if voted else None
    nw = sum(written.values())
    return (w == truth, v == truth, nw / max(len(resp), 1), written[truth] / max(nw, 1),
            truth in [f for f, _ in written.most_common(3)], n_cons / max(n_valid, 1))


def gen(ckpt, data, n, out, gpu_mem, think=False):
    if os.path.exists(out):
        return
    # training shares the GPU and its use varies: wait (up to 15 min) until 85% of the free memory is >= 3 GB, ask vLLM
    # for no more than that, and retry a failed start
    for attempt in range(3):
        for _ in range(30):
            free, total = map(float, subprocess.run(['nvidia-smi', '--query-gpu=memory.free,memory.total',
                                                     '--format=csv,noheader,nounits'], capture_output=True,
                                                    text=True).stdout.split('\n')[0].split(','))
            if 0.85 * free >= 3072:
                break
            time.sleep(30)
        mem = round(min(gpu_mem, 0.85 * free / total), 3)
        env = {**os.environ, 'PYTHONPATH': str(ROOT / 'ms2smiles')}
        r = subprocess.run([AV, str(ROOT / 'ms2smiles/generate_vllm.py'), '--ckpt', ckpt, '--data', data, '--n', str(n),
                            '--dtype', 'float16', '--temperature', '0.8', '--gpu_mem', str(mem), '--out', out]
                           + (['--think', '--max_new', '640'] if think else []),
                           env=env, stdout=open(out + '.log', 'w'), stderr=subprocess.STDOUT)
        if r.returncode == 0:
            return
        time.sleep(60)
    raise RuntimeError(f'generation failed 3 times, see {out}.log')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--log', required=True)
    ap.add_argument('--n', type=int, default=64)
    ap.add_argument('--n_nof', type=int, default=32)
    ap.add_argument('--gpu_mem', type=float, default=0.25)
    ap.add_argument('--out_dir', default=None, help='where the samples go (default: the checkpoint)')
    ap.add_argument('--no_nof', action='store_true', help='skip the no-formula prompts (their samples and formula-vote metrics)')
    ap.add_argument('--think', action='store_true', help='thinking model (frag_think.py rows): thinking prompt, longer answers')
    a = ap.parse_args()
    V = Path(os.environ['EVAL_VDIR']) if os.environ.get('EVAL_VDIR') else ROOT / 'work/ms2smiles'  # EVAL_VDIR: eval files with instrument lines
    od = a.out_dir or a.ckpt
    os.makedirs(od, exist_ok=True)
    g1, g2 = f'{od}/gen_ff_predf_v3_n{a.n}.jsonl', f'{od}/gen_ff_nof_v3_n{a.n_nof}.jsonl'
    gen(a.ckpt, str(V / 'val_eval_predf_fold0_v3.jsonl'), a.n, g1, a.gpu_mem, a.think)
    if not a.no_nof:
        gen(a.ckpt, str(V / 'val_eval_nof_fold0_v3.jsonl'), a.n_nof, g2, a.gpu_mem, a.think)
    sys.path.insert(0, str(ROOT))
    from train_fp import WORK
    pred = {}
    for n in ('tims', 'npall', 'npex', 'nplib'):
        z = np.load(WORK / f'pred_fold0_F2_{n}.npz'); pred.update(dict(zip(z['struct_idx'].tolist(), z['prob'].astype(np.float32))))
    jobs, vs = [], []
    for lg, lv in zip(open(g1), open(V / 'val_eval_predf_fold0_v3.jsonl')):
        dg, dv = json.loads(lg), json.loads(lv)
        u = dv['messages'][1]['content']; f = PF_RE.search(u)
        jobs.append((dg['responses'], float(MASS_RE.search(u).group(1)), {f.group(1)} if f else set(), dg['target'],
                     pred.get(dg['struct_idx'])))
        vs.append(dg['vset'])
    vjobs = []
    for lg, lv in zip(open(g2) if not a.no_nof else (), open(V / 'val_eval_nof_fold0_v3.jsonl')):
        dg, dv = json.loads(lg), json.loads(lv)
        vjobs.append((dg['responses'], float(MASS_RE.search(dv['messages'][1]['content']).group(1)), dg['target']))
    with Pool(12) as p:
        rr = np.array(p.map(score_mrr, jobs, chunksize=4))
        vo = np.array(p.map(score_vote, vjobs, chunksize=4), dtype=float) if vjobs else None
    vs = np.array(vs)
    line = f'{a.tag} [eval v3]: MRR {rr.mean():.4f} (' + ' '.join(f'{s} {rr[vs == s].mean():.4f}' for s in ('tims', 'np', 'npex')) + ')'
    if vo is not None:
        line += (f' | no-formula prompts: written-formula top1 {vo[:, 0].mean():.3f}, SMILES-vote top1 {vo[:, 1].mean():.3f}, '
                 f'prefixed answers {vo[:, 2].mean():.3f}, written per-sample acc {vo[:, 3].mean():.3f}, '
                 f'written top3 {vo[:, 4].mean():.3f}, SMILES = written formula {vo[:, 5].mean():.3f}')
    print(line, flush=True)
    with open(a.log, 'a') as f:
        f.write(line + '\n')


if __name__ == '__main__':
    main()
