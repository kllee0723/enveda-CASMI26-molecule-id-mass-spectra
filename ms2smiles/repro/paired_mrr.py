"""Paired fold-0 MRR comparison of two checkpoints already evaluated with eval_ff.py.

Reads the generated samples that eval_ff.py left in each --out_dir (gen_ff_predf_v3_n<N>.jsonl), re-scores them
per molecule with eval_ff's own score_mrr (same ranking as infer_e2e), and reports

  MRR(A), MRR(B), the paired delta B - A, and a bootstrap 95 % CI of the delta (10,000 resamples of molecules),

overall and per eval-v3 subset (tims / np / npex). Acceptance for a rebuild (REPRO_PLAN §2.1): CI lower bound >= -0.02.

  .venv/bin/python ms2smiles/repro/paired_mrr.py --a <out_dir_original> --b <out_dir_rebuild> [--n 64]
  EVAL_VDIR must point at the instr_v3 eval directory, as for eval_ff.py.
"""
import argparse, json, os, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'ms2smiles'))
from eval_ff import MASS_RE, PF_RE, score_mrr  # noqa: E402


def load(gen_path, val_path, pred):
    jobs, vs = [], []
    for lg, lv in zip(open(gen_path), open(val_path)):
        dg, dv = json.loads(lg), json.loads(lv)
        u = dv['messages'][1]['content']
        f = PF_RE.search(u)
        jobs.append((dg['responses'], float(MASS_RE.search(u).group(1)), {f.group(1)} if f else set(),
                     dg['target'], pred.get(dg['struct_idx'])))
        vs.append(dg['vset'])
    return jobs, np.array(vs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--a', required=True, help='out_dir of the reference model (e.g. the original mix2)')
    ap.add_argument('--b', required=True, help='out_dir of the rebuilt model')
    ap.add_argument('--n', type=int, default=64)
    ap.add_argument('--boot', type=int, default=10000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--log', default=None)
    a = ap.parse_args()

    V = Path(os.environ['EVAL_VDIR']) if os.environ.get('EVAL_VDIR') else ROOT / 'work/ms2smiles'
    val = V / 'val_eval_predf_fold0_v3.jsonl'
    sys.path.insert(0, str(ROOT))
    from train_fp import WORK
    pred = {}
    for n in ('tims', 'npall', 'npex', 'nplib'):
        z = np.load(WORK / f'pred_fold0_F2_{n}.npz')
        pred.update(dict(zip(z['struct_idx'].tolist(), z['prob'].astype(np.float32))))

    rr, vsets = {}, None
    for key, od in (('A', a.a), ('B', a.b)):
        g = Path(od) / f'gen_ff_predf_v3_n{a.n}.jsonl'
        if not g.exists():
            sys.exit(f'missing {g} -- run eval_ff.py --out_dir {od} first')
        jobs, vs = load(g, val, pred)
        with Pool(12) as p:
            rr[key] = np.array(p.map(score_mrr, jobs, chunksize=4))
        vsets = vs if vsets is None else vsets
        if len(rr[key]) != len(vsets):
            sys.exit(f'row count mismatch: {len(rr[key])} vs {len(vsets)}')
    if len(rr['A']) != len(rr['B']):
        sys.exit('A and B were scored on a different number of molecules')

    rng = np.random.default_rng(a.seed)
    lines = []
    for name, m in [('all', np.ones(len(vsets), bool))] + [(s, vsets == s) for s in ('tims', 'np', 'npex')]:
        if m.sum() == 0:
            continue
        xa, xb = rr['A'][m], rr['B'][m]
        d = xb - xa
        idx = rng.integers(0, m.sum(), size=(a.boot, m.sum()))
        bd = d[idx].mean(axis=1)
        lo, hi = np.percentile(bd, [2.5, 97.5])
        verdict = 'PASS' if lo >= -0.02 else 'FAIL'
        lines.append(f'{name:5s} n={m.sum():4d}  A {xa.mean():.4f}  B {xb.mean():.4f}  '
                     f'delta {d.mean():+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  '
                     + (f'({verdict} at -0.02)' if name == 'all' else ''))
    out = f'paired MRR [eval v3, n={a.n}]  A={a.a}  B={a.b}\n' + '\n'.join(lines)
    print(out, flush=True)
    if a.log:
        with open(a.log, 'a') as f:
            f.write(out + '\n')


if __name__ == '__main__':
    main()
