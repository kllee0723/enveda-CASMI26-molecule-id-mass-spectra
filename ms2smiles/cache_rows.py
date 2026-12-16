"""Training rows from a per-adduct simulation cache (sim_cache.py), streamed: the first --n structures of plan_sorted.jsonl
(highest T first) with the spectra of every adduct merged per structure, rows as tt_sim.py --rows (the test-time training
format: at most 4 spectra, formula line half of the time, random SMILES). The shards of every adduct hold the plan rows
k::n_workers in plan order, so one ordered merge per shard index needs no memory beyond the open files.
  .venv python: python ms2smiles/cache_rows.py <cache dir> --n 1023484 --workers 6 --out rows.jsonl [--exclude_ik14 keys.json]
"""
import argparse, heapq, json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.path[:0] = [str(Path(__file__).resolve().parent)]


def canon(s):
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    m = Chem.MolFromSmiles(s)
    return Chem.MolToSmiles(m) if m is not None else None


def stream(path, idx):
    """(plan index, record) of one adduct shard, in file order; repeated lines (a chunk redone after a pause) skipped"""
    last, miss = -1, 0
    with open(path) as f:
        for l in f:
            try:
                d = json.loads(l)
            except json.JSONDecodeError:
                continue
            i = idx.get(d['smiles'])
            if i is None:
                miss += 1
                if miss > 5000:   # past the first n structures
                    return
                continue
            miss = 0
            if i > last:
                last = i; yield i, d


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('dir'); ap.add_argument('--n', type=int, required=True); ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--out', required=True); ap.add_argument('--exclude_ik14'); ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--floor', type=float, default=0.1); ap.add_argument('--maxp', type=int, default=32)
    a = ap.parse_args(); d = Path(a.dir)
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors as D
    import synth_frag as F
    from build_data import SYSTEM
    from synth_think import formula_text
    from tt_sim import draw
    P = []; IK = []
    with open(d / 'plan_sorted.jsonl') as f, open(d / 'structures.jsonl') as g:
        S = {}
        for k, l in enumerate(g):
            if k >= 3 * a.n: break
            r = json.loads(l); S[r['smiles']] = r['ik14']
        for k, l in enumerate(f):
            if k >= a.n: break
            s = json.loads(l)['smiles']; P.append(s); IK.append(S.get(s))
    with Pool(8) as p:
        C = p.map(canon, P, chunksize=4000)
    idx = {c: i for i, c in enumerate(C) if c}
    ex = set(json.load(open(a.exclude_ik14))) if a.exclude_ik14 else set()
    print(f'plan rows {len(P):,}, canonical {len(idx):,}, ik14 known {sum(x is not None for x in IK):,}, excluded keys {len(ex):,}', flush=True)
    rng = np.random.default_rng(a.seed); n = drop = excl = 0
    dirs = sorted(x for x in d.glob('adduct_*') if x.is_dir())
    with open(a.out, 'w') as out:
        for k in range(a.workers):
            its = [stream(x / f'shard_{k}.jsonl', idx) for x in dirs if (x / f'shard_{k}.jsonl').exists()]
            cur, rec = None, None
            for i, r in heapq.merge(*its, key=lambda t: t[0]):
                if i != cur:
                    if rec is not None:
                        res = row(rec, IK[cur], ex, rng, a, Chem, D, F, SYSTEM, formula_text, draw); n += res == 1; drop += res == 0; excl += res == -1
                        if res == 1: out.write(row.last + '\n')
                    cur, rec = i, dict(r, spectra=list(r['spectra']))
                else:
                    rec['spectra'] += r['spectra']
            if rec is not None:
                res = row(rec, IK[cur], ex, rng, a, Chem, D, F, SYSTEM, formula_text, draw); n += res == 1; drop += res == 0; excl += res == -1
                if res == 1: out.write(row.last + '\n')
            print(f'shard {k}: rows {n:,}, dropped {drop:,}, excluded {excl:,}', flush=True)
    print(f'done: {n:,} rows, {drop:,} dropped (no usable spectrum), {excl:,} excluded (eval structures)', flush=True)


def row(d, ik, ex, rng, a, Chem, D, F, SYSTEM, formula_text, draw):
    """1 = row in row.last, 0 = no usable spectrum, -1 = excluded; the body of tt_sim.py rows()"""
    if ik in ex:
        return -1
    d['spectra'].sort(key=lambda x: (x['adduct'], x['ce'])); m = Chem.MolFromSmiles(d['smiles'])
    if m is None:
        return 0
    if Chem.MolToInchiKey(m)[:14] in ex:
        return -1
    S = [dict(x, pk=[[u, round(v * v, 3)] for u, v in draw(x['pk'], a.floor, a.maxp)]) for x in d['spectra']]; S = [x for x in S if len(x['pk']) >= 3]
    if not S:
        return 0
    if len(S) > 4:
        S = sorted((S[i] for i in rng.permutation(len(S))[:4]), key=lambda x: (x['adduct'], x['ce']))
    pos = np.mean([F.ADDUCTS[s['adduct']][1] for s in S]) >= 0.5; head = [f'Neutral monoisotopic mass: {d["nm"]:.4f} Da ({"positive" if pos else "negative"} mode).']; has = rng.random() < 0.5
    if has:
        head.append(f'Molecular formula: {formula_text(D.CalcMolFormula(m))}.')
    blocks = [f'{s["adduct"]} {s["ce"]:g} eV: <spec>' + json.dumps({'p': s['p'], 'pk': s['pk']}, separators=(',', ':')) + '</spec>' for s in S]
    t = Chem.MolToSmiles(m, doRandom=True, canonical=False)
    row.last = json.dumps({'messages': [dict(role='system', content=SYSTEM), dict(role='user', content='\n'.join(head + ['Spectra:'] + blocks + ['SMILES of the molecule:'])), dict(role='assistant', content=t)], 'struct_idx': -1, 'lib': 'sim_npex_cache', 'has_formula': has})
    return 1


if __name__ == '__main__':
    main()
