"""(12-09 user "先训干净版：从干净 r4 起 的方案造数据") Round-5 LOTUS (r5l) row post-processing for the DreaMS 0.8B e2e rows.
  select: sim3_rows.py outputs -> one row per structure (ik14 of the answer SMILES = last line of the last message), mass > 500 Da cut to
          --heavy share (seeded, as the 18 % npex-like target of rounds 2-4), optional --cap N rows keeping the highest --prio (json {ik14: t}) first.
  hpeak:  final rows (after sqrt): peaks within 0.002 Da of precursor + 1.00783 removed, intensities re-normalised to max 1 - the exact code of
          hpeak_ab_data.py (12-02), applied to every row of the given (simulated-only) file. The 13C isotope at + 1.00336 is kept.
  CASMI venv: python ms2smiles/r5l_post.py select OUT IN [IN ...] [--heavy 0.18] [--cap N --prio prio.json] [--seed 1]
              python ms2smiles/r5l_post.py hpeak OUT IN"""
import argparse, json, re, sys
from multiprocessing import Pool
import numpy as np


def key_mass(s):
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Descriptors import ExactMolWt
    RDLogger.DisableLog('rdApp.*'); m = Chem.MolFromSmiles(s)
    try: return (Chem.MolToInchiKey(m)[:14], ExactMolWt(m)) if m else (None, None)
    except Exception: return (None, None)


def answer(l): return json.loads(l)['messages'][-1]['content'].strip().split('\n')[-1]


def select(a):
    L = [l for f in a.inputs for l in open(f)]
    with Pool(6) as p: KM = p.map(key_mass, [answer(l) for l in L], chunksize=2000)
    seen, keep = set(), []
    for i, (k, w) in enumerate(KM):
        if k is None or k in seen: continue
        seen.add(k); keep.append(i)
    n_dedup = len(keep); rng = np.random.default_rng(a.seed)
    heavy = [i for i in keep if KM[i][1] > 500]; light = [i for i in keep if KM[i][1] <= 500]
    nh = len(heavy) if a.heavy >= 1 else min(len(heavy), int(round(a.heavy / (1 - a.heavy) * len(light))))   # (12-09 user "不要压lotus") --heavy 1 = no cut
    heavy = list(rng.choice(heavy, nh, replace=False)) if nh < len(heavy) else heavy
    keep = light + heavy
    if a.cap and len(keep) > a.cap:
        pr = json.load(open(a.prio)) if a.prio else {}
        o = np.lexsort((rng.random(len(keep)), [-pr.get(KM[i][0], 0.0) for i in keep])); keep = [keep[j] for j in o[:a.cap]]
    keep = sorted(keep)
    with open(a.out, 'w') as f:
        for i in keep: f.write(L[i])
    print(f'select: rows in {len(L):,} | one per structure {n_dedup:,} | heavy kept {nh:,} of {len([i for i in range(len(L)) if KM[i][1] and KM[i][1] > 500]):,} (target share {a.heavy}) '
          f'| cap {a.cap or "-"} | out {len(keep):,} (heavy share {sum(KM[i][1] > 500 for i in keep) / max(len(keep), 1):.3f})', flush=True)


def hpeak(a):
    rx = re.compile(r'^(.*: )<spec>(.*)</spec>$'); n = spec = drop = 0
    with open(a.inputs[0]) as fi, open(a.out, 'w') as ff:
        for l in fi:
            n += 1; r = json.loads(l); lines = []
            for line in r['messages'][1]['content'].split('\n'):
                m = rx.match(line)
                if m:
                    s = json.loads(m.group(2)); p = s['p']; spec += 1
                    pk = [q for q in s['pk'] if abs(q[0] - (p + 1.00783)) > 0.002]
                    if len(pk) < len(s['pk']):
                        drop += 1; mx = max((q[1] for q in pk), default=1.0) or 1.0
                        s['pk'] = [[q[0], round(q[1] / mx, 3)] for q in pk] if mx < 1.0 else pk
                        line = m.group(1) + '<spec>' + json.dumps(s, separators=(',', ':')) + '</spec>'
                lines.append(line)
            r['messages'][1]['content'] = '\n'.join(lines); ff.write(json.dumps(r, ensure_ascii=False) + '\n')
    print(f'hpeak: rows {n:,} | spectra {spec:,} | spectra with the + 1.00783 peak removed {drop:,} ({drop / max(spec, 1) * 100:.1f} %)', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=['select', 'hpeak']); ap.add_argument('out'); ap.add_argument('inputs', nargs='+')
    ap.add_argument('--heavy', type=float, default=0.18); ap.add_argument('--cap', type=int, default=0); ap.add_argument('--prio'); ap.add_argument('--seed', type=int, default=1)
    a = ap.parse_args(); select(a) if a.mode == 'select' else hpeak(a)
