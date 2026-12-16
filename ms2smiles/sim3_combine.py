"""A-style merged-CE simulation, step 2 (user 11-12 17:50): merged spectra = weighted sums of the single-energy GLACIER-C predictions (sim3_expand.py plan).
Shard k of plan_singles (tt_sim_pipe2 --n_workers N) holds plan lines k, k+N, ...; merged.jsonl has the same line order, so both are streamed together
and matched by line order, checked against the canonical SMILES (the simulator writes canonical SMILES, contract rule 9). Peaks are max-normalised sqrt intensities: A-sum = sqrt(sum_e w_e * I_e^2) / max, m/z merged at 4 decimals, top 100 by intensity.
Output: <out>/shard_<k>.jsonl, sim2 layout: {"smiles", "nm", "spectra": [{"adduct", "ce" (mean), "ces", "w", "wsrc", "p", "pk"}]}.
  python sim3_combine.py DIR N_WORKERS     (DIR = sim3_mceA/<set>: merged.jsonl, singles/shard_<k>.jsonl -> merged_A/)"""
import json, sys, os, collections, itertools
import numpy as np
from rdkit import Chem, RDLogger; RDLogger.DisableLog('rdApp.*')
def canon(x):
    m_ = Chem.MolFromSmiles(x); return Chem.MolToSmiles(m_) if m_ is not None else None
d, nw = sys.argv[1], int(sys.argv[2]); sd = sys.argv[3] if len(sys.argv) > 3 else f'{d}/singles'; od = f'{d}/merged_A'; os.makedirs(od, exist_ok=True); C = collections.Counter()
PLAN_ALL = [json.loads(l) for l in open(f'{d}/merged.jsonl')] if os.environ.get('COMBINE_GLOBAL') else None   # (11-12 plan v4) merged.jsonl of another plan: look up over all lines
for k in range(nw):
    f = f'{sd}/shard_{k}.jsonl'
    if not os.path.exists(f): print('missing', f); continue
    with open(f'{d}/merged.jsonl') as fm, open(f) as fs, open(f'{od}/shard_{k}.jsonl.tmp', 'w') as fo:
        # (11-12 23:30) index the shard's plan lines by SMILES (raw + canonical): failed structures are missing from singles and a
        # streaming realignment consumed the whole plan after one unmatched line; a lookup only loses the unmatched line itself
        plan = PLAN_ALL if PLAN_ALL is not None else [json.loads(l) for l in itertools.islice(fm, k, None, nw)]
        by_raw = {}
        for x in plan: by_raw.setdefault(x['smiles'], x)
        by_can = None
        for ls in fs:
            s = json.loads(ls); m = by_raw.get(s['smiles'])
            if m is None:
                if by_can is None:
                    by_can = {}
                    for x in plan: by_can.setdefault(canon(x['smiles']), x)
                m = by_can.get(s['smiles']) or by_can.get(canon(s['smiles']))
            if m is None: C['singles line without plan match'] += 1; continue
            S = {(x['adduct'], float(x['ce'])): x for x in s['spectra']}; out = []
            for a, mean, L, w, wsrc in m['merged']:
                parts = [S.get((a, float(e))) for e in L]
                if any(p is None or not p['pk'] for p in parts): C['merged skipped (a single missing)'] += 1; continue
                acc = collections.defaultdict(float)
                for p, wi in zip(parts, w):
                    for mz, y in p['pk']: acc[round(mz, 4)] += wi * y * y
                mz = np.array(sorted(acc)); v = np.sqrt(np.array([acc[x] for x in mz])); v = v / v.max()
                if len(mz) > 100: o = np.sort(np.argsort(-v)[:100]); mz, v = mz[o], v[o]
                out.append({'adduct': a, 'ce': mean, 'ces': L, 'w': [round(x, 4) for x in w], 'wsrc': wsrc, 'p': parts[0]['p'], 'pk': [[float(x), round(float(y), 4)] for x, y in zip(mz, v)]})
                C['merged written'] += 1
            fo.write(json.dumps({'smiles': s['smiles'], 'nm': s.get('nm'), 'spectra': out}) + '\n'); C['structures'] += 1
    os.replace(f'{od}/shard_{k}.jsonl.tmp', f'{od}/shard_{k}.jsonl')
print(d, dict(C), flush=True)
