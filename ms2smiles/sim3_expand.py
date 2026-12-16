"""A-style merged-CE simulation, step 1 (user 11-12 17:50 "a 式更新复合碰撞能的模拟谱"): from plan v3 (acq_plan3.py: [adduct, mean CE, CE list]) take every
MERGED condition and expand it into its single energies (deduplicated per structure) -> a tt_sim_pipe2 plan of singles; single conditions of the plan
are NOT re-simulated (they stay as in sim2). Also writes merged.jsonl: per structure the merged conditions [adduct, mean, list, weights, wsrc] for
the combine step (weights = glacier_mce.wfix; npex in-instrument stepping [20, 50] -> equal).
  python sim3_expand.py plan_v3.jsonl OUT_DIR"""
import json, sys, os, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glacier_mce import wfix
src, out = sys.argv[1:3]; os.makedirs(out, exist_ok=True); C = collections.Counter()
with open(src) as f, open(f'{out}/plan_singles.jsonl', 'w') as ps, open(f'{out}/merged.jsonl', 'w') as pm:
    for l in f:
        r = json.loads(l); mg = [s for s in r['spectra'] if len(s[2]) > 1]
        if not mg: continue
        singles = sorted({(a, float(e)) for a, _, L in mg for e in L}); C['structures'] += 1; C['merged conditions'] += len(mg); C['single predictions'] += len(singles)
        ps.write(json.dumps({'smiles': r['smiles'], 'spectra': [[a, e] for a, e in singles]}) + '\n')
        rows = []
        for a, mean, L in mg:
            eq = [round(e) for e in L] == [20, 50]; rows.append([a, mean, L, wfix(L, equal=eq), 'equal' if eq else 'fixed'])
        pm.write(json.dumps({'smiles': r['smiles'], 'merged': rows}) + '\n')
print(src, dict(C), flush=True)
