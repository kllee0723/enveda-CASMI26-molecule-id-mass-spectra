"""(PRODUCTION BUILD, user 11-12 17:50 "glacier 的 c 组，制作生产版": all npex A + B + C x20, replay from the base's own pool mce4, eval = tims rows only; derived from mce_prod_cv.py)
Production fine-tune CV for the merged-CE models (user 11-12 01:15 "根据规则10微调生产版，看看能拉回来多少"). Rule 10 production recipe:
npex A + B + C x20 + as many replay rows, LR 1e-5, bs 16, one pass. Production cannot be evaluated on npex, so (as prod_lr/build.py): npex A/B molecules
split in two halves (seed 5); fold f trains on C + half f and is evaluated on the other half's held-out npex rows (+ the tims eval rows).
Energy lists: C rows from mce/train_npex.jsonl; A/B label rows (prod_e6/a_all.jsonl, npex_b35/b_all.jsonl, mean CE only) are matched back to their
parquet row by (InChIKey-14, adduct, mean CE) and, when ambiguous ([40] vs [20,40,60]), by peak overlap. npex [20,50] -> wsrc 'equal'.
Replay: random mce3 rows (real + synthetic), held-out molecules excluded. -> mce3/prodcv/f<fold>/{train,train_npex(empty),eval}.jsonl"""
import json, random, os, collections, numpy as np, pyarrow.parquet as pq
from rdkit import Chem, RDLogger; RDLogger.DisableLog('rdApp.*')
M = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles/magma_smoke'; O = M + '/mce3/prodcv'
def ik(s):
    x = Chem.MolFromSmiles(s); return Chem.MolToInchiKey(x)[:14] if x else None
AL = {'[M+CH2O2-H]-': '[M+CHO2]-', '[M-2H2O+H]+': '[M+H-2H2O]+'}
t = pq.read_table('data/train.parquet', columns=['inchikey14', 'adduct', 'collision_energy_ev', 'ms2_mzs'], filters=[('ingest_lib', '=', 'enveda-np-examples')]).to_pandas()
P = collections.defaultdict(list)
for r in t.itertuples():
    ces = [float(x) for x in r.collision_energy_ev]; P[(r.inchikey14, AL.get(r.adduct, r.adduct), round(float(np.mean(ces)), 1))].append((ces, np.asarray(r.ms2_mzs)))
C = collections.Counter(); AB = []
for f in (M + '/prod_e6/a_all.jsonl', M + '/npex_b35/b_all.jsonl'):
    for l in open(f):
        r = json.loads(l); c = P.get((ik(r['smiles']), r['adduct'], round(float(r['ce']), 1)), [])
        if not c: C['A/B row not matched'] += 1; continue
        if len(c) > 1:
            mz = np.array([x for x, _ in r['raw']]); c = [max(c, key=lambda z: (np.abs(z[1][None, :] - mz[:, None]) < 0.005).any(1).mean())]; C['ambiguous, matched by peaks'] += 1
        ces = c[0][0]; r['ces'] = ces; r['w'] = [1.0 / len(ces)] * len(ces); r['wsrc'] = 'single' if len(ces) == 1 else ('equal' if [round(e) for e in ces] == [20, 50] else 'fixed'); AB.append(r); C['A/B rows ' + ('merged' if len(ces) > 1 else 'single')] += 1
CR = [json.loads(l) for l in open(M + '/mce/train_npex.jsonl')]
for r in CR:
    if len(r['ces']) > 1 and [round(e) for e in r['ces']] == [20, 50]: r['wsrc'] = 'equal'
EV = [json.loads(l) for l in open(M + '/mce/eval.jsonl')]
tr = CR + AB; n = len(tr) * 20
P4 = [M + '/mce4/train.jsonl', M + '/mce4/train_extra.jsonl']
tot = sum(1 for f in P4 for _ in open(f)); p = 1.3 * n / tot; rng = random.Random(11); rep = []
for f in P4:
    for l in open(f):
        if rng.random() < p: rep.append(l)
rng.shuffle(rep); rep = rep[:n]
rows = [json.dumps(r) + '\n' for r in tr] * 20 + rep; random.Random(20).shuffle(rows)
d = M + '/mce4/prod'; os.makedirs(d, exist_ok=True); open(d + '/train.jsonl', 'w').writelines(rows); open(d + '/train_npex.jsonl', 'w').close()
ev = [r for r in EV if r['grp'] == 'tims']; open(d + '/eval.jsonl', 'w').writelines(json.dumps(r) + '\n' for r in ev)
print('production | npex rows', len(tr), '(C', len(CR), 'A/B', len(AB), ') x20 + replay', len(rep), 'of', tot, '=', len(rows), 'rows,', len(rows) // 16, 'steps | eval tims rows', len(ev),
      '| npex merged', collections.Counter(','.join(str(round(e)) for e in r['ces']) for r in tr if len(r['ces']) > 1).most_common(5), flush=True)
