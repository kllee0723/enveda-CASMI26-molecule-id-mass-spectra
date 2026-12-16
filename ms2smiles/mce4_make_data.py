"""(mce4, user 11-12 02:30: all labelled rows + synthetic, from C, 5.5 h) GLACIER merged-collision-energy test, A vs B from e6 (user 11-11 18:00; no C0 control, user). Data contract read (rule 4 eval molecules out, rule 6 Orbitrap NaN, rule 10 npex C natural frequency).
Training rows = N random rows of e6/train.jsonl (pool5, already filtered by the contract) + npex C rows (e6/train_npex.jsonl) once.
Each row gets the original energy list back from train.parquet (row name R<q> = parquet row q) and per-energy weights:
  'true'  : base_peak_intensity of the single-energy spectra of the same molecule + adduct (median if several), all present -> enveda / npex post-hoc merges (verified cos 1.000)
  'fixed' : w(E) log-linear through the enveda medians 20:1, 40:0.718, 60:0.295 (end slopes extrapolated), when singles are missing
  'equal' : npex '20;50' (in-instrument 2-step stepping: no singles; equal weights fitted best, npex_ramp_sweep.log)
Merged rows of other libraries (massbank / mona / msdial / riken, ~0.3%) and Orbitrap rows (ce NaN, rule 6) stay single-valued as in e6.
Eval rows: logs/npex_spec_sim/merged_ce/rows.jsonl (held-out tims of e6/test.jsonl + npex A/B) with w_true (when singles exist) and w_fixed.
  python ms2smiles/mce_make_data.py [N]"""
import json, sys, random, collections, numpy as np, pyarrow.parquet as pq
from rdkit import Chem, RDLogger; RDLogger.DisableLog('rdApp.*')
N = int(sys.argv[1]) if len(sys.argv) > 1 else 640000
M = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles/magma_smoke'; O = M + '/mce4'; C = collections.Counter()
A_ = np.array([20.0, 40.0, 60.0]); L_ = np.log([1.0, 0.718, 0.295])
def wfix(e):
    if e < 20: return float(np.exp(L_[0] + (L_[1] - L_[0]) / 20 * (e - 20)))
    if e > 60: return float(np.exp(L_[2] + (L_[2] - L_[1]) / 20 * (e - 60)))
    return float(np.exp(np.interp(e, A_, L_)))
t = pq.read_table('data/train.parquet', columns=['ingest_lib', 'inchikey14', 'adduct', 'collision_energy_ev', 'base_peak_intensity']).to_pandas()
t['k'] = t.collision_energy_ev.map(lambda v: tuple(float(a) for a in v) if v is not None else ())
tv = t[t.ingest_lib.isin(['enveda-180', 'enveda-np-examples'])]
BP = tv[tv.k.map(len) == 1].groupby(['inchikey14', 'adduct', 'k']).base_peak_intensity.median().to_dict()
def weights(lib, ik, ad, ces):
    if lib == 'enveda-np-examples' and [round(e) for e in ces] == [20, 50]: return [0.5, 0.5], 'equal'
    b = [BP.get((ik, ad, (e,))) for e in ces]
    if all(x is not None and x == x and x > 0 for x in b): w, src = b, 'true'
    else: w, src = [wfix(e) for e in ces], 'fixed'
    s = sum(w); return [x / s for x in w], src
def annotate(r, q):
    x = t.iloc[q]; ces = list(x.k)
    if x.ingest_lib in ('enveda-180', 'enveda-np-examples') and len(ces) > 1 and r['ce'] == r['ce']:
        assert abs(np.mean(ces) - r['ce']) < 1e-6, (r['name'], ces, r['ce'])
        r['ces'] = ces; r['w'], r['wsrc'] = weights(x.ingest_lib, x.inchikey14, x.adduct, ces); C[f'merged {x.ingest_lib} {r["wsrc"]}'] += 1
    else:
        r['ces'] = [r['ce']]; r['w'] = [1.0]; r['wsrc'] = 'single'; C['single-valued' + (' (other-lib merged kept as mean)' if len(ces) > 1 and r['ce'] == r['ce'] else '')] += 1
    return r
# mce4: every row of the e6 pool (pool5 epochs 0 + 1, already filtered by the data contract) + the enveda re-labels that passed the pool
# standard (pool5/envrest_ok.jsonl; contract: to be merged into the next pool), in random order; npex C stays in train_npex.jsonl (once)
SRC = [M + '/e6/train.jsonl', M + '/pool5/envrest_ok.jsonl']; rows = []
for fn in SRC:
    with open(fn, 'rb') as f:
        pos = 0
        for l in f: rows.append((fn, pos)); pos += len(l)
random.Random(11).shuffle(rows); print('rows', len(rows), flush=True)
FH = {fn: open(fn, 'rb') for fn in SRC}
with open(O + '/train.jsonl', 'w') as g:
    for fn, p in rows:
        FH[fn].seek(p); r = json.loads(FH[fn].readline())
        for k in ('lib', 'ic', 'ppm', 'ex'): r.pop(k, None)
        g.write(json.dumps(annotate(r, int(r['name'][1:]))) + '\n')
with open(O + '/train_npex.jsonl', 'w') as g:
    for l in open(M + '/e6/train_npex.jsonl'):
        r = json.loads(l); g.write(json.dumps(annotate(r, int(r['name'][1:]))) + '\n'); C['npex C rows'] += 1
print('training rows:', dict(C), flush=True)
print('training rows:', dict(C))
