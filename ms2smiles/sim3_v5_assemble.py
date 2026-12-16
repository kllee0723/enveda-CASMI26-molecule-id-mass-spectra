"""Plan-v5 simulated spectra per structure, all GLACIER C production (user 11-12 23:55 "全部用 C 版重新模拟").
Single-energy predictions live in three simulations with different line orders: sim3_mceA/<set>/singles (A-style run, plan v3 expansions),
sim3_v5delta/<set>/singles, sim3_v5rest/<set>/singles. Hash-partition join (no random reads on the HDD, bounded memory):
  1. partition: every source shard -> keep the (adduct, energy) predictions plan v5 needs for that structure -> bucket crc32(smiles) % NB
  2. join, per bucket: per structure of plan v5 -> single conditions = the prediction at that energy; merged conditions = A-sum of the
     singles of its list with glacier_mce.wfix weights ([20, 50] equal), exactly as sim3_combine.py (sqrt(sum w I^2), max-normalised,
     m/z merged at 4 decimals, top 100)
Output <out>/final_<b>.jsonl.gz (parts and finals gzip level 1: disk space): {"smiles" (simulator canonical), "nm", "spectra": [{"adduct", "ce" (mean), "ces" (list), "merged", "p", "pk"}]}
  .venv479 python: python sim3_v5_assemble.py <set> OUT_DIR [NB=64]"""
import collections, gzip, json, os, sys, zlib, glob
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
B = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles'
k, out = sys.argv[1], sys.argv[2]; NB = int(sys.argv[3]) if len(sys.argv) > 3 else 64
SRC = sorted(glob.glob(f'{B}/sim3_mceA/{k}/singles/shard_*.jsonl') + glob.glob(f'{B}/sim3_v5delta/{k}/singles/shard_*.jsonl') + glob.glob(f'{B}/sim3_v5rest/{k}/singles/shard_*.jsonl'))
if os.environ.get('ASM_SRC'): SRC = sorted(glob.glob(os.environ['ASM_SRC']))   # (11-13) other simulations (sim_ext2m): ASM_SRC = glob of the single-energy shards, ASM_PLAN = its plan-v5 file


def canon(s):
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    m = Chem.MolFromSmiles(s)
    return Chem.MolToSmiles(m) if m is not None else None


def bucket(s): return zlib.crc32(s.encode()) % NB


def partition(f):
    C = collections.Counter(); tag = (f.split('/ms2smiles/')[1].split('/')[0] if '/ms2smiles/' in f else os.path.basename(os.path.dirname(os.path.dirname(os.path.abspath(f))))) + '_' + os.path.basename(f).split('.')[0]   # (11-29 handover) any directory layout
    fo = {b: gzip.open(f'{out}/part/{b}_{tag}.jsonl.gz', 'wt', compresslevel=1) for b in range(NB)}   # gzip: HDD has 49 GB free (11-13)
    for l in open(f):
        try: r = json.loads(l)
        except json.JSONDecodeError: C['bad line'] += 1; continue
        nd = NEED.get(r['smiles'])
        if nd is None: C['structure not in plan v5'] += 1; continue
        sp = [x for x in r['spectra'] if (x['adduct'], round(float(x['ce']), 1)) in nd and x.get('pk')]
        if not sp: C['no needed prediction'] += 1; continue
        fo[bucket(r['smiles'])].write(json.dumps({'smiles': r['smiles'], 'nm': r.get('nm'), 'spectra': [{'adduct': x['adduct'], 'ce': x['ce'], 'p': x['p'], 'pk': x['pk']} for x in sp]}, separators=(',', ':')) + '\n')
        C['lines kept'] += 1; C['predictions kept'] += len(sp)
    for x in fo.values(): x.close()
    return f, dict(C)


def asum(parts, w):
    acc = collections.defaultdict(float)
    for p, wi in zip(parts, w):
        for mz, y in p['pk']: acc[round(mz, 4)] += wi * y * y
    mz = np.array(sorted(acc)); v = np.sqrt(np.array([acc[x] for x in mz])); v = v / v.max()
    if len(mz) > 100: o = np.sort(np.argsort(-v)[:100]); mz, v = mz[o], v[o]
    return [[float(x), round(float(y), 4)] for x, y in zip(mz, v)]


def join(b):
    from glacier_mce import wfix
    C = collections.Counter(); S = {}
    for f in glob.glob(f'{out}/part/{b}_*.jsonl.gz'):
        for l in gzip.open(f, 'rt'):
            r = json.loads(l); d = S.setdefault(r['smiles'], {'nm': r['nm'], 'sp': {}})
            for x in r['spectra']: d['sp'].setdefault((x['adduct'], round(float(x['ce']), 1)), x)
    with gzip.open(f'{out}/final_{b}.jsonl.gz', 'wt', compresslevel=1) as fo:
        for c, conds in PLAN.items():
            if bucket(c) != b: continue
            d = S.get(c)
            if d is None: C['structure without predictions'] += 1; continue
            outs = []
            for a, mean, L in conds:
                L = [round(float(e), 1) for e in L]
                if len(L) == 1:
                    x = d['sp'].get((a, L[0]))
                    if x is None: C['single missing'] += 1; continue
                    outs.append({'adduct': a, 'ce': mean, 'ces': L, 'merged': False, 'p': x['p'], 'pk': x['pk']}); C['single'] += 1
                else:
                    parts = [d['sp'].get((a, e)) for e in L]
                    if any(p is None for p in parts): C['merged missing a single'] += 1; continue
                    eq = [round(e) for e in L] == [20, 50]; w = wfix(L, equal=eq)
                    outs.append({'adduct': a, 'ce': mean, 'ces': L, 'merged': True, 'p': parts[0]['p'], 'pk': asum(parts, w)}); C['merged'] += 1
            if outs:
                fo.write(json.dumps({'smiles': c, 'nm': d['nm'], 'spectra': outs}) + '\n'); C['structures'] += 1
    return b, dict(C)


if __name__ == '__main__':
    os.makedirs(f'{out}/part', exist_ok=True)
    V5 = [json.loads(l) for l in open(os.environ.get('ASM_PLAN') or f'{B}/sim_plan_v5/plan_{k}.jsonl')]
    if os.environ.get('ASM_LIMIT'): V5 = V5[:int(os.environ['ASM_LIMIT'])]
    with Pool(12) as p: CC = p.map(canon, [r['smiles'] for r in V5], chunksize=4000)
    PLAN = {c: r['spectra'] for c, r in zip(CC, V5) if c}
    if os.environ.get('ASM_LIMIT'): PLAN = dict(list(PLAN.items())[:int(os.environ['ASM_LIMIT'])])   # smoke test
    NEED = {c: {(a, round(float(e), 1)) for a, _, L in v for e in L} for c, v in PLAN.items()}
    del V5; print(k, 'plan v5 structures', len(PLAN), '| sources', len(SRC), flush=True)
    tot = collections.Counter()
    with Pool(min(12, len(SRC))) as p:
        for f, c in p.imap_unordered(partition, SRC): print('partition', f.split('/ms2smiles/')[-1], c, flush=True); tot.update(c)
    print('partition total', dict(tot), flush=True)
    tot = collections.Counter()
    with Pool(int(os.environ.get('ASM_PROCS', '4'))) as p:   # a bucket parsed is ~1/64 of all predictions; 4 at a time keeps memory moderate (11-17: ASM_PROCS)
        for b, c in p.imap_unordered(join, range(NB)): tot.update(c)
    print('join total', dict(tot), flush=True)
