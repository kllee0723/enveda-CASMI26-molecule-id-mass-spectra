"""Rebuild work/ms2smiles/eval_v4/ab_derived_v1.json (11-27 "A/B invisible" list; the original was assembled interactively).

A structure is A/B-derived if it is in an npex-seeded neighbour store only because eval-v4 A/B molecules were seeds:
its A/B-invisible similarity T_vis = max(maxT_C, maxT_other) (10k-fingerprint Tanimoto to the non-A/B npex seeds) is below
the floor of the tier it was selected in.
  1 sim3 npex tier (T >= 0.5) and ext2m tier (0.466-0.5): `drop` of npex_range/ab_visible.parquet (ms2smiles/ab_visible_count.py)
  2 ext3m tier (floor = min T of sim_ext3m/structures.jsonl): any PubChem row of the ik14 with T_vis below the floor (as ab_visible_count2.py)
  3 plan-v2 low tier (structures < 235 Da added after line 1,018,503 of sim_plan_v2/plan_npex.jsonl, floor 0.4): any row with T_vis < 0.4,
    excluding structures of tiers 1/2 selection list
Verified 12-15 against the original 1,541,215 keys: parts 1+2 identical (1,419,066); part 3 recomputes ik14 from SMILES because the
original key file (sim_cache_npex/plan_sorted.jsonl) was deleted -> 11 extra keys, 0 missing (superset, i.e. 11 more structures excluded).
Inputs on the HDD: npex_range/maxT_{A,B,C,other}.npy, npex_range/ab_visible.parquet, sim_ext3m/structures.jsonl, sim_plan_v2/plan_npex.jsonl,
pubchem-popularity-prior pc_ik14.npy.  .venv python: python ms2smiles/repro/make_ab_derived_v1.py [out.json]"""
import json, sys
from multiprocessing import Pool
import numpy as np, pandas as pd

H = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi'; B = f'{H}/ms2smiles'; R = f'{B}/npex_range'
PRIOR = f'{H}/public_backup/datasets/dmitriigluzdov__casmi26-pubchem-popularity-prior'
PLAN, NPEX_TIER = f'{B}/sim_plan_v2/plan_npex.jsonl', 1018503


def ik14(s):
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*'); m = Chem.MolFromSmiles(s)
    try: return Chem.MolToInchiKey(m)[:14] if m else None
    except Exception: return None


def rows_tvis(keys, tmin):
    """All PubChem rows of the given ik14s with max T in [tmin - 1e-4, 0.4667), with their A/B-invisible T_vis (a key counts as derived if ANY row is below the floor)."""
    G = {g: np.asarray(np.load(f'{R}/maxT_{g}.npy', mmap_mode='r'), np.float32) for g in ('A', 'B', 'C', 'other')}
    m = np.maximum.reduce([G[g] for g in G]); rows = np.flatnonzero((m >= tmin - 1e-4) & (m < 0.4667))
    pk = np.load(f'{PRIOR}/pc_ik14.npy', mmap_mode='r'); k = np.array([bytes(pk[r]).decode() for r in rows])
    sel = np.array([x in keys for x in k]); rows, k = rows[sel], k[sel]
    return pd.DataFrame({'ik14': k, 't_vis': np.maximum(G['C'][rows], G['other'][rows])})


if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else 'work/ms2smiles/eval_v4/ab_derived_v1.json'
    V = pd.read_parquet(f'{R}/ab_visible.parquet'); part1 = set(V.ik14[V['drop']])
    X = pd.read_json(f'{B}/sim_ext3m/structures.jsonl', lines=True); f3 = float(X.t.min())
    D3 = rows_tvis(set(X.ik14), f3); part2 = set(D3.ik14[D3.t_vis < f3])
    sm = [json.loads(l)['smiles'] for i, l in enumerate(open(PLAN)) if i >= NPEX_TIER]
    with Pool(8) as p: low = {k for k in p.map(ik14, sm, chunksize=2000) if k}
    D4 = rows_tvis(low, 0.4); part3 = set(D4.ik14[D4.t_vis < 0.4]) - set(V.ik14)
    ex = part1 | part2 | part3
    json.dump(sorted(ex), open(out, 'w'))
    print(f'{out}: {len(ex):,} (npex/ext2m {len(part1):,}, ext3m {len(part2):,}, low tier {len(part3):,})')
