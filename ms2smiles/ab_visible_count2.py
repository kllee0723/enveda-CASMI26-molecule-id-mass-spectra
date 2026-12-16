"""(11-27 user "1,2") Follow-up of ab_visible_count.py for the other neighbour stores.
  ext3m (npex-seeded, the tier below 0.466, ext3m_list.py): A/B-invisible value T_vis = max(C, other) from npex_range; dropped if T_vis < the tier floor.
  COCONUT neighbour batches nbr / nbr07 / nbr50 (coco_nbr_select.py; seeds = the COCONUT library, recorded as seed_ik14): NOT a leak by construction
  (test molecules that are COCONUT members get neighbours in the same way); counted for information only: structures whose seed is an A/B molecule.
  .venv python: python ms2smiles/ab_visible_count2.py"""
import json, numpy as np, pandas as pd
B = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles'; R = f'{B}/npex_range'
PRIOR = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/public_backup/datasets/dmitriigluzdov__casmi26-pubchem-popularity-prior'
H = pd.read_parquet('/home/ri/Dev/CASMI/work/ms2smiles/eval_v4/holdout.parquet'); AB = set(H[H.group.isin(['A', 'B'])].inchikey14)
X = pd.read_json(f'{B}/sim_ext3m/structures.jsonl', lines=True); tmin = float(X.t.min()); print('ext3m structures', len(X), '| T range', round(tmin, 4), '-', round(float(X.t.max()), 4))
G = {g: np.load(f'{R}/maxT_{g}.npy', mmap_mode='r') for g in ('A', 'B', 'C', 'other')}
ik = np.load(f'{PRIOR}/pc_ik14.npy', mmap_mode='r'); m = np.maximum.reduce([np.asarray(G[g], np.float32) for g in G])
rows = np.flatnonzero((m >= tmin - 1e-4) & (m < 0.4667)); want = set(X.ik14)
k = np.array([bytes(ik[r]).decode() for r in rows]); sel = np.array([x in want for x in k]); rows, k = rows[sel], k[sel]
D = pd.DataFrame({'ik14': k, 'row': rows}).drop_duplicates('ik14')
D['t_vis'] = np.maximum(np.asarray(G['C'], np.float32)[D.row], np.asarray(G['other'], np.float32)[D.row]); D['drop'] = D.t_vis < tmin
print(f'ext3m matched {len(D)} / {len(X)} | only because A/B: {int(D["drop"].sum())} ({D["drop"].mean():.1%}) | T_vis median of dropped {D.t_vis[D["drop"]].median():.3f}')
for n in ('sim_coconut_nbr', 'sim_coconut_nbr07', 'sim_coconut_nbr50'):
    S = pd.read_json(f'{B}/{n}/structures.jsonl', lines=True); a = S.seed_ik14.isin(AB)
    print(f'{n}: structures {len(S):,} | seeds {S.seed_ik14.nunique():,} | seed is an A/B molecule: {int(a.sum()):,} structures ({a.mean():.2%}) from {S.seed_ik14[a].nunique()} A/B seeds')
