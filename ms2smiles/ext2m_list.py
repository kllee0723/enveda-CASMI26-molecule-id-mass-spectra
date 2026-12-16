"""(11-13 09:40, user "开始扩 200 万的模拟") Rebuild the T-sorted npex-range list exactly as sim_cache.py prepare(source='npex') did (PubChem rows
with max T >= 0.4 to any npex molecule, nearest first, COCONUT keys out, ik14 dedup), then take the extension tier: lines after the first
1,018,503 (the T >= 0.5 tier of plan v2) down to T >= 0.466 (11-11 plan: about 2M structures in all), minus structures already simulated
(plan v2 npex list, which also took the < 235 Da ones of the lower tier) and minus eval / held-out keys (contract rule 4).
Out: <out>/structures.jsonl {smiles, t, ik14}
  .venv python: python ms2smiles/ext2m_list.py OUT_DIR [T_MIN=0.466]"""
import json, sys, numpy as np, pandas as pd
B = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles'; out = sys.argv[1]; TMIN = float(sys.argv[2]) if len(sys.argv) > 2 else 0.466
PRIOR = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/public_backup/datasets/dmitriigluzdov__casmi26-pubchem-popularity-prior'
TIER = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/public_backup/datasets/dmitriigluzdov__casmi26-attributed-v4g-reproduction-assets'
COCO = TIER + '/coconut-casmi26-candidates/coco_meta.pkl'
R = f'{B}/npex_range'; G = {g: np.load(f'{R}/maxT_{g}.npy', mmap_mode='r') for g in ('A', 'B', 'C', 'other')}
m = np.maximum.reduce([np.asarray(G[g], np.float32) for g in G]); rows = np.flatnonzero(m >= 0.4); rows = rows[np.argsort(-m[rows], kind='stable')]
ik = np.load(f'{PRIOR}/pc_ik14.npy', mmap_mode='r'); off = np.load(f'{TIER}/pubchem_tier__pc_off.npy', mmap_mode='r'); sm = np.load(f'{TIER}/pubchem_tier__pc_smiles.npy', mmap_mode='r')
c = pd.read_pickle(COCO); coco = {k.decode() if isinstance(k, bytes) else str(k) for k in c['keys']}
keys = [bytes(ik[r]).decode() for r in rows]; keep = [i for i, k in enumerate(keys) if k not in coco]; rows = rows[keep]; keys = [keys[i] for i in keep]
S = pd.DataFrame({'ik14': keys, 'row': rows, 't': m[rows]}).drop_duplicates('ik14').reset_index(drop=True)
print('T >= 0.4 list', len(S), '| line 1,018,503 has T', round(float(S.t.iloc[1018502]), 4), '| T >= 0.5:', int((S.t >= 0.5).sum()), '| T >=', TMIN, ':', int((S.t >= TMIN).sum()), flush=True)
ext = S.iloc[1018503:]; ext = ext[ext.t >= TMIN]
done = {json.loads(l)['smiles'] for l in open(f'{B}/sim_plan_v2/plan_npex.jsonl')}
ex = set(json.load(open(f'{B}/v13g_mix2/exclude_ik14.json'))) | set(json.load(open(f'{B}/pretrain_v1/exclude_keys.json')))
smi = [bytes(sm[int(off[r]):int(off[r + 1])]).decode() for r in ext.row]
ext = ext.assign(smiles=smi); n0 = len(ext); ext = ext[~ext.smiles.isin(done) & ~ext.ik14.isin(ex)]
print('extension tier', n0, '-> not yet simulated / not eval', len(ext), '| T range', round(float(ext.t.min()), 4), '-', round(float(ext.t.max()), 4), flush=True)
with open(f'{out}/structures.jsonl', 'w') as f:
    for r in ext.itertuples(): f.write(json.dumps({'smiles': r.smiles, 't': round(float(r.t), 4), 'ik14': r.ik14}) + '\n')
print('written', len(ext))
