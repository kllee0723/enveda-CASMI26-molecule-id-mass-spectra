"""(11-27 user "关于ab的排除策略，是否应该假设看不到" -> "1") How many npex-range neighbour-store structures exist ONLY because A/B molecules were seeds.
npex_range/maxT_{A,B,C,other}.npy = per PubChem row the max 10k-fingerprint Tanimoto to the npex seeds of each eval-v4 group (A/B/C 83 each + 1 other,
checked = holdout.parquet groups). Rebuilds the selection list of ext2m_list.py (T_all >= 0.4, COCONUT out, ik14 dedup, nearest first; first 1,018,503
lines = sim3 npex tier, then down to 0.466 = ext2m tier) and recomputes the "A/B invisible" value T_vis = max(C, other):
  kept if T_vis >= 0.466 (the union cut), dropped otherwise (only an A/B seed brought it in).
  .venv python: python ms2smiles/ab_visible_count.py"""
import numpy as np, pandas as pd
B = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles'; R = f'{B}/npex_range'
PRIOR = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/public_backup/datasets/dmitriigluzdov__casmi26-pubchem-popularity-prior'
TIER = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/public_backup/datasets/dmitriigluzdov__casmi26-attributed-v4g-reproduction-assets'
G = {g: np.asarray(np.load(f'{R}/maxT_{g}.npy', mmap_mode='r'), np.float32) for g in ('A', 'B', 'C', 'other')}
m = np.maximum.reduce([G[g] for g in G]); rows = np.flatnonzero(m >= 0.4); rows = rows[np.argsort(-m[rows], kind='stable')]
ik = np.load(f'{PRIOR}/pc_ik14.npy', mmap_mode='r'); c = pd.read_pickle(TIER + '/coconut-casmi26-candidates/coco_meta.pkl')
coco = {k.decode() if isinstance(k, bytes) else str(k) for k in c['keys']}
keys = np.array([bytes(ik[r]).decode() for r in rows]); keep = np.array([k not in coco for k in keys]); rows, keys = rows[keep], keys[keep]
S = pd.DataFrame({'ik14': keys, 'row': rows}).drop_duplicates('ik14').reset_index(drop=True)
S['t_all'] = m[S.row]; S['t_vis'] = np.maximum(G['C'][S.row], G['other'][S.row]); S['t_ab'] = np.maximum(G['A'][S.row], G['B'][S.row])
S['tier'] = np.where(S.index < 1018503, 'sim3 npex (T>=0.5)', 'ext2m (0.466-0.5)'); S = S[(S.index < 1018503) | (S.t_all >= 0.466)]
S['drop'] = S.t_vis < 0.466
print('selection list (both tiers):', len(S)); print(S.groupby('tier').agg(n=('drop', 'size'), only_because_AB=('drop', 'sum')).assign(share=lambda d: (d.only_because_AB / d.n).round(4)).to_string())
D = S[S['drop']]; print('dropped: T_all quantiles', np.round(np.percentile(D.t_all, [10, 50, 90, 99]), 3).tolist(), '| T_vis quantiles', np.round(np.percentile(D.t_vis, [10, 50, 90]), 3).tolist())
print('dropped by T_all band:', pd.cut(D.t_all, [0.466, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01], right=False).value_counts().sort_index().to_dict())
K = S[~S['drop']]; print('kept but nearest seed is A/B (t_ab > t_vis):', int((K.t_ab > K.t_vis).sum()), '| of them t_ab - t_vis > 0.1:', int(((K.t_ab - K.t_vis) > 0.1).sum()))
S[['ik14', 'tier', 't_all', 't_vis', 't_ab', 'drop']].to_parquet(f'{B}/npex_range/ab_visible.parquet'); print('written', f'{B}/npex_range/ab_visible.parquet')
