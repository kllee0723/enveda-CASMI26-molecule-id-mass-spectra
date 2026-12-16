"""(11-27 user "生成数据，提高>500的比例") Keep lists for the DreaMS-encoder 0.8B data (logs/e2e_clean/dreams08b_data.sh).
Candidates (A/B-invisible, GLACIER.md 11-27 box): npex-seeded = C-seed 0.40 pool (sim_c40/pool.parquet) U the A/B-invisible kept lists of sim3 npex /
ext2m / ext3m; plus COCONUT, COCONUT nbr / nbr07 / nbr50, PubChem-NP. Test mass range 157-1,159 Da. Heavier emphasis: every structure >= 500 Da kept,
< 500 Da structures sampled at the rate that makes >= 500 Da = GT500 (default 0.40; the pool's natural share ~0.29) of the selected structures.
A selected structure gets rows from every store that simulated it (incl. the sim_alt second patterns). Out: <O>/keep_<store>.json, keep_summary.json.
  .venv python: GT500=0.40 python ms2smiles/dreams08b_keep.py OUT_DIR"""
import json, os, sys
from multiprocessing import Pool
import numpy as np, pandas as pd
B = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles'; I = f'{B}/ab_invisible_v1'; O = sys.argv[1]; os.makedirs(O, exist_ok=True)
GT = float(os.environ.get('GT500', '0.40'))
NPEX = ['npex', 'ext2m', 'ext3m', 'alt_ext2m']; OTHER = ['coconut', 'alt_coconut', 'nbr', 'nbr07', 'nbr50', 'alt_nbr', 'alt_nbr07', 'pcnp']


def mass(s):
    from rdkit import Chem, RDLogger; from rdkit.Chem.Descriptors import ExactMolWt; RDLogger.DisableLog('rdApp.*')
    m = Chem.MolFromSmiles(s); return ExactMolWt(m) if m is not None else np.nan


if __name__ == '__main__':
    rd = lambda st: pd.read_json(f'{I}/{st}.jsonl', lines=True) if os.path.getsize(f'{I}/{st}.jsonl') else pd.DataFrame(columns=['smiles', 'ik14'])
    L = {st: rd(st) for st in NPEX + OTHER}
    P = pd.read_parquet(f'{B}/sim_c40/pool.parquet', columns=['ik14', 'mass', 'simulated_in'])
    U = pd.concat([d[['ik14', 'smiles']] for d in L.values()]).drop_duplicates('ik14')
    U = U[~U.ik14.isin(set(P.ik14))]
    with Pool(16) as p: U['mass'] = p.map(mass, U.smiles.tolist(), chunksize=5000)
    M = pd.concat([U[['ik14', 'mass']], P[['ik14', 'mass']]]).drop_duplicates('ik14').set_index('ik14').mass
    M = M[(M >= 157) & (M <= 1159)]; heavy = M >= 500; H, Lc = int(heavy.sum()), int((~heavy).sum())
    f = min(1.0, H * (1 - GT) / GT / max(1, Lc)); rng = np.random.default_rng(2712)
    sel = set(M.index[heavy]) | set(M.index[~heavy][rng.random(Lc) < f])
    print(f'candidates {len(M):,} (157-1,159 Da) | >= 500 Da {H:,} ({H / len(M):.3f}) | < 500 Da kept at {f:.3f} -> selected {len(sel):,} (>= 500 Da {H / len(sel):.3f})', flush=True)
    pool = set(P.ik14); st = {}
    for s in NPEX: k = (set(L[s].ik14) | pool) & sel; json.dump(sorted(k), open(f'{O}/keep_{s}.json', 'w')); st[s] = len(k)   # sim3_rows only emits keys the store has
    k = set(P.ik14[P.simulated_in == '']) & sel; json.dump(sorted(k), open(f'{O}/keep_c40.json', 'w')); st['c40'] = len(k)
    for s in OTHER: k = set(L[s].ik14) & sel; json.dump(sorted(k), open(f'{O}/keep_{s}.json', 'w')); st[s] = len(k)
    sm = dict(gt500_target=GT, candidates=len(M), heavy=H, light_rate=round(f, 4), selected=len(sel), keep=st)
    json.dump(sm, open(f'{O}/keep_summary.json', 'w'), indent=1); print(sm)
