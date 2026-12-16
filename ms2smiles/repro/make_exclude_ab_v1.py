"""Rebuild work/ms2smiles/eval_v4/exclude_ab_v1.json (11-21 exclusion list; the original was assembled interactively).

Rule (task archive 11-21): eval v4 A + B molecules (800) plus their neighbours, minus C-group molecules and C neighbours
(A/B molecules themselves are always excluded). Neighbour = fingerprint T > 0.9 (nbr_fp_{G}.parquet, pc_fp_nbr_scan.py)
or spectral entropy similarity above 0.9 when the best-matching held-out query is a timsTOF (vset tims) molecule and above
0.7 for np / npex queries (nbr_spec_{G}.parquet, eval_v4_spec_nbr.py).
Inputs: work/ms2smiles/eval_v4/{holdout,nbr_spec_[ABC],nbr_fp_[ABC]}.parquet. Verified 12-15: identical set to the
original 13,547 keys (800 held out + 12,747 neighbours)."""
import json, sys
import pandas as pd

W = 'work/ms2smiles/eval_v4/'
out = sys.argv[1] if len(sys.argv) > 1 else W + 'exclude_ab_v1.json'
H = pd.read_parquet(W + 'holdout.parquet'); vset = dict(zip(H.inchikey14, H.vset))


def nbrs(g):
    s = pd.read_parquet(W + f'nbr_spec_{g}.parquet'); tims = s.best_query.map(vset).eq('tims')
    s = s[(tims & (s.max_sim > 0.9)) | (~tims & (s.max_sim > 0.7))]
    f = pd.read_parquet(W + f'nbr_fp_{g}.parquet'); f = f[f.max_T > 0.9]
    return set(s.inchikey14) | set(f.inchikey14)


AB = set(H[H.group.isin(['A', 'B'])].inchikey14); C = set(H[H.group == 'C'].inchikey14)
ex = AB | ((nbrs('A') | nbrs('B')) - C - nbrs('C'))
json.dump(sorted(ex), open(out, 'w'))
print(f'{out}: {len(ex):,} (held out {len(AB)}, neighbours {len(ex) - len(AB):,})')
