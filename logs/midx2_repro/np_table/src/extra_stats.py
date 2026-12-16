"""Auxiliary numbers for REPORT.md (run after the main build)."""
import json
import sys

import numpy as np
import pandas as pd

orig_d, out_d, orig_pool = sys.argv[1:4]
A = pd.read_parquet(f'{orig_d}/natural_products.parquet')
B = pd.read_parquet(f'{out_d}/natural_products.parquet').set_index('ik14').loc[A.ik14].reset_index()
out = {}

for c in ('pubchem_cid', 'pubchem_substances', 'pubmed_articles', 'patents'):
    a = A[c].astype('int64').values
    b = B[c].astype('int64').values
    nz = (a > 0) & (b > 0)
    out[c] = {
        'exact': int((a == b).sum()),
        'orig_zero': int((a == 0).sum()), 'new_zero': int((b == 0).sum()),
        'median_ratio_new_over_old_nonzero': float(np.median(b[nz] / a[nz])),
        'share_new_gt_old': float((b > a).mean()), 'share_new_lt_old': float((b < a).mean()),
        'sum_old': int(a.sum()), 'sum_new': int(b.sum()),
    }
    d = np.log1p(np.maximum(a, 0)) - np.log1p(np.maximum(b, 0))
    out[c]['log1p_abs_gt_0.1'] = int((np.abs(d) > 0.1).sum())
    out[c]['log1p_abs_gt_0.5'] = int((np.abs(d) > 0.5).sum())
    out[c]['pearson'] = float(np.corrcoef(a, b)[0, 1]) if a.std() and b.std() else None

ex = {}
for key in ('RYYVLZVUVIJVGH', 'MXXWOMGUGJBKIW', 'REFJWTPEDVJJIY'):
    i = A.index[A.ik14 == key][0]
    ex[key] = {'orig': {c: int(A.at[i, c]) for c in ('pubchem_cid', 'pubchem_substances', 'pubmed_articles', 'patents')},
               'new': {c: int(B.at[i, c]) for c in ('pubchem_cid', 'pubchem_substances', 'pubmed_articles', 'patents')}}
out['examples'] = ex

po = set(pd.read_parquet(orig_pool, columns=['key']).key.values)
alt = A.scorer_key.isin(po) | A.ik14.isin(po)
out['pool_flag_original_pool'] = {'orig_true': int(alt.sum()), 'rebuilt_true': int(B.in_casmi_pool.sum()),
                                  'rows_changed': int((alt.values != B.in_casmi_pool.values).sum())}
print(json.dumps(out, indent=1))
json.dump(out, open(f'{out_d}/extra_stats.json', 'w'), indent=1)
