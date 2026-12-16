"""Re-implementation of candidate_joins.parquet (no generator was published).

Definitions taken from TECHNICAL_NOTES.md / JOIN_NOTES.json:
  pool_row        scorer_key -> pool_meta.key, zero-based, smallest source row, -1 = none
  tier_row        raw ik14 -> mass-sorted PubChem tier row (smallest row shared by the
                  connectivity), -1 = none; tier_match_count = number of tier rows with it
  pubchemlite_row raw ik14 -> PubChemLite add-on row (smallest row), -1 = none;
                  pubchemlite_match_count = number of PubChemLite rows with it

Tier rows are mapped to ik14 through the CID that produced each tier row:
build_tier_map.py matches final mass-sorted tier rows back to the intermediate
(cid, mass, flat smiles) bins via cid_ik14.npy, so <tier_map.npz> carries the
per-connectivity smallest tier row and row count.  (The notes describe the tier
as the PubChem CID collection; RDKit-on-flat-SMILES is not used.)

usage: python build_candidate_joins.py <natural_products.parquet> <pool_meta.parquet>
        <tier_map.npz> <pubchemlite_meta.pkl> <out.parquet>
"""
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

H_MUL = np.uint64(0x9E3779B97F4A7C15)


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def h14(a):
    arr = np.ascontiguousarray(np.asarray(a, 'S14')).view(np.uint8).reshape(-1, 14)
    hi = arr[:, :8].copy().view(np.uint64).ravel()
    lo = np.zeros((len(arr), 8), np.uint8); lo[:, :6] = arr[:, 8:]
    return hi * H_MUL + lo.view(np.uint64).ravel()


def _row_map(keys):
    """key -> (smallest zero-based row, count)."""
    keys = np.asarray(keys, 'S14')
    s = pd.Series(np.arange(len(keys), dtype=np.int64), index=keys)
    g = s.groupby(level=0)
    return g.min(), g.size()


def main():
    np_p, pool_p, tier_map_p, pl_p, out_p = sys.argv[1:6]
    T = pd.read_parquet(np_p, columns=['ik14', 'scorer_key'])
    ik14 = T.ik14.values.astype('S14')
    scorer = T.scorer_key.values.astype('S14')
    n = len(T)
    log('np rows', n, 'unique ik14', len(np.unique(ik14)))

    # ---- pool_row -------------------------------------------------------
    pool_keys = pd.read_parquet(pool_p, columns=['key']).key.values
    first, size = _row_map(pool_keys)
    pool_row = first.reindex(scorer).fillna(-1).astype(np.int32).values
    log('pool rows', len(pool_keys), 'matches', int((pool_row >= 0).sum()))

    # ---- tier_row / tier_match_count -----------------------------------
    tm = np.load(tier_map_p)
    tkey = tm['keys'].astype('S14'); tmin = tm['min_row']; tcnt = tm['count']
    msg = f'tier map keys {len(tkey)} matched {int((tmin >= 0).sum())} count sum {int(tcnt.sum())}'
    assert len(np.unique(tkey)) == len(tkey), 'duplicate tier map keys'
    tier_row = pd.Series(tmin, index=tkey).reindex(ik14).fillna(-1).astype(np.int64).values
    tier_mc = pd.Series(tcnt, index=tkey).reindex(ik14).fillna(0).astype(np.int32).values
    log(msg, 'tier matches', int((tier_row >= 0).sum()), 'count sum', int(tier_mc.sum()))

    # ---- pubchemlite_row / pubchemlite_match_count ----------------------
    pl = pickle.load(open(pl_p, 'rb'))
    pl_keys = np.asarray(pl['keys'], 'S14')
    first, size = _row_map(pl_keys)
    pl_row = first.reindex(ik14).fillna(-1).astype(np.int32).values
    pl_cnt = size.reindex(ik14).fillna(0).astype(np.int32).values
    log('pubchemlite rows', len(pl_keys), 'matches', int((pl_row >= 0).sum()),
        'duplicate keys', int((size > 1).sum()))

    out = pd.DataFrame({'ik14': T.ik14.values, 'scorer_key': T.scorer_key.values,
                        'pool_row': pool_row, 'tier_row': tier_row, 'tier_match_count': tier_mc,
                        'pubchemlite_row': pl_row, 'pubchemlite_match_count': pl_cnt})
    out.to_parquet(out_p, index=False)
    log('wrote', out_p, out.shape)


if __name__ == '__main__':
    main()
