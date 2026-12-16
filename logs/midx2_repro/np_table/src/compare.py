"""Compare rebuilt natural_products.parquet / candidate_joins.parquet with the originals.

usage: python compare.py <orig_dir> <out_dir> <tier_orig_dir> <tier_new_dir> <orig_pool_parquet>
"""
import json
import os
import sys

import numpy as np
import pandas as pd

H_MUL = np.uint64(0x9E3779B97F4A7C15)


def exact(va, vb):
    return (va.eq(vb) | (va.isna() & vb.isna())).mean()


def colstats(A, B, cols, count_cols=(), name=''):
    out = {}
    for c in cols:
        if c not in A or c not in B:
            out[c] = {'missing_in': [x for x in ('orig', 'new') if c not in (A if x == 'orig' else B)]}
            continue
        va, vb = A[c], B[c]
        d = {'exact_frac': float(exact(va, vb)), 'n_orig_null': int(va.isna().sum()), 'n_new_null': int(vb.isna().sum())}
        if pd.api.types.is_numeric_dtype(va) and pd.api.types.is_numeric_dtype(vb):
            fa = pd.to_numeric(va, errors='coerce').astype('float64').values
            fb = pd.to_numeric(vb, errors='coerce').astype('float64').values
            m = np.isfinite(fa) & np.isfinite(fb)
            if m.any():
                d['mean_abs_diff'] = float(np.abs(fa[m] - fb[m]).mean())
                d['max_abs_diff'] = float(np.abs(fa[m] - fb[m]).max())
                if m.sum() > 2 and np.std(fa[m]) > 0 and np.std(fb[m]) > 0:
                    d['pearson'] = float(np.corrcoef(fa[m], fb[m])[0, 1])
            if c in count_cols:
                x, y = np.log1p(np.maximum(fa[m], 0)), np.log1p(np.maximum(fb[m], 0))
                d['log1p_gt_0.1_frac'] = float((np.abs(x - y) > 0.1).mean())
        out[c] = d
    return out


def confusion(A, B, flags):
    out = {}
    for c in flags:
        t = pd.crosstab(A[c].astype(bool), B[c].astype(bool))
        out[c] = {f'orig_{i}_new_{j}': int(t.loc[i, j]) if i in t.index and j in t.columns else 0
                  for i in (False, True) for j in (False, True)}
        out[c]['new_true_orig_false'] = out[c]['orig_False_new_True']
        out[c]['new_false_orig_true'] = out[c]['orig_True_new_False']
    return out


def smiles_at(off, buf, rows):
    o0 = np.asarray(off[rows]); o1 = np.asarray(off[np.asarray(rows) + 1])
    return [bytes(buf[a:b]).decode() for a, b in zip(o0, o1)]


def main():
    orig_d, out_d, tier_orig, tier_new, pool_orig_p = sys.argv[1:6]
    A = pd.read_parquet(os.path.join(orig_d, 'natural_products.parquet'))
    B = pd.read_parquet(os.path.join(out_d, 'natural_products.parquet'))
    rep = {}
    rep['natural_products'] = {}
    rep['natural_products']['rows'] = [len(A), len(B)]
    sa, sb = set(A.ik14), set(B.ik14)
    rep['natural_products']['ik14_sets'] = {'orig': len(sa), 'new': len(sb), 'common': len(sa & sb),
                                            'only_orig': len(sa - sb), 'only_new': len(sb - sa)}
    rep['natural_products']['row_order_ik14_equal'] = int((A.ik14.values == B.ik14.values).sum()) if len(A) == len(B) else None
    rep['natural_products']['mono_mass_sorted'] = [bool(A.mono_mass.is_monotonic_increasing), bool(B.mono_mass.is_monotonic_increasing)]
    idx = A.ik14[A.ik14.isin(sb)]
    A2 = A.set_index('ik14').loc[idx]
    B2 = B.set_index('ik14').loc[idx]
    cols = [c for c in A.columns if c != 'ik14']
    rep['natural_products']['columns'] = colstats(A2, B2, cols,
                                                  count_cols=('pubchem_substances', 'pubmed_articles', 'patents'))
    reps_flags = confusion(A2, B2, ('in_lotus', 'in_npatlas', 'in_casmi_pool', 'in_casmi_train'))
    rep['natural_products']['flag_confusion'] = reps_flags
    # SUMMARY.json values
    summ = {}
    for lab, df in (('orig', A), ('new', B)):
        summ[lab] = dict(rows=len(df), lotus=int(df.in_lotus.sum()), npatlas=int(df.in_npatlas.sum()),
                         both=int((df.in_lotus & df.in_npatlas).sum()),
                         in_casmi_pool=int(df.in_casmi_pool.sum()), in_casmi_train=int(df.in_casmi_train.sum()),
                         in_pubchem=int((df.pubchem_cid > 0).sum()),
                         valid=int((df.scorer_key != '').sum()))
    rep['natural_products']['summary'] = summ

    # ---- original pool alternative -------------------------------------
    po = pd.read_parquet(pool_orig_p, columns=['key']).key.values
    po_set = set(po)
    alt_pool = A.scorer_key.isin(po_set) | A.ik14.isin(po_set)
    Bal = B.set_index('ik14').loc[A.ik14]
    new_pool = Bal.scorer_key.isin(po_set) | Bal.index.isin(po_set)
    rep['natural_products']['in_casmi_pool_if_original_pool'] = {
        'orig_pool_rows': len(po),
        'rows_changed_in_rebuilt_table': int((alt_pool.values != new_pool.values).sum()),
        'rebuilt_true_origpool_false': int((~new_pool & alt_pool.values).sum()),
        'rebuilt_false_origpool_true': int((new_pool & ~alt_pool.values).sum()),
    }

    # ---------------- candidate_joins -----------------------------------
    JA = pd.read_parquet(os.path.join(orig_d, 'candidate_joins.parquet'))
    JB = pd.read_parquet(os.path.join(out_dir := out_d, 'candidate_joins.parquet'))
    rep['candidate_joins'] = {}
    rep['candidate_joins']['rows'] = [len(JA), len(JB)]
    rep['candidate_joins']['ik14_equal_np'] = int((JA.ik14.values == A.ik14.values).sum())
    rep['candidate_joins']['ik14_equal_new'] = int((JB.ik14.values == B.ik14.values).sum())
    Jidx = JA.ik14[JA.ik14.isin(set(JB.ik14))]
    JA2 = JA.set_index('ik14').loc[Jidx]
    JB2 = JB.set_index('ik14').loc[Jidx]
    jcols = [c for c in JA.columns if c != 'ik14']
    rep['candidate_joins']['columns'] = colstats(JA2, JB2, jcols)
    for c in ('pool_row', 'tier_row', 'tier_match_count', 'pubchemlite_row', 'pubchemlite_match_count'):
        va = JA2[c].values.astype('int64'); vb = JB2[c].values.astype('int64')
        rep['candidate_joins'].setdefault('match_rates', {})[c] = {
            'orig_ge0': int((va >= 0).sum()), 'new_ge0': int((vb >= 0).sum()),
            'both_ge0': int(((va >= 0) & (vb >= 0)).sum()),
            'orig_ge0_new_neg': int(((va >= 0) & (vb < 0)).sum()),
            'orig_neg_new_ge0': int(((va < 0) & (vb >= 0)).sum()),
        }
    dv = (JB2.tier_match_count.values.astype('int64') - JA2.tier_match_count.values.astype('int64'))
    rep['candidate_joins']['tier_match_count_delta'] = {
        'unchanged': int((dv == 0).sum()), 'increased': int((dv > 0).sum()), 'decreased': int((dv < 0).sum()),
        'max_delta': int(dv.max()), 'min_delta': int(dv.min()),
        'delta_counts': {str(k): int(v) for k, v in zip(*np.unique(dv, return_counts=True)) if abs(k) <= 3},
    }

    # tier row content check: does the new tier_row point at the same structure?
    toff = np.load(os.path.join(tier_orig, 'pc_off.npy'), mmap_mode='r')
    tbuf = np.load(os.path.join(tier_orig, 'pc_smiles.npy'), mmap_mode='r')
    tmass = np.load(os.path.join(tier_orig, 'pc_mass.npy'), mmap_mode='r')
    noff = np.load(os.path.join(tier_new, 'pc_off.npy'), mmap_mode='r')
    nbuf = np.load(os.path.join(tier_new, 'pc_smiles.npy'), mmap_mode='r')
    nmass = np.load(os.path.join(tier_new, 'pc_mass.npy'), mmap_mode='r')
    m = (JA2.tier_row.values >= 0) & (JB2.tier_row.values >= 0)
    oi = JA2.tier_row.values[m].astype('int64')
    ni = JB2.tier_row.values[m].astype('int64')
    so = smiles_at(toff, tbuf, oi)
    sn = smiles_at(noff, nbuf, ni)
    content = np.array([x == y for x, y in zip(so, sn)])
    mdiff = np.abs(np.asarray(tmass[oi]) - np.asarray(nmass[ni]))
    rep['candidate_joins']['tier_row_content'] = {
        'compared': int(m.sum()), 'same_smiles': int(content.sum()),
        'different_smiles': int((~content).sum()), 'mass_equal_1e-6': int((mdiff < 1e-6).sum()),
        'shift_min': int((ni[content] - oi[content]).min()) if content.any() else None,
        'shift_median': float(np.median(ni[content] - oi[content])) if content.any() else None,
        'shift_max': int((ni[content] - oi[content]).max()) if content.any() else None,
        'shift_negative_count': int(((ni[content] - oi[content]) < 0).sum()) if content.any() else None,
    }

    # the pool key reached by each pool_row (row numbers may legitimately differ
    # between the rebuild and the original pool if their row order differs)
    pn_p = sys.argv[6] if len(sys.argv) > 6 else None
    if pn_p:
        pkn = pd.read_parquet(pn_p, columns=['key']).key.values
        pko = po
        pa = JA2.pool_row.values; pb = JB2.pool_row.values
        both = (pa >= 0) & (pb >= 0)
        same = np.array([pko[int(x)] == pkn[int(y)] for x, y in zip(pa[both], pb[both])])
        rep['candidate_joins']['pool_row_key_reached'] = {
            'compared': int(both.sum()), 'same_key': int(same.sum()), 'different_key': int((~same).sum())}

    # pool_row with original pool
    gp = pd.Series(np.arange(len(po), dtype=np.int64), index=po).groupby(level=0).min()
    alt = gp.reindex(B.scorer_key.values).fillna(-1).astype('int64').values
    rep['candidate_joins']['pool_row_if_original_pool'] = {
        'rows_changed': int((alt != JB.pool_row.values).sum()),
        'rebuilt_neg_origpool_ge0': int(((JB.pool_row.values < 0) & (alt >= 0)).sum()),
        'rebuilt_ge0_origpool_neg': int(((JB.pool_row.values >= 0) & (alt < 0)).sum()),
    }

    with open(os.path.join(out_d, 'comparison.json'), 'w') as fh:
        json.dump(rep, fh, indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
