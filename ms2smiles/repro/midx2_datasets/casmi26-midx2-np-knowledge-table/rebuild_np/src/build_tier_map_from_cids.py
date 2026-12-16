"""Exact raw-ik14 -> tier-row map from the rebuilt tier's per-row CIDs.

usage: python build_tier_map_from_cids.py <natural_products.parquet>
        <pc_cid_rebuilt.npy> <cid_ik14.npy> <out.npz> [<compare.npz>]
"""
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
    lo = np.zeros((len(arr), 8), np.uint8)
    lo[:, :6] = arr[:, 8:]
    return hi * H_MUL + lo.view(np.uint64).ravel()


def main():
    np_p, cid_p, cid_ik_p, out_p = sys.argv[1:5]
    keys = np.unique(pd.read_parquet(np_p, columns=['ik14']).ik14.values.astype('S14'))
    kh = h14(keys)
    o = np.argsort(kh, kind='stable'); kh = kh[o]
    first = np.concatenate([[True], kh[1:] != kh[:-1]])
    uh = kh[first]; ukeys = keys[o][first]
    cid = np.load(cid_p, mmap_mode='r')
    cid_ik = np.load(cid_ik_p, mmap_mode='r')
    ntier = len(cid)
    min_row = np.full(len(uh), ntier, np.int64)
    cnt = np.zeros(len(uh), np.int64)
    for a in range(0, ntier, 10_000_000):
        ik = np.asarray(cid_ik[cid[a:a + 10_000_000]])
        h = h14(ik)
        j = np.searchsorted(uh, h)
        jc = np.minimum(j, len(uh) - 1)
        gi = np.nonzero((uh[jc] == h) & (ik != b''))[0]
        if len(gi):
            rows = a + gi.astype(np.int64)
            np.minimum.at(min_row, jc[gi], rows)
            cnt += np.bincount(jc[gi], minlength=len(uh))
        log('rows', min(a + 10_000_000, ntier), 'hits', int(len(gi)))
    min_row = np.where(min_row == ntier, -1, min_row)
    np.savez(out_p, keys=ukeys.astype('S14'), min_row=min_row, count=cnt)
    log('wrote', out_p, 'matched', int((min_row >= 0).sum()), 'count sum', int(cnt.sum()))
    if len(sys.argv) > 5:
        old = np.load(sys.argv[5])
        same_keys = np.array_equal(old['keys'], ukeys)
        same_min = np.array_equal(old['min_row'], min_row)
        same_cnt = np.array_equal(old['count'], cnt)
        log('compare to', sys.argv[5], 'keys', same_keys, 'min_row', same_min, 'count', same_cnt)
        if not same_min or not same_cnt:
            d = np.abs(old['min_row'] - min_row)
            log('min_row differing keys', int((old['min_row'] != min_row).sum()), 'max abs diff', int(d.max()))
            log('count differing keys', int((old['count'] != cnt).sum()), 'max abs diff',
                int(np.abs(old['count'] - cnt).max()))


if __name__ == '__main__':
    main()
