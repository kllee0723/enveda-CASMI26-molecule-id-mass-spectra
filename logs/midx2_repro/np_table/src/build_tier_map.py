"""Rebuild the raw-ik14 -> tier-row join for the rebuilt PubChem tier.

The tier arrays (pc_mass/pc_off/pc_smiles) have no accompanying cid array, but
the intermediate mass-bin parquet files (120,868,956 rows, the in-range CID
collection) carry cid, mass and the stereo-stripped SMILES for every PubChem
CID.  The final tier is a filtered, mass-sorted subset of those rows; the final
row count of each bin is recorded in build.log.

For every bin we keep the CIDs whose PubChem InChIKey14 is one of the knowledge
table's raw ik14 values, and index their (mass, flat SMILES) pairs.  We then
stream the final tier rows of that bin and look every row up; a hit means the
tier row belongs to that connectivity.  This yields, for each raw ik14:
  min_row  smallest zero-based row in the final mass-sorted tier (-1 if none)
  count    number of tier rows with that connectivity

usage: python build_tier_map.py <natural_products.parquet> <tier_build_dir>
        <cid_ik14.npy> <build.log> <out.npz>
"""
import os
import re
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
    np_p, tier_d, cid_ik_p, build_log, out_p = sys.argv[1:6]
    keys = np.unique(pd.read_parquet(np_p, columns=['ik14']).ik14.values.astype('S14'))
    kh = h14(keys)
    order = np.argsort(kh, kind='stable')
    uh = kh[order]
    keep = np.concatenate([[True], uh[1:] != uh[:-1]])
    uh = uh[keep]
    ukeys = keys[order][keep]
    assert len(uh) == len(ukeys) == len(np.unique(uh))
    log('knowledge keys', len(keys), 'unique hashes', len(uh))

    cnt = np.array([int(l.split()[2]) for l in open(build_log) if l.startswith('bin ')])
    cum = np.concatenate([[0], np.cumsum(cnt)])
    mass = np.load(os.path.join(tier_d, 'pc_mass.npy'), mmap_mode='r')
    off = np.load(os.path.join(tier_d, 'pc_off.npy'), mmap_mode='r')
    buf = np.load(os.path.join(tier_d, 'pc_smiles.npy'), mmap_mode='r')
    assert cum[-1] == len(mass), (cum[-1], len(mass))
    cid_ik = np.load(cid_ik_p, mmap_mode='r')

    min_row = np.full(len(uh), np.iinfo(np.int64).max, np.int64)
    count = np.zeros(len(uh), np.int64)
    files = sorted(f for f in os.listdir(os.path.join(tier_d, 'bins')) if f.endswith('.parquet'))
    assert len(files) == len(cnt), (len(files), len(cnt))
    M64 = (1 << 64) - 1
    for i, f in enumerate(files):
        t0 = time.time()
        d = pd.read_parquet(os.path.join(tier_d, 'bins', f), columns=['cid', 'mass', 'flat'])
        ik = np.asarray(cid_ik[d.cid.values.astype(np.int64)])
        h = h14(ik)
        j = np.searchsorted(uh, h)
        jc = np.minimum(j, len(uh) - 1)
        sel = np.nonzero((uh[jc] == h) & (ik != b''))[0]
        lut = {}
        if len(sel):
            masses = d.mass.values[sel]
            flats = d.flat.values[sel]
            for m, s, ji in zip(masses, flats, jc[sel]):
                lut[(m, hash(s) & M64)] = int(ji)
        del d

        a, b = int(cum[i]), int(cum[i + 1])
        ms = np.asarray(mass[a:b])
        o = np.asarray(off[a:b + 1]).astype(np.int64)
        raw = bytes(buf[o[0]:o[-1]])
        o = o - o[0]
        hit = 0
        for r in range(b - a):
            s = raw[o[r]:o[r + 1]].decode('ascii', 'replace')
            ji = lut.get((ms[r], hash(s) & M64))
            if ji is not None:
                row = a + r
                if row < min_row[ji]:
                    min_row[ji] = row
                count[ji] += 1
                hit += 1
        log('bin', f, 'cand', len(sel), 'final', b - a, 'hits', hit,
            f'{time.time() - t0:.1f}s')

    found = min_row != np.iinfo(np.int64).max
    min_row = np.where(found, min_row, -1).astype(np.int64)
    np.savez(out_p, keys=ukeys.astype('S14'), min_row=min_row, count=count.astype(np.int64))
    log('wrote', out_p, 'matched keys', int(found.sum()), 'count sum', int(count.sum()))


if __name__ == '__main__':
    main()
