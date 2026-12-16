"""Published-semantics raw-ik14 -> tier-row map for the rebuilt PubChem tier.

build_annot.py (the published tier annotation generator) assigns pc_cid per
stereo-stripped SMILES string: hash `strip_stereo(smiles)` (remove @ / \\ then
unwrap [C], [CH], [CH2], ... to the element symbol), take the CID with the most
substance records (cid_sid), ties to the smallest CID, among all CIDs carrying
that string, and set pc_ik14 = cid_ik14[that CID].  Every tier row with the
string gets that same key.

The intermediate bins hold cid / mass / flat for every in-range CID, so the
representative can be chosen here.  A stripped string determines the formula
and therefore the mass, so final rows are matched to representatives by the
string hash alone (mass equality is asserted in pass 1).

Chunked/array-only implementation: per bin the representative table is small
(one row per distinct string) and the final rows are processed 2 M at a time,
so peak RSS stays a few GB.

usage: python build_tier_map_rep.py <natural_products.parquet> <tier_build_dir>
        <build.log> <cid_ik14.npy> <cid_sid.npy> <out.npz> [<compare.npz>]
"""
import os
import sys
import time

import numpy as np
import pandas as pd

H_MUL = np.uint64(0x9E3779B97F4A7C15)
BR = r'\[(Cl|Br|B|C|N|O|P|S|F|I)(H\d?)?\]'
FCH = 2_000_000


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def h14(a):
    arr = np.ascontiguousarray(np.asarray(a, 'S14')).view(np.uint8).reshape(-1, 14)
    hi = arr[:, :8].copy().view(np.uint64).ravel()
    lo = np.zeros((len(arr), 8), np.uint8)
    lo[:, :6] = arr[:, 8:]
    return hi * H_MUL + lo.view(np.uint64).ravel()


def strip(s):
    s = s.str.replace(r'[@/\\]', '', regex=True)
    return s.str.replace(BR, lambda m: m.group(1), regex=True)


def hash64(s):
    return pd.util.hash_pandas_object(s, index=False).values.astype(np.uint64)


def first_per(h):
    """Indices of the first occurrence of each value in a sorted array."""
    return np.concatenate([[0], np.nonzero(h[1:] != h[:-1])[0] + 1])


def main():
    np_p, tier_d, build_log, cid_ik_p, cid_sid_p, out_p = sys.argv[1:7]
    keys = np.unique(pd.read_parquet(np_p, columns=['ik14']).ik14.values.astype('S14'))
    kh = h14(keys)
    o = np.argsort(kh, kind='stable'); kh = kh[o]
    keep = first_per(kh)
    uh = kh[keep]; ukeys = keys[o][keep]
    log('knowledge keys', len(keys), 'unique hashes', len(uh))

    cnt = np.array([int(l.split()[2]) for l in open(build_log) if l.startswith('bin ')])
    cum = np.concatenate([[0], np.cumsum(cnt)])
    mass = np.load(os.path.join(tier_d, 'pc_mass.npy'), mmap_mode='r')
    off = np.load(os.path.join(tier_d, 'pc_off.npy'), mmap_mode='r')
    buf = np.load(os.path.join(tier_d, 'pc_smiles.npy'), mmap_mode='r')
    assert cum[-1] == len(mass), (cum[-1], len(mass))
    cid_ik = np.load(cid_ik_p, mmap_mode='r')
    cid_sid = np.load(cid_sid_p, mmap_mode='r')

    min_row = np.full(len(uh), np.iinfo(np.int64).max, np.int64)
    count = np.zeros(len(uh), np.int64)
    files = sorted(f for f in os.listdir(os.path.join(tier_d, 'bins')) if f.endswith('.parquet'))
    assert len(files) == len(cnt)
    order = np.argsort(uh, kind='stable')          # uh already sorted; identity guard
    uh = uh[order]; ukeys = ukeys[order]
    for i, f in enumerate(files):
        t0 = time.time()
        d = pd.read_parquet(os.path.join(tier_d, 'bins', f), columns=['cid', 'mass', 'flat'])
        cids = d.cid.values.astype(np.int64)
        h = hash64(strip(d.flat))
        sid = cid_sid[cids].astype(np.int64)
        so = np.lexsort((cids, -sid, h))            # by h, then -sid, then cid
        hs = h[so]; cs = cids[so]
        fp = first_per(hs)
        rep_h = hs[fp]; rep_cid = cs[fp]; rep_mass = d.mass.values[so[fp]]
        del d, h, so, hs, cs, sid
        rk = np.asarray(cid_ik[rep_cid])
        rh = h14(rk)
        j = np.searchsorted(uh, rh); jc = np.minimum(j, len(uh) - 1)
        ok = (uh[jc] == rh) & (rk != b'')
        rj = jc[ok]; ro = np.nonzero(ok)[0]
        # representative table for this bin, sorted by string hash
        ro = ro[np.argsort(rep_h[ro], kind='stable')]
        bh = rep_h[ro]; bj = rj[np.argsort(rep_h[ro], kind='stable')]
        bm = rep_mass[ro]

        a, b = int(cum[i]), int(cum[i + 1])
        hit = 0
        for s in range(a, b, FCH):
            e = min(b, s + FCH)
            oo = np.asarray(off[s:e + 1]).astype(np.int64)
            raw = bytes(buf[oo[0]:oo[-1]]); oo = oo - oo[0]
            flats = pd.Series([raw[oo[r]:oo[r + 1]].decode('ascii', 'replace') for r in range(e - s)])
            hf = hash64(strip(flats))
            del flats
            jf = np.searchsorted(bh, hf); jfc = np.minimum(jf, len(bh) - 1)
            m = bh[jfc] == hf
            g = np.nonzero(m)[0]
            if len(g):
                rows = s + g.astype(np.int64)
                gj = bj[jfc[g]]
                np.minimum.at(min_row, gj, rows)
                count += np.bincount(gj, minlength=len(uh))
                hit += len(g)
                mm = np.asarray(mass[s:e])[g]
                assert np.allclose(mm, bm[jfc[g]], atol=1e-9), 'mass mismatch for identical string'
        log('bin', f, 'groups', len(rep_h), 'final', b - a, 'hits', hit, f'{time.time() - t0:.1f}s')

    found = min_row != np.iinfo(np.int64).max
    min_row = np.where(found, min_row, -1).astype(np.int64)
    np.savez(out_p, keys=ukeys.astype('S14'), min_row=min_row, count=count.astype(np.int64))
    log('wrote', out_p, 'matched keys', int(found.sum()), 'count sum', int(count.sum()))
    if len(sys.argv) > 7:
        old = np.load(sys.argv[7])
        log('compare', sys.argv[7],
            'keys', bool(np.array_equal(old['keys'], ukeys)),
            'min_row', bool(np.array_equal(old['min_row'], min_row)),
            'count', bool(np.array_equal(old['count'], count)))


if __name__ == '__main__':
    main()
