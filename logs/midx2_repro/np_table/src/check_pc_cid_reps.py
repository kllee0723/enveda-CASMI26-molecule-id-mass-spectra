"""Validate the published pc_cid rule on a sample of published tier rows.

build_annot.py: one representative CID per stereo-stripped SMILES string = the
CID with the most substance records (cid_sid), ties to the smallest CID.  Every
tier row carrying that string stores that CID in pc_cid.

This samples tier rows, looks the string up in the rebuilt intermediate bins
(which hold cid / mass / flat for the whole in-range CID set), recomputes the
representative with our cid_sid array, and compares with the published pc_cid.

usage: python check_pc_cid_reps.py <orig_tier_dir> <pc_cid.npy> <tier_build_dir>
        <cid_sid.npy> <n_sample>
"""
import os
import sys
import time

import numpy as np
import pandas as pd

BR = r'\[(Cl|Br|B|C|N|O|P|S|F|I)(H\d?)?\]'


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def strip(s):
    s = s.str.replace(r'[@/\\]', '', regex=True)
    return s.str.replace(BR, lambda m: m.group(1), regex=True)


def hash64(s):
    return pd.util.hash_pandas_object(s, index=False).values.astype(np.uint64)


def main():
    tier_d, cid_p, build_d, sid_p, ns = sys.argv[1:6]
    ns = int(ns)
    rng = np.random.default_rng(0)
    mass = np.load(tier_d + '/pc_mass.npy', mmap_mode='r')
    off = np.load(tier_d + '/pc_off.npy', mmap_mode='r')
    buf = np.load(tier_d + '/pc_smiles.npy', mmap_mode='r')
    pc_cid = np.load(cid_p, mmap_mode='r')
    n = len(mass)
    rows = np.sort(rng.choice(n, ns, replace=False))
    o = np.asarray(off[rows]).astype(np.int64)
    o1 = np.asarray(off[rows + 1]).astype(np.int64)
    smis = pd.Series([bytes(buf[o[i]:o1[i]]).decode('ascii', 'replace') for i in range(ns)])
    h = hash64(strip(smis))
    want = np.unique(h)
    log('sample', ns, 'unique strings', len(want))
    cid_sid = np.load(sid_p, mmap_mode='r')
    files = sorted(f for f in os.listdir(build_d + '/bins') if f.endswith('.parquet'))
    parts = []
    for f in files:
        d = pd.read_parquet(build_d + '/bins/' + f, columns=['cid', 'flat'])
        hh = hash64(strip(d.flat))
        j = np.searchsorted(want, hh); jc = np.minimum(j, len(want) - 1)
        m = want[jc] == hh
        if m.any():
            parts.append(pd.DataFrame({'h': hh[m],
                                       'cid': d.cid.values[m].astype(np.int64)}))
        del d
    df = pd.concat(parts, ignore_index=True)
    df['sid'] = cid_sid[df.cid.values].astype(np.int64)
    rep = (df.sort_values(['h', 'sid', 'cid'], ascending=[True, False, True], kind='stable')
             .drop_duplicates('h').set_index('h').cid)
    got = rep.reindex(want)
    # map each sampled row
    pos = np.searchsorted(want, h)
    pred = got.values[pos]
    true = np.asarray(pc_cid[rows])
    ok = pred == true
    log('compared', ns, 'agree', int(ok.sum()), f'{100 * ok.mean():.3f}%',
        'candidates per string median', int(df.groupby('h').size().median()))
    if not ok.all():
        bad = np.nonzero(~ok)[0][:5]
        for i in bad:
            log('  mismatch row', int(rows[i]), 'published', int(true[i]),
                'pred', int(pred[i]), 'smi', smis.iloc[i][:70],
                'nsid_pub', int(cid_sid[true[i]]), 'nsid_pred', int(cid_sid[pred[i]]))
    # also: how many sampled rows have >1 CID in their group
    sz = df.groupby('h').size()
    log('strings with >1 candidate CID', int((sz > 1).sum()), 'of', len(sz))


if __name__ == '__main__':
    main()
