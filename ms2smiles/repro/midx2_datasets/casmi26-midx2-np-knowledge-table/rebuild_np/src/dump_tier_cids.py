"""Dump the CID of every row of the rebuilt PubChem tier.

The tier generator (ms2smiles/repro/build_pubchem_tier.py) sorts each mass bin
by (mass, cid) after applying pubchem_tier_rule.keep and drop_duplicates('cid').
This repeats that pass and keeps the cid column, so the raw-ik14 join can be
built directly from cid_ik14 instead of matching (mass, flat) strings.

usage: python dump_tier_cids.py <tier_build_dir> <pc_mass.npy> <out_cid.npy>
"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, '/home/ri/Dev/CASMI/ms2smiles/repro')
from pubchem_tier_rule import keep  # noqa: E402


def work(f):
    d = pd.read_parquet(f)
    d = d[[keep(x) for x in d.flat.tolist()]].drop_duplicates('cid')
    d = d.sort_values(['mass', 'cid'], kind='stable')
    return d.cid.to_numpy(np.int64), d.mass.to_numpy(np.float64)


def main():
    tier_d, mass_p, out_p = sys.argv[1:4]
    files = [os.path.join(tier_d, 'bins', f) for f in
             sorted(os.listdir(os.path.join(tier_d, 'bins'))) if f.endswith('.parquet')]
    cids, masses, pos = [], [], 0
    t0 = time.time()
    with Pool(4) as pool:
        for i, (c, m) in enumerate(pool.imap(work, files)):
            cids.append(c); masses.append(m); pos += len(c)
            print(time.strftime('%H:%M:%S'), 'bin', i, pos, f'{time.time() - t0:.0f}s', flush=True)
    cid = np.concatenate(cids); mass = np.concatenate(masses)
    ref = np.asarray(np.load(mass_p, mmap_mode='r'))
    assert len(ref) == len(mass), (len(ref), len(mass))
    assert np.array_equal(ref, mass), 'rebuilt mass array disagrees with pc_mass.npy'
    np.save(out_p, cid)
    print(time.strftime('%H:%M:%S'), 'saved', out_p, len(cid), 'rows; mass array matches pc_mass', flush=True)


if __name__ == '__main__':
    main()
