"""Build the per-CID PubChem count arrays consumed by build_np.py.

Outputs in raw/pop_tmp/, indexed by CID (array length 200,000,000):
  cid_ik14.npy    S14     InChIKey connectivity block of the CID ('' = no key)
  cid_sid.npy     uint32  number of CID-SID substance links
  cid_pmid.npy    uint32  number of distinct literature records linked to the CID
  cid_patent.npy  uint32  number of CID-Patent rows

Inputs (streamed, never loaded whole; gz members are read with pandas chunks):
  CID-SID.gz            read-only copy in ../pubchem_annot/raw (pre-existing download)
  CID-InChI-Key.gz      raw/  (Compound/Extras)
  CID-Patent.gz         raw/  (Compound/Extras)
  cid_literature.tsv.gz raw/  (Literature; columns pclid,cid; CID-PMID.gz no longer exists)

usage: python build_cid_arrays.py ik|sid|pmid|patent|all
"""
import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, 'raw')
OUT = os.path.join(RAW, 'pop_tmp')
os.makedirs(OUT, exist_ok=True)
NCID = 200_000_000
CHUNK = 5_000_000

SID_P = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/midx2_repro/pubchem_annot/raw/CID-SID.gz'


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def _count_pairs(path, sep, header, cid_col, val_col, out_name, dedupe=True):
    """Count distinct (cid, value) pair rows per CID."""
    arr = np.zeros(NCID, np.uint32)
    n = 0
    prev = None
    names = ['a', 'b']
    usecols = sorted([cid_col, val_col])
    for ch in pd.read_csv(path, sep=sep, header=header, usecols=usecols, names=names,
                          dtype={'a': np.int64, 'b': np.int64}, chunksize=20_000_000,
                          quoting=3, na_filter=False):
        # names a/b are positional; rename by original column index
        cols = {cid_col: ch['a'] if cid_col == 0 else ch['b'],
                val_col: ch['a'] if val_col == 0 else ch['b']}
        df = pd.DataFrame({'cid': cols[cid_col].values, 'v': cols[val_col].values})
        nskip = int((df.cid.values >= NCID).sum())
        if nskip:
            log(out_name, 'skipped cid>=NCID', nskip)
            df = df[df.cid.values < NCID]
        if dedupe:
            df = df.drop_duplicates()
            if prev is not None and len(df) and df.iloc[0].tolist() == list(prev):
                df = df.iloc[1:]
            if len(df):
                prev = tuple(df.iloc[-1].tolist())
        arr += np.bincount(df.cid.values, minlength=NCID).astype(np.uint32)
        n += len(df)
        log(out_name, 'rows', n)
    np.save(os.path.join(OUT, out_name), arr)
    log(out_name, 'cids with value', int((arr > 0).sum()))


def ik():
    ik = np.zeros(NCID, 'S14')
    n = 0
    for ch in pd.read_csv(os.path.join(RAW, 'CID-InChI-Key.gz'), sep='\t', header=None,
                          usecols=[0, 2], names=['cid', 'ik'], dtype={'cid': np.int64, 'ik': str},
                          chunksize=CHUNK, quoting=3, na_filter=False):
        ik[ch.cid.values] = ch.ik.str.slice(0, 14).values.astype('S14')
        n += len(ch)
        if n % 25_000_000 == 0:
            log('ik rows', n)
    np.save(os.path.join(OUT, 'cid_ik14.npy'), ik)
    log('ik rows total', n, 'cids with key', int((ik != b'').sum()))


def sid():
    _count_pairs(SID_P, '\t', None, 0, 1, 'cid_sid.npy')


def pmid():
    # Literature/cid_literature.tsv.gz: header pclid<TAB>cid (PubChem literature IDs).
    _count_pairs(os.path.join(RAW, 'cid_literature.tsv.gz'), '\t', 0, 1, 0, 'cid_pmid.npy')


def patent():
    arr = np.zeros(NCID, np.uint32)
    n = 0
    for ch in pd.read_csv(os.path.join(RAW, 'CID-Patent.gz'), sep='\t', header=None, usecols=[0],
                          names=['cid'], dtype={'cid': np.int64}, chunksize=50_000_000,
                          quoting=3, na_filter=False):
        arr += np.bincount(ch.cid.values, minlength=NCID).astype(np.uint32)
        n += len(ch)
        log('patent rows', n)
    np.save(os.path.join(OUT, 'cid_patent.npy'), arr)
    log('patent cids with value', int((arr > 0).sum()))


if __name__ == '__main__':
    stages = sys.argv[1:] or ['all']
    fns = dict(ik=ik, sid=sid, pmid=pmid, patent=patent)
    for s in stages:
        if s == 'all':
            for k in ('ik', 'sid', 'pmid', 'patent'):
                log('== stage', k); fns[k]()
        else:
            log('== stage', s); fns[s]()
    log('done')
