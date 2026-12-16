#!/usr/bin/env python
"""Rebuild the CASMI extlib (taeyangg4/casmi26-extlib-gnps-full) from public spectra.

Given the target ext_meta.parquet as the row list, this script joins each row to
a public spectrum (GNPS / MassBank / the MULTIPLEX MGF partitions) and writes
out/ext_mz.npy, out/ext_in.npy, out/ext_meta.parquet in the target row order.

Processing rule (inferred, reproduces the target exactly for all joined
MULTIPLEX and GNPS/MassBank rows):
  1. drop peaks with intensity <= 0
  2. if more than 128 peaks: keep the 128 most intense
     (np.argsort(-intensity)[:128], NumPy default quicksort)
  3. sort peaks by m/z ascending
  4. intensity_out = sqrt(float32(I) / max(float32(I))) in float64,
     cast to float32
  5. m/z_out = float32(m/z); zero-pad both arrays to 128
"""
import argparse
import collections
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_TARGET = ('/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/'
                  'public_backup/datasets/taeyangg4__casmi26-extlib-gnps-full')
DEFAULT_RAW = os.path.join(HERE, 'raw')
DEFAULT_GNPS = ('/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/'
                'external_s3/scigantic-gnps-libraries/gnps_community_spectra.parquet')
DEFAULT_MASSBANK = ('/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/'
                    'external_s3/scigantic-massbank/massbank_open_spectra.parquet')
NPEAK = 128


# --------------------------------------------------------------------------
# peak processing
# --------------------------------------------------------------------------
def process_peaks(mz, it):
    mz = np.asarray(mz, dtype=np.float64)
    it = np.asarray(it, dtype=np.float64)
    pos = it > 0
    mz = mz[pos]
    it = it[pos]
    if it.size > NPEAK:
        sel = np.argsort(-it)[:NPEAK]          # default quicksort, as target
        mz = mz[sel]
        it = it[sel]
    order = np.argsort(mz)                    # m/z ascending
    mz = mz[order]
    it = it[order]
    out_mz = np.zeros(NPEAK, dtype=np.float32)
    out_in = np.zeros(NPEAK, dtype=np.float32)
    if it.size:
        i32 = it.astype(np.float32)
        val = np.sqrt(i32.astype(np.float64) / np.float64(i32.max()))
        out_mz[:it.size] = mz.astype(np.float32)
        out_in[:it.size] = val.astype(np.float32)
    return out_mz, out_in


# --------------------------------------------------------------------------
# metadata normalisation helpers
# --------------------------------------------------------------------------
def adduct_core(x):
    if x is None:
        return ''
    s = str(x).replace('[', '').replace(']', '').strip()
    while s and s[-1] in '+-':
        s = s[:-1]
    return s


class Agree:
    def __init__(self):
        self.d = collections.Counter()

    def add(self, target, source, field, ok):
        self.d[(field, 'n')] += 1
        if ok:
            self.d[(field, 'ok')] += 1


def write_summary(outdir, stats):
    with open(os.path.join(outdir, 'summary.json'), 'w') as f:
        json.dump(stats, f, indent=2)


# --------------------------------------------------------------------------
# main build
# --------------------------------------------------------------------------
def build(target_dir, raw_dir, gnps_path, massbank_path, outdir):
    t_start = time.time()
    os.makedirs(outdir, exist_ok=True)
    meta = pd.read_parquet(os.path.join(target_dir, 'ext_meta.parquet'))
    n = len(meta)
    libs = meta['source_library'].to_numpy()
    sids = meta['source_id'].to_numpy()
    out_mz = np.zeros((n, NPEAK), dtype=np.float32)
    out_in = np.zeros((n, NPEAK), dtype=np.float32)
    joined = np.zeros(n, dtype=bool)
    source_used = np.empty(n, dtype=object)
    source_used[:] = ''
    src_smiles = np.empty(n, dtype=object)
    src_smiles[:] = None

    agree = {
        'multiplex': Agree(),
        'gnps': Agree(),
        'massbank': Agree(),
    }

    is_part = np.char.startswith(libs.astype(str),
                                 'MULTIPLEX-SYNTHESIS-LIBRARY-ALL')

    # ---------------- 1. MULTIPLEX partitions from the raw MGF files ------
    for part in range(1, 7):
        libname = f'MULTIPLEX-SYNTHESIS-LIBRARY-ALL-PARTITION-{part}'
        rows_by_id = collections.defaultdict(list)
        for i in np.nonzero(libs == libname)[0]:
            rows_by_id[sids[i]].append(i)
        if not rows_by_id:
            continue
        fn = os.path.join(raw_dir, f'{libname}.mgf')
        t0 = time.time()
        done = 0
        cur = False
        sid = None
        pmz = []
        pit = []
        mgf_smiles = None
        mgf_name = None
        mgf_pepmass = None
        with open(fn, errors='replace') as f:
            for line in f:
                line = line.rstrip('\n')
                if line == 'BEGIN IONS':
                    cur = True
                    sid = None
                    pmz = []
                    pit = []
                    mgf_smiles = None
                    mgf_name = None
                    mgf_pepmass = None
                elif line == 'END IONS':
                    if cur and sid in rows_by_id:
                        a, b = process_peaks(pmz, pit)
                        for r in rows_by_id[sid]:
                            out_mz[r] = a
                            out_in[r] = b
                            joined[r] = True
                            source_used[r] = 'MGF:' + libname
                            src_smiles[r] = mgf_smiles
                            suffix = mgf_name.rsplit(' ', 1)[-1] \
                                if mgf_name and ' ' in mgf_name else ''
                            ag = agree['multiplex']
                            ag.add(None, None, 'smiles',
                                   mgf_smiles is not None and
                                   str(mgf_smiles) == str(meta['normalized_smiles'].iat[r]))
                            ag.add(None, None, 'adduct',
                                   adduct_core(suffix) ==
                                   adduct_core(meta['adduct'].iat[r]))
                            ag.add(None, None, 'precursor',
                                   mgf_pepmass is not None and
                                   abs(float(mgf_pepmass) -
                                       float(meta['precursor_mz'].iat[r])) <= 1e-3)
                        done += 1
                    cur = False
                elif cur:
                    if line.startswith('SPECTRUMID='):
                        sid = line.split('=', 1)[1]
                    elif line.startswith('SMILES='):
                        mgf_smiles = line.split('=', 1)[1]
                    elif line.startswith('NAME='):
                        mgf_name = line.split('=', 1)[1]
                    elif line.startswith('PEPMASS='):
                        try:
                            mgf_pepmass = float(line.split('=', 1)[1].split()[0])
                        except ValueError:
                            pass
                    elif line and line[0].isdigit():
                        a_, b_ = line.split()
                        pmz.append(float(a_))
                        pit.append(float(b_))
        print(f'  {libname}: {done}/{sum(len(v) for v in rows_by_id.values())} '
              f'rows filled in {time.time()-t0:.1f}s', flush=True)

    # ---------------- 2. GNPS community spectra ---------------------------
    fam = np.array([str(x).split(':')[0] for x in libs])
    # ids still needing a spectrum; MassBank-family rows are left for step 3
    need_gnps = collections.defaultdict(list)
    for i in range(n):
        if joined[i] or fam[i] == 'massbank':
            continue
        need_gnps[str(sids[i])].append(i)

    t0 = time.time()
    pf = pq.ParquetFile(gnps_path)
    got = 0
    for batch in pf.iter_batches(
            batch_size=10000,
            columns=['spectrum_id', 'library', 'mz', 'intensity', 'adduct',
                     'smiles', 'inchikey', 'precursor_mz']):
        d = batch.to_pydict()
        for k, sid in enumerate(d['spectrum_id']):
            rows = need_gnps.get(sid)
            if not rows:
                continue
            libname = d['library'][k]
            # for gnps2 rows require the matching GNPS library
            use = []
            for r in rows:
                sl = str(libs[r])
                if sl.startswith('gnps2:'):
                    if sl.split(':', 1)[1] == libname:
                        use.append(r)
                elif not joined[r]:
                    use.append(r)
            if not use:
                continue
            a, b = process_peaks(d['mz'][k], d['intensity'][k])
            smi = d['smiles'][k]
            add = d['adduct'][k]
            pm = d['precursor_mz'][k]
            ik = d['inchikey'][k]
            for r in use:
                out_mz[r] = a
                out_in[r] = b
                joined[r] = True
                source_used[r] = 'GNPS:' + str(libname)
                src_smiles[r] = smi
                ag = agree['gnps']
                ag.add(None, None, 'smiles',
                       smi is not None and str(smi) == str(meta['normalized_smiles'].iat[r]))
                ag.add(None, None, 'adduct',
                       adduct_core(add) == adduct_core(meta['adduct'].iat[r]))
                ag.add(None, None, 'precursor',
                       pm is not None and np.isfinite(pm) and
                       abs(float(pm) - float(meta['precursor_mz'].iat[r])) <= 1e-3)
                ag.add(None, None, 'inchikey',
                       isinstance(ik, str) and ik[:14] == str(meta['inchikey14'].iat[r]))
            got += 1
    print(f'  GNPS: matched {got} spectra in {time.time()-t0:.1f}s', flush=True)

    # ---------------- 3. MassBank -----------------------------------------
    need_mb = collections.defaultdict(list)
    for i in range(n):
        if joined[i]:
            continue
        need_mb[str(sids[i])].append(i)

    t0 = time.time()
    pf = pq.ParquetFile(massbank_path)
    got = 0
    for batch in pf.iter_batches(
            batch_size=10000,
            columns=['accession', 'mz', 'intensity', 'precursor_type', 'smiles',
                     'inchikey', 'precursor_mz']):
        d = batch.to_pydict()
        for k, sid in enumerate(d['accession']):
            rows = need_mb.get(sid)
            if not rows:
                continue
            a, b = process_peaks(d['mz'][k], d['intensity'][k])
            smi = d['smiles'][k]
            pt = d['precursor_type'][k]
            pm = d['precursor_mz'][k]
            ik = d['inchikey'][k]
            for r in rows:
                out_mz[r] = a
                out_in[r] = b
                joined[r] = True
                source_used[r] = 'MassBank:' + str(sid)
                src_smiles[r] = smi
                ag = agree['massbank']
                ag.add(None, None, 'smiles',
                       smi is not None and str(smi) == str(meta['normalized_smiles'].iat[r]))
                ag.add(None, None, 'adduct',
                       pt is not None and adduct_core(pt) == adduct_core(meta['adduct'].iat[r]))
                ag.add(None, None, 'precursor',
                       pm is not None and np.isfinite(pm) and
                       abs(float(pm) - float(meta['precursor_mz'].iat[r])) <= 1e-3)
                ag.add(None, None, 'inchikey',
                       isinstance(ik, str) and ik[:14] == str(meta['inchikey14'].iat[r]))
            got += 1
    print(f'  MassBank: matched {got} spectra in {time.time()-t0:.1f}s', flush=True)

    # ---------------- 4. write outputs ------------------------------------
    np.save(os.path.join(outdir, 'ext_mz.npy'), out_mz)
    np.save(os.path.join(outdir, 'ext_in.npy'), out_in)
    meta.to_parquet(os.path.join(outdir, 'ext_meta.parquet'), index=False)
    print(f'  wrote outputs to {outdir}', flush=True)

    # ---------------- 5. compare with target ------------------------------
    tmz = np.load(os.path.join(target_dir, 'ext_mz.npy'), mmap_mode='r')
    tin = np.load(os.path.join(target_dir, 'ext_in.npy'), mmap_mode='r')
    status = np.empty(n, dtype=object)
    maxdiff = np.zeros(n, dtype=np.float64)
    for lo in range(0, n, 5000):
        hi = min(lo + 5000, n)
        a = np.asarray(tmz[lo:hi], dtype=np.float64)
        b = np.asarray(out_mz[lo:hi], dtype=np.float64)
        c = np.asarray(tin[lo:hi], dtype=np.float64)
        e = np.asarray(out_in[lo:hi], dtype=np.float64)
        md = np.maximum(np.abs(a - b).max(1), np.abs(c - e).max(1))
        eq = np.all(a == b, axis=1) & np.all(c == e, axis=1)
        maxdiff[lo:hi] = md
        st = np.where(~joined[lo:hi], 'missing',
                      np.where(eq, 'exact',
                               np.where(md < 1e-6, 'close', 'different')))
        status[lo:hi] = st

    # per source_library
    rows = []
    for lib in pd.unique(libs):
        mask = libs == lib
        c = collections.Counter(status[mask])
        rows.append(dict(source_library=lib, rows=int(mask.sum()),
                         joined=int(joined[mask].sum()),
                         missing=c.get('missing', 0), exact=c.get('exact', 0),
                         close=c.get('close', 0),
                         different=c.get('different', 0)))
    per_lib = pd.DataFrame(rows).sort_values('rows', ascending=False)
    per_lib.to_csv(os.path.join(outdir, 'summary_per_library.csv'), index=False)

    # aggregate MULTIPLEX partitions the way BUILD.json does
    build_lib = np.where(is_part, 'MULTIPLEX-SYNTHESIS-LIBRARY-ALL', libs)
    rows = []
    for lib in pd.unique(build_lib):
        mask = build_lib == lib
        c = collections.Counter(status[mask])
        rows.append(dict(library=lib, rows=int(mask.sum()),
                         joined=int(joined[mask].sum()),
                         missing=c.get('missing', 0), exact=c.get('exact', 0),
                         close=c.get('close', 0),
                         different=c.get('different', 0)))
    by_build = pd.DataFrame(rows).sort_values('rows', ascending=False)
    by_build.to_csv(os.path.join(outdir, 'summary_by_build_library.csv'),
                    index=False)

    overall = collections.Counter(status)
    print('\nOverall:', dict(overall), flush=True)
    print(by_build.head(25).to_string(index=False), flush=True)

    # ext_meta comparison (output vs target)
    out_meta = pd.read_parquet(os.path.join(outdir, 'ext_meta.parquet'))
    meta_equal = out_meta.reset_index(drop=True).equals(
        meta.reset_index(drop=True))
    col_equal = {c: bool(out_meta[c].equals(meta[c])) for c in meta.columns}

    # source-metadata agreement for joined rows
    agree_stats = {}
    for k, ag in agree.items():
        d = ag.d
        agree_stats[k] = {
            'compared': int(d[('smiles', 'n')]),
            'smiles_exact': int(d[('smiles', 'ok')]),
            'adduct_match': int(d[('adduct', 'ok')]),
            'precursor_match': int(d[('precursor', 'ok')]),
            'inchikey_compared': int(d[('inchikey', 'n')]),
            'inchikey14_match': int(d[('inchikey', 'ok')]),
        }

    # canonical-SMILES agreement (target normalized_smiles vs source SMILES)
    canon_stats = {}
    try:
        from rdkit import Chem, RDLogger
        RDLogger.DisableLog('rdApp.*')
        _ccache = {}

        def canon(s):
            if not isinstance(s, str) or not s:
                return None
            if s in _ccache:
                return _ccache[s]
            mol = Chem.MolFromSmiles(s)
            v = Chem.MolToSmiles(mol) if mol is not None else None
            _ccache[s] = v
            return v

        accum = collections.defaultdict(collections.Counter)
        for r in np.nonzero(joined)[0]:
            if is_part[r]:
                fam_k = 'multiplex'
            elif str(source_used[r]).startswith('GNPS:'):
                fam_k = 'gnps'
            else:
                fam_k = 'massbank'
            a = accum[fam_k]
            a['n'] += 1
            cs = canon(src_smiles[r])
            ct = canon(meta['normalized_smiles'].iat[r])
            if cs is None or ct is None:
                a['parse_fail'] += 1
            elif cs == ct:
                a['match'] += 1
        for k, a in accum.items():
            canon_stats[k] = {
                'compared': int(a['n']),
                'canonical_match': int(a['match']),
                'parse_fail': int(a['parse_fail']),
            }
    except Exception as e:  # rdkit unavailable
        canon_stats = {'error': repr(e)}

    summary = dict(
        rows=n,
        joined=int(joined.sum()),
        status={k: int(v) for k, v in overall.items()},
        per_library=per_lib.to_dict(orient='records'),
        by_build_library=by_build.to_dict(orient='records'),
        meta_identical_to_target=bool(meta_equal),
        meta_columns_identical=col_equal,
        source_meta_agreement=agree_stats,
        source_meta_agreement_canonical_smiles=canon_stats,
        elapsed_s=round(time.time() - t_start, 1),
        processing_rule=(
            'drop I<=0; top-128 by intensity (np.argsort(-I), quicksort); '
            'sort m/z ascending; out_in=sqrt(float32(I)/max(float32(I))) '
            'in float64 cast float32; m/z float32; zero pad to 128'),
    )
    write_summary(outdir, summary)
    print('\nmeta identical to target:', meta_equal, flush=True)
    for c, v in col_equal.items():
        if not v:
            print('  meta column differs:', c, flush=True)
    print('source metadata agreement:', json.dumps(agree_stats, indent=2),
          flush=True)
    print('canonical SMILES agreement:', json.dumps(canon_stats, indent=2),
          flush=True)
    print(f'done in {time.time()-t_start:.1f}s', flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--target', default=DEFAULT_TARGET)
    ap.add_argument('--raw', default=DEFAULT_RAW)
    ap.add_argument('--gnps', default=DEFAULT_GNPS)
    ap.add_argument('--massbank', default=DEFAULT_MASSBANK)
    ap.add_argument('--out', default=os.path.join(HERE, 'out'))
    args = ap.parse_args()
    build(args.target, args.raw, args.gnps, args.massbank, args.out)


if __name__ == '__main__':
    main()
