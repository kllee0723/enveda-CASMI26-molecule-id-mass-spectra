"""(12-12 midx2) Rebuild of the PubChem tier (ahmedberatozer/casmi26-pubchem-tier: pc_mass.npy / pc_off.npy / pc_smiles.npy, 105,875,489
mass-sorted structures; no generator published, forum 764288) from PubChem's public-domain FTP extras CID-SMILES.gz + CID-Mass.gz.
Rule inferred from the published arrays (probe of 2000 random rows, 12-12: masses equal CID-Mass monoisotopic exactly; SMILES equal
PubChem SMILES with the stereo characters '@', '/', '\\' deleted; mass windows: every published row is present, extras were
multi-component / charged / other elements -> pubchem_tier_rule.keep):
  flat = SMILES with '@' '/' '\\' removed; keep 150 <= monoisotopic mass <= 1250 and pubchem_tier_rule.keep(flat);
  one row per CID (NOT per distinct flat string: the published tier repeats a flat string once per stereo-isomer CID, 12-12 check);
  sort by mass (ties by CID).
Two passes to bound memory: (1) stream both files, join by CID, write mass-binned parquet parts; (2) per bin (4 processes): rule filter,
sort by (mass, CID), append to the output arrays.
  python build_pubchem_tier.py CID-SMILES.gz CID-Mass.gz OUT_DIR [--compare TIER_DIR] [--bins 64]"""
import argparse, gzip, json, os, sys, time
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.csv as pacsv, pyarrow.compute as pc, pyarrow.parquet as pq

LO, HI = 150.0, 1250.0


def read_tsv(path, names, types):
    ro = pacsv.ReadOptions(column_names=names, block_size=1 << 26)
    po = pacsv.ParseOptions(delimiter='\t', quote_char=False)
    co = pacsv.ConvertOptions(column_types=types)
    return pacsv.open_csv(pa.input_stream(path, compression='gzip'), read_options=ro, parse_options=po, convert_options=co)


def _bin(f):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from pubchem_tier_rule import keep
    d = pq.read_table(f).to_pandas()
    d = d[[keep(x) for x in d.flat.tolist()]].drop_duplicates('cid').sort_values(['mass', 'cid'], kind='stable')
    enc = [x.encode() for x in d.flat.tolist()]
    return d.mass.to_numpy(), np.fromiter((len(x) for x in enc), np.int64, len(enc)), b''.join(enc)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('smiles'); ap.add_argument('mass'); ap.add_argument('out')
    ap.add_argument('--compare'); ap.add_argument('--bins', type=int, default=64); ap.add_argument('--pass2_only', action='store_true'); a = ap.parse_args()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from pubchem_tier_rule import keep as rule_keep
    t0 = time.time(); os.makedirs(a.out, exist_ok=True); W = os.path.join(a.out, 'bins'); os.makedirs(W, exist_ok=True)
    edges = np.linspace(LO, HI, a.bins + 1)
    n_in = n_nomass = n_keep = -1
    if not a.pass2_only:
     # mass table (CID -> monoisotopic) into memory: ~120M x (int64, float64) ~ 2 GB
     mt = read_tsv(a.mass, ['cid', 'formula', 'mono', 'exact'], {'cid': pa.int64(), 'formula': pa.string(), 'mono': pa.float64(), 'exact': pa.float64()})
     cids, monos = [], []
     for b in mt:
         cids.append(b.column('cid').to_numpy()); monos.append(b.column('mono').to_numpy(zero_copy_only=False))
     cid_m = np.concatenate(cids); mono = np.concatenate(monos); del cids, monos
     order = np.argsort(cid_m, kind='stable'); cid_m = cid_m[order]; mono = mono[order]
     print('mass rows', len(cid_m), f'{time.time() - t0:.0f}s', flush=True)
     writers = {}; n_in = n_keep = n_nomass = 0
     st = read_tsv(a.smiles, ['cid', 'smiles'], {'cid': pa.int64(), 'smiles': pa.string()})
     for b in st:
         c = b.column('cid').to_numpy(); s = b.column('smiles'); n_in += len(c)
         i = np.searchsorted(cid_m, c); i[i >= len(cid_m)] = 0; ok = cid_m[i] == c; n_nomass += int((~ok).sum())
         m = np.where(ok, mono[i], np.nan); keep = ok & (m >= LO) & (m <= HI)
         if not keep.any(): continue
         flat = pc.replace_substring_regex(s, pattern=r'[@/\\]', replacement='')
         bi = np.clip(np.searchsorted(edges, m, side='right') - 1, 0, a.bins - 1)
         t = pa.table({'cid': c, 'mass': m, 'flat': flat, 'bin': bi}).filter(pa.array(keep))
         n_keep += t.num_rows
         for k in np.unique(t.column('bin').to_numpy()):
             sub = t.filter(pc.equal(t.column('bin'), int(k))).drop(['bin'])
             if k not in writers: writers[k] = pq.ParquetWriter(os.path.join(W, f'b{k:03d}.parquet'), sub.schema)
             writers[k].write_table(sub)
     for w in writers.values(): w.close()
     print('pass 1', dict(cid_smiles=n_in, no_mass=n_nomass, in_range=n_keep), f'{time.time() - t0:.0f}s', flush=True)
     del cid_m, mono
    # pass 2
    from multiprocessing import Pool
    files = [os.path.join(W, f'b{k:03d}.parquet') for k in range(a.bins) if os.path.exists(os.path.join(W, f'b{k:03d}.parquet'))]
    masses, offs, blobs, pos = [], [np.zeros(1, np.int64)], [], 0
    with Pool(4) as pool:
        for k, (m_, ln, blob) in enumerate(pool.imap(_bin, files)):
            masses.append(m_); offs.append(pos + np.cumsum(ln)); pos += int(ln.sum()); blobs.append(blob)
            print('bin', k, len(m_), f'{time.time() - t0:.0f}s', flush=True)
    mass = np.concatenate(masses); off = np.concatenate(offs)
    np.save(os.path.join(a.out, 'pc_mass.npy'), mass); np.save(os.path.join(a.out, 'pc_off.npy'), off)
    np.save(os.path.join(a.out, 'pc_smiles.npy'), np.frombuffer(b''.join(blobs), np.uint8))
    summ = dict(rows=len(mass), smiles_bytes=pos, cid_smiles=n_in, no_mass=n_nomass, in_range=n_keep, seconds=round(time.time() - t0))
    print('BUILT', json.dumps(summ), flush=True)
    if a.compare:
        om = np.load(os.path.join(a.compare, 'pc_mass.npy'), mmap_mode='r'); oo = np.load(os.path.join(a.compare, 'pc_off.npy'), mmap_mode='r')
        osm = np.load(os.path.join(a.compare, 'pc_smiles.npy'), mmap_mode='r'); nsm = np.load(os.path.join(a.out, 'pc_smiles.npy'), mmap_mode='r')
        cmp = dict(orig_rows=len(om), rebuilt_rows=len(mass), mass_array_equal=bool(len(om) == len(mass) and np.array_equal(om, mass)),
                   smiles_bytes_equal=bool(len(osm) == len(nsm) and np.array_equal(osm, nsm)))
        # set comparison of (mass, smiles) on a 1 % sample of original rows
        rng = np.random.default_rng(0); idx = np.sort(rng.choice(len(om), min(len(om), 200_000), replace=False))
        nset = None
        lo = np.searchsorted(mass, om[idx], side='left'); hi = np.searchsorted(mass, om[idx], side='right'); found = 0
        for j, r in enumerate(idx):
            s = bytes(osm[oo[r]:oo[r + 1]])
            for q in range(lo[j], hi[j]):
                if bytes(nsm[off[q]:off[q + 1]]) == s: found += 1; break
        cmp['sample_rows'] = len(idx); cmp['sample_found_in_rebuilt'] = found
        json.dump(dict(summ, compare=cmp), open(os.path.join(a.out, 'compare.json'), 'w'), indent=1); print('COMPARE', json.dumps(cmp), flush=True)


if __name__ == '__main__':
    main()
