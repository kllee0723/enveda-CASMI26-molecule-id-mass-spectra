"""(12-12 midx2) Rebuild of casmi26-pubchemlite-cc0-candidate-fingerprints (folder of dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets,
used by Engine 2 as a candidate bank) from its source cosmicbe/casmi26-pubchemlite pubchemlite_filtered.csv (CC0; sha256 4a2d111a…,
recorded in the folder's MANIFEST.json). Fingerprint = Engine 2's fp_and_mass on the CSV SMILES as given (Morgan r2 4096 + r3 4096 +
RDKit path 2048 + MACCS, selected by coconut-casmi26-candidates/fp_bits.npy, packed to 867 bytes); keys = CSV inchikey14; rows whose key is in
the COCONUT candidate bank (coconut-casmi26-candidates/coco_meta.pkl, whose sha256 MANIFEST.json records) and RDKit-unparsable SMILES are
left out; rows sorted by (CSV mass, inchikey14).
  python build_pubchemlite_fp.py CSV FP_BITS COCO_META OUT_DIR [--compare ORIG_DIR] [--workers 4]"""
import argparse, json, os, pickle, time
from multiprocessing import Pool
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator
RDLogger.DisableLog('rdApp.*')
G = {}


def _init(bits):
    G['bits'] = np.load(bits)
    G['m2'] = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
    G['m3'] = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=4096)
    G['rk'] = rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=2048, maxPath=6)


def fp(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None: return None
    v = np.concatenate([G['m2'].GetFingerprintAsNumPy(m).astype(np.uint8), G['m3'].GetFingerprintAsNumPy(m).astype(np.uint8),
                        G['rk'].GetFingerprintAsNumPy(m).astype(np.uint8), np.array(MACCSkeys.GenMACCSKeys(m), dtype=np.uint8)])[G['bits']]
    return np.packbits(v)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('csv'); ap.add_argument('fp_bits'); ap.add_argument('coco_meta'); ap.add_argument('out')
    ap.add_argument('--compare'); ap.add_argument('--workers', type=int, default=4); a = ap.parse_args()
    assert rdBase.rdkitVersion == '2026.03.3'; t0 = time.time(); os.makedirs(a.out, exist_ok=True)
    d = pd.read_csv(a.csv, dtype={'smiles': str, 'inchikey14': str})
    n_csv = len(d); coco = set(pickle.load(open(a.coco_meta, 'rb'))['keys']); d = d[~d.inchikey14.isin(coco)]; n_coco = n_csv - len(d)
    d = d.iloc[np.lexsort((d.inchikey14.to_numpy(), d['mass'].to_numpy()))].reset_index(drop=True)   # mass, ties by inchikey14
    with Pool(a.workers, initializer=_init, initargs=(a.fp_bits,)) as p:
        fps = p.map(fp, d.smiles.tolist(), chunksize=2000)
    bad = [i for i, f in enumerate(fps) if f is None]   # RDKit-unparsable SMILES are left out (12 rows of the 12-12 CSV)
    keep = np.array([f is not None for f in fps]); d = d[keep].reset_index(drop=True); fps = [f for f in fps if f is not None]
    np.save(os.path.join(a.out, 'pubchemlite_fp.npy'), np.stack(fps)); np.save(os.path.join(a.out, 'pubchemlite_mass.npy'), d['mass'].to_numpy(np.float64))
    pickle.dump(dict(keys=d.inchikey14.to_numpy(object), smiles=d.smiles.to_numpy(object), nbits=int(np.load(a.fp_bits).shape[0])),
                open(os.path.join(a.out, 'pubchemlite_meta.pkl'), 'wb'), protocol=4)
    res = dict(csv_rows=n_csv, dropped_in_coconut=n_coco, rows=len(d), dropped_unparsable=len(bad), seconds=round(time.time() - t0))
    if a.compare:
        o = a.compare; om = pickle.load(open(os.path.join(o, 'pubchemlite_meta.pkl'), 'rb'))
        res.update(keys_equal=bool(np.array_equal(om['keys'], d.inchikey14.to_numpy(object))),
                   smiles_equal=bool(np.array_equal(om['smiles'], d.smiles.to_numpy(object))),
                   mass_equal=bool(np.array_equal(np.load(os.path.join(o, 'pubchemlite_mass.npy')), d['mass'].to_numpy(np.float64))),
                   fp_equal=bool(np.array_equal(np.load(os.path.join(o, 'pubchemlite_fp.npy'), mmap_mode='r'), np.stack(fps))))
        import hashlib
        res['sha256_equal'] = {f: hashlib.sha256(open(os.path.join(o, f), 'rb').read()).hexdigest() == hashlib.sha256(open(os.path.join(a.out, f), 'rb').read()).hexdigest()
                               for f in ('pubchemlite_fp.npy', 'pubchemlite_mass.npy', 'pubchemlite_meta.pkl')}
    json.dump(res, open(os.path.join(a.out, 'compare.json'), 'w'), indent=1); print(json.dumps(res), flush=True)


if __name__ == '__main__':
    main()
