"""(12-12 midx2) Rebuild of coconut-casmi26-candidates (prvsiyan; folder of dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets, Engine 2's
COCONUT candidate bank: coco_fp.npy / coco_mass.npy / coco_meta.pkl / fp_bits.npy) from public inputs:
  COCONUT CSV (CC0) -> prvsiyan/casmi26-generation-code preparation/build_coconut.py -> db/coconut_clean.parquet (ik14, smiles, formula, mass)
  minus the competition-train structures (train_structs keys; the same rule build_pool.py applies: "coconut fps" = COCONUT not in train),
  6,930-bit packed fingerprint of the SMILES (Engine 2 / build_pool scheme, bits = fp_bits.npy), sorted by (mass, ik14).
The original used the 09-2026 COCONUT CSV (no longer downloadable); this uses 10-2026, so a few keys differ.
  python build_coconut_candidates.py COCONUT_CLEAN TRAIN_STRUCTS FP_BITS OUT_DIR [--compare ORIG_DIR] [--workers 4]"""
import argparse, json, os, pickle, time, hashlib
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
    ap = argparse.ArgumentParser(); ap.add_argument('coconut_clean'); ap.add_argument('train_structs'); ap.add_argument('fp_bits'); ap.add_argument('out')
    ap.add_argument('--compare'); ap.add_argument('--workers', type=int, default=4); a = ap.parse_args()
    assert rdBase.rdkitVersion == '2026.03.3'; t0 = time.time(); os.makedirs(a.out, exist_ok=True)
    c = pd.read_parquet(a.coconut_clean, columns=['ik14', 'smiles', 'mass']).drop_duplicates('ik14')
    tr = set(pd.read_parquet(a.train_structs, columns=['inchikey14']).inchikey14)
    n0 = len(c); c = c[~c.ik14.isin(tr)]
    c = c.iloc[np.lexsort((c.ik14.to_numpy(), c['mass'].to_numpy()))].reset_index(drop=True)
    with Pool(a.workers, initializer=_init, initargs=(a.fp_bits,)) as p:
        fps = p.map(fp, c.smiles.tolist(), chunksize=2000)
    keep = np.array([f is not None for f in fps]); c = c[keep].reset_index(drop=True); fps = [f for f in fps if f is not None]
    F = np.stack(fps)
    np.save(os.path.join(a.out, 'coco_fp.npy'), F); np.save(os.path.join(a.out, 'coco_mass.npy'), c['mass'].to_numpy(np.float64))
    pickle.dump(dict(keys=c.ik14.to_numpy(object), smiles=c.smiles.to_numpy(object), nbits=int(np.load(a.fp_bits).shape[0])),
                open(os.path.join(a.out, 'coco_meta.pkl'), 'wb'), protocol=4)
    res = dict(coconut_clean=n0, in_train_dropped=n0 - int(keep.size), unparsable=int((~keep).sum()), rows=len(c), seconds=round(time.time() - t0))
    if a.compare:
        om = pickle.load(open(os.path.join(a.compare, 'coco_meta.pkl'), 'rb')); ofp = np.load(os.path.join(a.compare, 'coco_fp.npy'), mmap_mode='r')
        oms = np.load(os.path.join(a.compare, 'coco_mass.npy'))
        oi = {k: i for i, k in enumerate(om['keys'])}; ni = {k: i for i, k in enumerate(c.ik14)}; sh = [k for k in oi if k in ni]
        res.update(orig_rows=len(oi), shared=len(sh), only_orig=len(oi) - len(sh), only_rebuilt=len(ni) - len(sh),
                   smiles_equal=float(np.mean([om['smiles'][oi[k]] == c.smiles[ni[k]] for k in sh])),
                   fp_equal=float(np.mean([np.array_equal(ofp[oi[k]], F[ni[k]]) for k in sh])),
                   mass_maxdiff=float(max(abs(oms[oi[k]] - c['mass'][ni[k]]) for k in sh)),
                   fp_bits_sha256_equal=hashlib.sha256(open(a.fp_bits, 'rb').read()).hexdigest() == hashlib.sha256(open(os.path.join(a.compare, 'fp_bits.npy'), 'rb').read()).hexdigest())
    json.dump(res, open(os.path.join(a.out, 'compare.json'), 'w'), indent=1); print(json.dumps(res), flush=True)


if __name__ == '__main__':
    main()
