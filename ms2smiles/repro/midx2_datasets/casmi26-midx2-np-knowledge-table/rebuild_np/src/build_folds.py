"""Build folds_structures.parquet (scorer_key, inchikey14) from the competition train.parquet.

build_np.py expects the training structures as columns scorer_key + inchikey14.  The
public folds file has only inchikey14; here every distinct training structure (inchikey)
contributes one row, and scorer_key is computed by the identical procedure used by
build_np._chem: parse SMILES -> stereo-free SMILES -> RDKit TautomerEnumerator
canonicalize -> InChIKey[:14].

usage: python build_folds.py <train.parquet> <out.parquet> [processes]
"""
import os
import sys
import time

for _thread_var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[_thread_var] = '1'
import numpy as np
import pandas as pd


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def _chem(block):
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog('rdApp.*')
    te = rdMolStandardize.TautomerEnumerator()
    out = []
    for s in block:
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if m is None:
            out.append(''); continue
        flat = Chem.MolToSmiles(m, isomericSmiles=False)
        try:
            key = Chem.MolToInchiKey(te.Canonicalize(Chem.MolFromSmiles(flat)))[:14]
        except Exception:
            key = ''
        out.append(key)
    return out


def main():
    train_p, out_p = sys.argv[1:3]
    nw = max(1, min(4, int(sys.argv[3]) if len(sys.argv) > 3 else 4))
    t = pd.read_parquet(train_p, columns=['inchikey', 'inchikey14', 'normalized_smiles'])
    t = t.dropna(subset=['inchikey', 'normalized_smiles']).drop_duplicates('inchikey')
    log('distinct training structures', len(t))
    smi = t.normalized_smiles.tolist()
    blocks = [smi[i:i + 500] for i in range(0, len(smi), 500)]
    import multiprocessing as mp
    with mp.get_context('fork').Pool(nw) as pool:
        res = [r for b in pool.imap(_chem, blocks, chunksize=2) for r in b]
    folds = pd.DataFrame({'scorer_key': res, 'inchikey14': t.inchikey14.values})
    folds = folds.drop_duplicates(['scorer_key', 'inchikey14']).reset_index(drop=True)
    log('folds rows', len(folds), 'empty scorer keys', int((folds.scorer_key == '').sum()))
    log('unique ik14', folds.inchikey14.nunique(), 'unique scorer', folds.scorer_key.nunique())
    folds.to_parquet(out_p, index=False)


if __name__ == '__main__':
    main()
