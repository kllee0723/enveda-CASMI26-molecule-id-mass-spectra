"""(11-17 user "跑": formula prior from PubChem instead of COCONUT + train) Count molecular formulas over the PubChem tier (105.9M structures,
pubchem_tier__pc_smiles.npy / pc_off.npy, RDKit CalcMolFormula, neutral largest fragment as stored). Output: casmi/pubchem_formula_count.json
(formula -> number of PubChem structures), the same key format as formula_prior.json (Hill: C, H, then alphabetical).
  CASMI venv: python ms2smiles/pc_formula_count.py [workers=16]"""
import json, sys, time
from collections import Counter
from multiprocessing import Pool
import numpy as np
T = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/public_backup/datasets/dmitriigluzdov__casmi26-attributed-v4g-reproduction-assets'
OUT = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/pubchem_formula_count.json'
CH = 500_000


def chunk(a):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors as D
    RDLogger.DisableLog('rdApp.*')
    off = np.load(T + '/pubchem_tier__pc_off.npy', mmap_mode='r'); sm = np.load(T + '/pubchem_tier__pc_smiles.npy', mmap_mode='r')
    b = min(a + CH, len(off) - 1); c = Counter(); lo = int(off[a]); buf = bytes(sm[lo:int(off[b])])
    o = np.asarray(off[a:b + 1], np.int64) - lo
    for i in range(b - a):
        m = Chem.MolFromSmiles(buf[o[i]:o[i + 1]].decode(), sanitize=True)
        if m is not None: c[D.CalcMolFormula(m)] += 1
    return c


def main():
    t0 = time.time(); off = np.load(T + '/pubchem_tier__pc_off.npy', mmap_mode='r'); n = len(off) - 1
    sm = np.load(T + '/pubchem_tier__pc_smiles.npy', mmap_mode='r'); print('structures', n, '| smiles dtype', sm.dtype, sm.shape, flush=True)
    tot = Counter()
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 16) as p:
        for k, c in enumerate(p.imap_unordered(chunk, range(0, n, CH))):
            tot.update(c)
            if k % 20 == 0: print(f'{(k + 1) * CH:,} / {n:,} ({time.time() - t0:.0f}s) formulas {len(tot):,}', flush=True)
    json.dump(tot, open(OUT, 'w')); print(f'done: {sum(tot.values()):,} structures, {len(tot):,} formulas ({time.time() - t0:.0f}s)')


if __name__ == '__main__':
    main()
