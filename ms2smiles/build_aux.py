"""Auxiliary structure-only SFT rows: COCONUT natural products (not in train) as mass + formula -> SMILES.

Gives the decoder a natural-product prior and practice at honouring a formula; the spectral rows are two
thirds drug-like (enveda-180). These structures are absent from train.parquet, so no validation structure
leaks in. Same system prompt and answer format as build_data.py, without a Spectra section.
Usage: python ms2smiles/build_aux.py --n 150000
"""
import argparse, json, sys
import numpy as np, pandas as pd
from pathlib import Path
from multiprocessing import Pool as MPPool
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train_fp import WORK
from build_data import SYSTEM, OUT, formula_text

RDLogger.DisableLog('rdApp.*')


def row(args):
    smi, seed = args
    m = Chem.MolFromSmiles(smi)
    if m is None or m.GetNumHeavyAtoms() < 8:
        return None
    rng = np.random.default_rng(seed)
    target = Chem.MolToSmiles(m, doRandom=True, canonical=False) if rng.random() < 0.8 else Chem.MolToSmiles(m)
    user = (f'Neutral monoisotopic mass: {Descriptors.ExactMolWt(m):.4f} Da.\n'
            f'Molecular formula: {formula_text(rdMolDescriptors.CalcMolFormula(m))}.\nSMILES of the molecule:')
    return json.dumps({'messages': [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': user},
                                    {'role': 'assistant', 'content': target}]})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=150_000)
    args = ap.parse_args()
    smi = pd.read_parquet(WORK / 'coconut_smiles.parquet').smiles.values
    idx = np.random.default_rng(0).choice(len(smi), min(args.n, len(smi)), replace=False)
    with MPPool(20) as mp:
        rows = [r for r in mp.map(row, [(smi[i], int(i)) for i in idx], chunksize=2000) if r]
    with open(OUT / 'aux_coconut.jsonl', 'w') as f:
        f.write('\n'.join(rows) + '\n')
    print(f'{len(rows):,} auxiliary rows -> {OUT / "aux_coconut.jsonl"}')


if __name__ == '__main__':
    main()
