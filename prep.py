"""Build CV folds, raw peak lists and Morgan fingerprints for the fingerprint model.

Outputs (work/):
  meta.parquet    one row per train spectrum: structure index, fold, metadata
  peaks.npz       top-k peaks per spectrum (indptr, mz, intensity), rows aligned with meta.parquet
  structs.parquet unique structures: inchikey14, smiles, exact mass, formula, fold
  fp.npy          packed Morgan fingerprints (uint8, rows aligned with structs.parquet)

Folds: every structure is assigned to one of N_FOLDS folds, grouped by generic Murcko scaffold.
"""
import numpy as np, pandas as pd, pyarrow.parquet as pq
from pathlib import Path
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.model_selection import GroupKFold

from spectra import top_peaks

RDLogger.DisableLog('rdApp.*')
DATA, WORK = Path('data'), Path('work')
WORK.mkdir(exist_ok=True)

N_FOLDS, FP_BITS, FP_RADIUS = 5, 2048, 2

META = ['ingest_lib', 'inchikey14', 'normalized_smiles', 'instrument_type', 'ionization_mode', 'adduct',
        'precursor_mz', 'collision_energy_ev']


def generic_scaffold(smi):
    m = Chem.MolFromSmiles(smi)
    try:
        return Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(MurckoScaffold.GetScaffoldForMol(m)))
    except Exception:
        return smi


def main():
    pf = pq.ParquetFile(DATA / 'train.parquet')
    metas, ptrs, mzs, its, offset = [], [np.zeros(1, np.int64)], [], [], 0
    for i in range(pf.num_row_groups):
        t = pf.read_row_group(i, columns=META + ['ms2_mzs', 'ms2_normalized_intensities'])
        indptr, mz, it = top_peaks(t['ms2_mzs'], t['ms2_normalized_intensities'], t['precursor_mz'].to_numpy())
        ptrs.append(indptr[1:] + offset); mzs.append(mz); its.append(it)
        offset += len(mz)
        metas.append(t.select(META).to_pandas())
        print(f'row group {i + 1}/{pf.num_row_groups}: {t.num_rows:,} spectra, {len(mz):,} peaks', flush=True)
        del t
    meta = pd.concat(metas, ignore_index=True)
    del metas
    np.savez(WORK / 'peaks.npz', indptr=np.concatenate(ptrs), mz=np.concatenate(mzs), intensity=np.concatenate(its))
    del ptrs, mzs, its
    meta['ce'] = meta.collision_energy_ev.map(lambda a: float(np.mean(a)) if a is not None and len(a) else np.nan)
    meta = meta.drop(columns='collision_energy_ev')

    # unique structures: exact mass, formula, fingerprint
    structs = meta.drop_duplicates('inchikey14')[['inchikey14', 'normalized_smiles']].reset_index(drop=True)
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=FP_RADIUS, fpSize=FP_BITS)
    fps, masses, formulas = np.zeros((len(structs), FP_BITS // 8), np.uint8), np.zeros(len(structs)), []
    for j, smi in enumerate(structs.normalized_smiles):
        m = Chem.MolFromSmiles(smi)
        fps[j] = np.packbits(gen.GetFingerprintAsNumPy(m).astype(bool))
        masses[j] = Descriptors.ExactMolWt(m)
        formulas.append(rdMolDescriptors.CalcMolFormula(m))
    structs['exact_mass'], structs['formula'] = masses, formulas
    print(f'fingerprints: {len(structs):,} structures', flush=True)

    # folds over all structures, grouped by generic Murcko scaffold
    scaffold = structs.normalized_smiles.map(generic_scaffold)
    structs['fold'] = -1
    for k, (_, va) in enumerate(GroupKFold(N_FOLDS).split(structs, groups=scaffold)):
        structs.loc[va, 'fold'] = k
    meta['struct_idx'] = meta.inchikey14.map(pd.Series(np.arange(len(structs)), index=structs.inchikey14)).astype(np.int32)
    meta['fold'] = structs.fold.values[meta.struct_idx]
    print('structures per fold:', structs.fold.value_counts().sort_index().to_dict())
    print('largest scaffold groups:', scaffold.value_counts().head(3).to_dict())

    meta.drop(columns='normalized_smiles').to_parquet(WORK / 'meta.parquet')
    structs.to_parquet(WORK / 'structs.parquet')
    np.save(WORK / 'fp.npy', fps)
    print(f'saved: {len(meta):,} spectra, {offset:,} peaks')


if __name__ == '__main__':
    main()
