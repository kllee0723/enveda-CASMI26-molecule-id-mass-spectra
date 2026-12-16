"""(12-12 midx2) Inputs for retraining FR 3-25 (taeyangg4/casmi26-fr3to25-clean, trainer fr_train_clean_v1.py, public) from public data.
The original trainer reads 4 derived inputs that were never published (structure_keys.parquet, structdb_v1/entries.parquet,
pool_chemistry.json; forum 746430). This script rebuilds equivalents in the trainer's REPO layout:
  ROOT/data/raw/train.parquet                      symlink to the competition train.parquet
  ROOT/data/derived/structure_keys.parquet         one row per train normalized_smiles: inchikey14 (as given), metric_ik14
                                                   (InChIKey first block by RDKit 2026.03.3 = the scorer's identity), n_spectra
  ROOT/data/derived/structdb_v1/entries.parquet    free structure databases (source, smiles, formula, mass, std_ik14), only
                                                   CC0 / CC BY sources: COCONUT 10-2026, LOTUS frozen 2026-04-13, PubChemLite (CC0 candidates of
                                                   the v4g assets), ChEBI rel255 + LIPID MAPS (our rebuild, build_chebi_lmsd.py), NPAtlas (2024-09).
                                                   The original also listed KNApSAcK / NPASS / CMAUP / CMNPD (no clear bulk licence): not used.
                                                   Standardisation as the ChEBI bank: largest organic fragment, uncharged; dummy atoms / isotopes /
                                                   no carbon dropped; std_ik14 = InChIKey first block.
  ROOT/runs/20261104_h54_s2/pool_chem/pool_chemistry.json   {smiles: [key, formula]} of the engine-1 pool (casmi26-v2-pool pool_meta)
  ROOT/runs/20261113_h111_s2_fr2to25/dataset/{fragfeat.py, model.py}   byte copies from the fr3to25 dataset (sha pinned by the trainer)
  ROOT/scripts/fr_train_clean_v1.py                a copy of the trainer whose WHITELIST sha256 values are replaced by those of the
                                                   rebuilt inputs (the only change; diff written to ROOT/trainer_whitelist.diff)
  python build_fr3to25_inputs.py ROOT [--workers 8]"""
import argparse, difflib, hashlib, json, os, pickle, re, shutil, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem.Descriptors import ExactMolWt
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog('rdApp.*')

C = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi'
TRAIN = '/home/ri/Dev/CASMI/data/train.parquet'
FRDS = f'{C}/public_backup/datasets/taeyangg4__casmi26-fr3to25-clean'
V4G = f'{C}/public_backup/datasets/dmitriigluzdov__casmi26-attributed-v4g-reproduction-assets'
SRC = dict(coconut=f'{C}/external_s3/scigantic-coconut/coconut-10-2026.parquet',
           lotus=f'{C}/external/lotus/260413_frozen_metadata.csv.gz',
           pcl=f'{V4G}/casmi26-pubchemlite-cc0-candidate-fingerprints/pubchemlite_meta.pkl',
           chebi=f'{C}/midx2_repro/chebi/build/bio_structures.parquet',
           npatlas=f'{C}/midx2_repro/fr3to25/raw/NPAtlas_download.tsv')
G = {}


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''): h.update(b)
    return h.hexdigest()


def _metric(smi):
    m = Chem.MolFromSmiles(smi)
    try: return Chem.MolToInchiKey(m)[:14] if m is not None else None
    except Exception: return None


def _std(smi):
    if 'lf' not in G:
        G['lf'] = rdMolStandardize.LargestFragmentChooser(preferOrganic=True); G['un'] = rdMolStandardize.Uncharger()
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) and smi else None
    if m is None or any(a.GetAtomicNum() == 0 or a.GetIsotope() for a in m.GetAtoms()): return None
    try: m = G['un'].uncharge(G['lf'].choose(m))
    except Exception: return None
    if not any(a.GetAtomicNum() == 6 for a in m.GetAtoms()): return None
    try:
        ik = Chem.MolToInchiKey(m)
        return (Chem.MolToSmiles(m), CalcMolFormula(m), float(ExactMolWt(m)), ik[:14]) if ik else None
    except Exception: return None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('root'); ap.add_argument('--workers', type=int, default=8); a = ap.parse_args()
    assert rdBase.rdkitVersion == '2026.03.3'
    R = Path(a.root); t0 = time.time(); summ = {}
    (R / 'data/raw').mkdir(parents=True, exist_ok=True); (R / 'data/derived/structdb_v1').mkdir(parents=True, exist_ok=True)
    if not (R / 'data/raw/train.parquet').exists(): os.symlink(TRAIN, R / 'data/raw/train.parquet')
    # 1. structure_keys
    tr = pd.read_parquet(TRAIN, columns=['normalized_smiles', 'inchikey14'])
    sk = tr.groupby('normalized_smiles', sort=True).agg(inchikey14=('inchikey14', 'first'), n_spectra=('inchikey14', 'size')).reset_index()
    with Pool(a.workers) as p: sk['metric_ik14'] = p.map(_metric, sk.normalized_smiles.tolist(), chunksize=2000)
    sk = sk[['normalized_smiles', 'inchikey14', 'metric_ik14', 'n_spectra']]
    sk.to_parquet(R / 'data/derived/structure_keys.parquet', index=False)
    summ['structure_keys'] = dict(rows=len(sk), metric_null=int(sk.metric_ik14.isna().sum()), metric_ne_given=int((sk.metric_ik14 != sk.inchikey14).sum()))
    print('structure_keys', summ['structure_keys'], f'{time.time() - t0:.0f}s', flush=True)
    # 2. structdb_v1
    parts = []
    d = pd.read_parquet(SRC['coconut'], columns=['canonical_smiles']); parts.append(('COCONUT', d.canonical_smiles.tolist()))
    d = pd.read_csv(SRC['lotus'], usecols=['structure_smiles']).drop_duplicates(); parts.append(('LOTUS', d.structure_smiles.tolist()))
    parts.append(('PubChemLite', list(pickle.load(open(SRC['pcl'], 'rb'))['smiles'])))
    d = pd.read_parquet(SRC['chebi']); parts.append(('ChEBI', d.smiles[d.source == 'ChEBI'].tolist())); parts.append(('LIPID MAPS', d.smiles[d.source != 'ChEBI'].tolist()))
    d = pd.read_csv(SRC['npatlas'], sep='\t', usecols=['compound_smiles']); parts.append(('NPAtlas', d.compound_smiles.tolist()))
    rows = []
    with Pool(a.workers) as p:
        for name, smis in parts:
            res = p.map(_std, smis, chunksize=2000); ok = [r for r in res if r is not None]
            rows += [(name,) + r for r in ok]; summ[f'structdb_{name}'] = dict(input=len(smis), ok=len(ok))
            print(name, len(smis), '->', len(ok), f'{time.time() - t0:.0f}s', flush=True)
    sd = pd.DataFrame(rows, columns=['source', 'smiles', 'formula', 'mass', 'std_ik14']).drop_duplicates(['source', 'std_ik14']).reset_index(drop=True)
    sd.to_parquet(R / 'data/derived/structdb_v1/entries.parquet', index=False)
    summ['structdb_rows'] = len(sd); summ['structdb_unique_ik14'] = int(sd.std_ik14.nunique())
    # 3. pool_chemistry
    pm = pd.read_parquet(f'{V4G}/casmi26-v2-pool/pool_meta.parquet', columns=['key', 'smiles', 'formula'])
    pc = {s: [k, f] for s, k, f in zip(pm.smiles, pm.key, pm.formula)}
    pcp = R / 'runs/20261104_h54_s2/pool_chem/pool_chemistry.json'; pcp.parent.mkdir(parents=True, exist_ok=True); json.dump(pc, open(pcp, 'w'))
    summ['pool_chemistry'] = len(pc)
    # 4. fragfeat / model + trainer copy with the new whitelist
    dd = R / 'runs/20261113_h111_s2_fr2to25/dataset'; dd.mkdir(parents=True, exist_ok=True)
    for n in ('fragfeat.py', 'model.py'): shutil.copy2(f'{FRDS}/{n}', dd / n)
    (R / 'scripts').mkdir(exist_ok=True)
    src = open(f'{FRDS}/fr_train_clean_v1.py').read(); new = src
    for var, path in (('TRAIN', R / 'data/raw/train.parquet'), ('SKEYS', R / 'data/derived/structure_keys.parquet'),
                      ('STRUCTDB', R / 'data/derived/structdb_v1/entries.parquet'), ('POOLCHEM', pcp)):
        m = re.search(rf"\n             {var}: '([0-9a-f]{{64}})'|\{{{var}: '([0-9a-f]{{64}})'", new); assert m, var
        old = m.group(1) or m.group(2); assert new.count(old) == 1, var
        new = new.replace(old, sha(path))
    open(R / 'scripts/fr_train_clean_v1.py', 'w').write(new)
    open(R / 'trainer_whitelist.diff', 'w').writelines(difflib.unified_diff(src.splitlines(True), new.splitlines(True), 'original', 'rebuilt'))
    summ['seconds'] = round(time.time() - t0); summ['inputs_sha256'] = {str(p.relative_to(R)): sha(p) for p in
        (R / 'data/derived/structure_keys.parquet', R / 'data/derived/structdb_v1/entries.parquet', pcp)}
    json.dump(summ, open(R / 'inputs_summary.json', 'w'), indent=1); print(json.dumps(summ), flush=True)


if __name__ == '__main__':
    main()
