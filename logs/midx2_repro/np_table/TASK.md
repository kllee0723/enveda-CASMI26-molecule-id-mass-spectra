# Task (from Claude, CASMI project): rebuild the NP table of dmitriigluzdov/casmi26-natural-product-knowledge-table from public sources

## Goal
midx2 reads exactly two files of this dataset that still have to be rebuilt:
  natural_products.parquet (153,964 rows) and candidate_joins.parquet (153,964 rows, aligned one-for-one by ik14).
Rebuild both from public inputs with the published script, compare them with the originals, and write a report.
(The external_reference_spectra files are already done elsewhere; do not touch them.)

## Originals (read only)
K=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/kaggle_input/datasets/dmitriigluzdov/casmi26-natural-product-knowledge-table
  build_np.py (the build script), natural_products.parquet, candidate_joins.parquet, lotus_structure_genus.parquet,
  TECHNICAL_NOTES.md (method; candidate_joins is described around line 29-35), JOIN_NOTES.json, LOTUS_REFRESH.json,
  SUMMARY.json, DESCRIPTOR_METHOD.json, SOURCE_CHECK_20261019.md, CHANGED_FILES.json, MANIFEST_*.json.
Read README.md and TECHNICAL_NOTES.md first.

## Inputs available (read only)
- LOTUS frozen 2026-04-13: /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/external/lotus/260413_frozen_metadata.csv.gz
  (check its md5/sha against LOTUS_REFRESH.json and report)
- NPAtlas v2024_09 TSV: /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/midx2_repro/fr3to25/raw/NPAtlas_download.tsv
  (check sha256 against LOTUS_REFRESH.json npatlas_equivalence and report)
- Candidate pool (pool_meta.parquet, column key): our rebuild
  /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/midx2_repro/v2pool/work/pool_meta.parquet ; the original for comparison:
  /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/kaggle_input/datasets/dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets/casmi26-v2-pool/pool_meta.parquet
  Use the rebuild; report how many in_casmi_pool / pool_row values change if you use the original instead.
- Training structures: the competition file /home/ri/Dev/CASMI/data/train.parquet. build_np.py expects a "folds_structures.parquet"
  with columns scorer_key, inchikey14 (the training structures). Build that input yourself from train.parquet (inchikey14 = first 14 chars of
  the InChIKey; scorer_key = the same tautomer-canonical key as `_chem` in build_np.py) and document it. For reference only, the public folds file
  /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/public_backup/datasets/dmitriigluzdov__casmi26-natural-product-panel-benchmark/casmi26-identity-disjoint-validation-folds/structure_splits.parquet
  has inchikey14 (no scorer_key) — compare key sets.
- PubChem counts (pop_tmp_dir arrays cid_ik14.npy / cid_sid.npy / cid_pmid.npy / cid_patent.npy, indexed by CID):
  - CID-SID.gz already downloaded: /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/midx2_repro/pubchem_annot/raw/CID-SID.gz (read only)
  - You MAY download into this directory's raw/ from https://ftp.ncbi.nlm.nih.gov/pubchem/ only: Compound/Extras/CID-InChI-Key.gz,
    Compound/Extras/CID-Patent.gz, and for PMIDs Literature/cid_literature.tsv.gz (CID-PMID.gz no longer exists; adapt and document).
    Record url, bytes, sha256, UTC time in raw/DOWNLOADS.txt. Stream the gz files; never load them whole.
  - Do NOT use the original natural_products.parquet as the `retained_knowledge` argument: build from fresh counts. PubChem grew since
    2026-09/10, so count drift is expected — quantify it.
- candidate_joins: no script was published. Re-implement it from TECHNICAL_NOTES.md / JOIN_NOTES.json:
  pool_row = scorer_key -> pool_meta.key (zero-based, smallest source row, -1 = none);
  tier_row, tier_match_count = raw ik14 -> mass-sorted PubChem tier rows. Our tier rebuild:
    /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/midx2_repro/pubchem_tier/build/{pc_mass.npy,pc_off.npy,pc_smiles.npy} and per-CID
    parts in build/bins/ (see /home/ri/Dev/CASMI/ms2smiles/repro/build_pubchem_tier.py for the row order; map tier rows to ik14 via CID ->
    CID-InChI-Key, or via RDKit on the flat SMILES if that is what the notes describe — decide from the notes and say which);
  pubchemlite_row, pubchemlite_match_count = raw ik14 -> PubChemLite add-on rows; our rebuild:
    /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/midx2_repro/v4g_sub/pubchemlite/pubchemlite_meta.pkl
  Check your implementation on the ORIGINAL inputs where possible (e.g. original pool_meta -> must reproduce original pool_row exactly).

## Do
1. Copy build_np.py into src/ (keep the original untouched); only path / input adaptations allowed — list every change in CHANGES.txt.
2. Build the inputs above, run build_np.py, then your candidate_joins builder, into out/.
3. Compare with the originals: row count, ik14 set overlap, row order; per column exact-equal fraction (numeric: also mean abs diff /
   correlation); for the PubChem count columns the share of rows whose log1p value changed by > 0.1; flag columns (in_lotus, in_npatlas,
   in_casmi_pool, in_casmi_train) as confusion counts. Same for candidate_joins columns.
4. Write out/REPORT.md: commands, inputs with checksums, changes, comparison tables, explanation of every difference, and a verdict per file
   (exact / within expected drift / not reproduced).

## Rules
- Write only inside /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/midx2_repro/np_table . Never write, move or delete anything elsewhere.
- Python: /home/ri/Dev/CASMI/.venv479/bin/python (RDKit 2026.03.3, required by build_np.py). Prefix every heavy command with
  `taskset -c 20-23`, at most 4 worker processes (pass processes=4 to build_np.py), RSS < 12 GB. Other jobs are running on this machine.
- Long commands: run with nohup, log to logs/, poll the log.
- No installs, no git, no Kaggle API, no GPU. Network only for the three PubChem FTP files above. Do not start or stop other processes.
- If something cannot be reproduced, say so plainly in REPORT.md; do not fill gaps with values copied from the originals.
- Final message: the verdict per file and the main differences.
