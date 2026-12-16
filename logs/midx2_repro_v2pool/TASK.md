# Task (from Claude, CASMI project): rebuild ahmedberatozer/casmi26-v2-pool with the author's public scripts and compare

## Code (read only; copy what you run)
/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/midx2_repro/src/ahmedberatozer__casmi26-training-code/  (MIT; README §3–§4)
  scripts/01_build_train_structs.py, 02_build_coconut.py, 05_build_pool.py (v2-pool), and 02c_build_pubchem.py (PubChem tier, optional step 5 below)
  casmi/ = the src/casmi package. Several scripts set ROOT = 'C:/Users/omen/Desktop/envedaCasmi'; os.chdir(ROOT): in YOUR copies change only that
  line to the working directory, and list every such change in REPORT.md.

## Inputs (read only)
- competition train: /home/ri/Dev/CASMI/data/train.parquet
- COCONUT: the author used the CSV lite export 09-2026 (no longer downloadable). Use the 10-2026 export: the parquet
  /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/external_s3/scigantic-coconut/coconut-10-2026.parquet (convert to the CSV columns 02_build_coconut.py reads),
  or the CSV at /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/midx2_repro/ranktrain/inputs/coconut_csv-10-2026.csv (canonical_smiles, molecular_formula, np_likeness).
- LOTUS if a script needs it: /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/external/lotus/
- PubChem extras (step 5): /home/ri/Dev/CASMI/data/external/pubchem/CID-SMILES.gz, CID-Mass.gz (2026-10-27 downloads)
- Targets to compare with: /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/public_backup/datasets/dmitriigluzdov__casmi26-attributed-v4g-reproduction-assets/casmi26-v2-pool/
  {train_structs.parquet, pool_meta.parquet, pool_fp.npy, fp_bits.npy}; PubChem tier target: .../dmitriigluzdov__casmi26-pubchem-popularity-prior/casmi26-pubchem-tier/
  (an independent rebuild of the tier exists at /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/midx2_repro/pubchem_tier/build/ for reference).

## Do
1. Set up a repository-like working copy in this directory (src/casmi, scripts/, data/ links, work/), run 01 → 02 → 05 exactly as the README says.
2. Compare each produced v2-pool file with the target: row counts, key sets, per-column equality (sorted by key), fp bit equality for shared keys,
   sha256. Explain every difference (COCONUT version, ordering, RDKit, …).
3. (optional, if time allows) run 02c_build_pubchem.py and compare with the published tier (row count, mass array, smiles bytes) and with our rebuild.

## Rules
- Write only inside /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/midx2_repro/v2pool. Never write elsewhere.
- Python: /home/ri/Dev/CASMI/.venv479/bin/python ; prefix every python with `taskset -c 4-7`; ≤ 4 worker processes; RSS < 20 GB.
- No network, no installs, no git, no Kaggle API. Do not start or stop other processes.

## Deliverable
REPORT.md: commands run, edits made (diff), per-file comparison table, explanation of differences.
