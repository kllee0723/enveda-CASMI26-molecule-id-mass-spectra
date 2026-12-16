# Task (from Claude, CASMI project): rebuild the annotation arrays of dmitriigluzdov/casmi26-pubchem-popularity-prior that midx2 uses

## Target (read only)
/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/public_backup/datasets/dmitriigluzdov__casmi26-pubchem-popularity-prior/
Files the pipeline actually reads (besides the tier and fingerprint index, already reproduced elsewhere):
  pc_lotus_refs.npy pc_lpmid.npy pc_lsid.npy pc_lsynonyms.npy pc_np.npy pc_src_mask.npy
  pool_lotus_refs.npy pool_lpmid.npy pool_lsid.npy pool_np.npy pool_src_mask.npy pool_popularity.csv
  delta_pc_{lotus_refs,lpmid,lsid,lsynonyms,mass,np,off,smiles,src_mask,src_observed}.npy
  growth_pc_{lotus_refs,lpmid,lsid,lsynonyms,mass,np,off,smiles,src_mask,src_observed}.npy
Its README.md, TECHNICAL_NOTES.md ("How it was built"), GROWTH_README.md, MANIFEST_*.json and scripts/ (build_pop.py, build_annot.py, build_delta.py,
build_sources.py, make_source_groups.py, download_sources.py, …) describe how they were made. pc_* follow the tier rows; pool_* follow
.../dmitriigluzdov__casmi26-attributed-v4g-reproduction-assets/casmi26-v2-pool/pool_meta.parquet (pid order).

## Inputs available (read only)
- Fresh PubChem downloads (2026-12-12; sha256 in raw/SHA256SUMS): raw/{Source-Names, SID-Map.gz, CID-MeSH, CID-Title.gz, CID-SID.gz,
  CID-Synonym-filtered.gz, source_catalogue.json}
- /home/ri/Dev/CASMI/data/external/pubchem/{CID-SMILES.gz, CID-Mass.gz} (2026-10-27)
- CID-PMID.gz no longer exists on the FTP; the CID→PMID table is now https://ftp.ncbi.nlm.nih.gov/pubchem/Literature/cid_literature.tsv.gz (and
  literature_linked_to_cid.tsv.gz). You MAY download from ftp.ncbi.nlm.nih.gov/pubchem/ (record url, size, sha256) — adapt the PMID input, document it.
- LOTUS frozen 2026-04-13: /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/external/lotus/260413_frozen_metadata.csv.gz;
  NPAtlas: /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/midx2_repro/fr3to25/raw/NPAtlas_download.tsv; COCONUT 10-2026:
  /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/external_s3/scigantic-coconut/coconut-10-2026.parquet
- Our tier rebuild (one row per CID, mass-binned parts with cid / mass / flat smiles): /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/midx2_repro/pubchem_tier/build/bins/
  (the published tier row order = sort by mass, see /home/ri/Dev/CASMI/ms2smiles/repro/build_pubchem_tier.py).

## Do
1. Run the published scripts (copies, paths adapted; list every change) on the fresh inputs to rebuild each array above. Where a script uses the
   existing dataset as `--base` (representative CIDs pc_cid.npy / pool_cid.npy), first check that pc_cid / pool_cid themselves can be derived from
   public data (tier rows + CID-SMILES + CID-SID: "most-deposited matched variant"); report the agreement, then use it.
2. Compare every rebuilt array with the target: exact-equal fraction, and for counts the correlation / mean abs diff (PubChem grew between
   2026-09-27 and 2026-12-12, so drift is expected: quantify it, e.g. share of rows whose value changed by > 0.1 in log1p).
3. Write out/ with the rebuilt arrays and REPORT.md.

## Rules
- Write only inside /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/midx2_repro/pubchem_annot. Never write elsewhere.
- Python: /home/ri/Dev/CASMI/.venv479/bin/python ; prefix with `taskset -c 12-19`; ≤ 8 workers; RSS < 24 GB (stream the big gz files).
- No installs, no git, no Kaggle API. Do not start or stop other processes.

## Deliverable
REPORT.md: commands, script changes, per-array comparison table, explanation of differences, and which arrays are reproduced
(exact / within drift) vs not.

## Resume note (12-12 18:45, from Claude)
A previous attempt stopped at the usage limit after the download stage. Its files are in downloads/: CID-InChI-Key.gz, cid_literature.tsv.gz,
literature_linked_to_cid.tsv.gz, each with a .json receipt. Reuse them. Do not download again.
Its controller/watchdog daemons were stopped. Do not start background daemons: run the steps directly, in the foreground.
