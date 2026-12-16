# Task (from Claude, CASMI project): reproduce the external reference spectra of dmitriigluzdov/casmi26-natural-product-knowledge-table

## Target (read only)
/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/public_backup/datasets/dmitriigluzdov__casmi26-natural-product-knowledge-table/external_reference_spectra/
  external_delta.parquet, external_record_quality.parquet, external_scorer_sid_links.parquet  (the 3 files the midx pipeline reads)
  DOWNLOADS.csv (every source file: url, version, retrieved time, bytes, md5, sha256), LICENCES.md (inclusion policy: CC0 / CC BY records only),
  SOURCE_MANIFESTS.json, INTEGRATION.json, external_candidate_additions.parquet, external_structure_coverage.parquet
  and the dataset's README.md / TECHNICAL_NOTES.md one level up. No build script for these files was published.

## Goal
Re-download the listed public sources (MassBank-data 2026.03 tarball, GNPS library JSON exports, MoNA LC-MS/MS export, MSnLib Zenodo 21105617 files),
compare their sha256 with DOWNLOADS.csv (GNPS / MoNA are live exports: record mismatches as expected drift), then reconstruct the 1,384-row
external_delta.parquet (and the two companion files) from them by record identifier, following the documented rules (licence filter,
parsing / unit normalisation, stereo removal + canonical tautomer keys, near-duplicate-of-training exclusion, quality fields).
Write build_kt_spectra.py and compare with the target: rows / identifiers present, per-column equality, peak arrays equality, and a list of
target rows whose source record no longer exists upstream.

## Rules
- Downloads allowed ONLY from the URLs in DOWNLOADS.csv (github.com/MassBank, external.gnps2.org, mona.fiehnlab.ucdavis.edu, zenodo.org). Record sha256.
- Write only inside /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/midx2_repro/kt_spectra. Never write elsewhere.
- Python: /home/ri/Dev/CASMI/.venv479/bin/python ; prefix with `taskset -c 8-9`; RSS < 12 GB. No installs, no git push, no Kaggle API.
- The competition train is at /home/ri/Dev/CASMI/data/train.parquet (read only) if the near-duplicate rule needs it.
- Do not start or stop other processes.

## Deliverable
REPORT.md: downloads (sha256 vs DOWNLOADS.csv), reconstructed rules, match table, unmatched rows, rebuild command.
