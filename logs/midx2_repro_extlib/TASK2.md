# Task 2 (from Claude, CASMI project): complete the extlib-gnps-full rebuild from public sources, drop NIST-derived rows

## Context
Read REPORT.md and build_extlib.py in this directory first (task 1, by another agent): 197,415 of 198,581 rows of
taeyangg4/casmi26-extlib-gnps-full were rebuilt bit-exactly from public spectra; the peak rule is known. Remaining:
- 904 rows with no public spectrum in the local mirrors: gnps2:MASSBANK (194), gnps2:BMDMS-NP (103), gnps2:RESPECT (57) and other GNPS
  import libraries; massbank:MassBank:* NC-licensed records (e.g. Chubu_Univ 105, RIKEN 121) absent from the open-licence mirror;
  mona:* (17), msnlib:* (50), massspecgym:* (2); ms2deepscore:* (153);
- 262 ms2deepscore:* rows joined but not exact (247 close, 15 different): their peaks evidently come from the MS2DeepScore training data files.
- 117 gnps2:GNPS-NIST14-MATCHES rows: NIST-derived → must be REMOVED from our version (competition host ruling 750330: NIST and
  derivatives banned), whatever their source.

## Do
1. Fetch the public sources for the missing / non-exact rows (downloads allowed; record URL, size, sha256, date for each):
   - full MassBank-data releases already downloaded in ../massbank/downloads/ (2026.03 and 2026.11 zips) — use them for massbank:* rows;
   - GNPS library JSON/MGF exports for the import libraries (https://external.gnps2.org/gnpslibrary/<LIBRARY>.json or .mgf;
     index https://external.gnps2.org/gnpslibrary.json);
   - MoNA LC-MS/MS export (https://mona.fiehnlab.ucdavis.edu/downloads), MSnLib (Zenodo record 21105617 or the version matching the ids),
     MassSpecGym (Hugging Face roman-bushuiev/MassSpecGym), MS2DeepScore training spectra (Zenodo; find the record whose spectrum ids
     match the target's ms2deepscore source_id values).
2. Join every remaining row by source_id, apply the same peak rule, compare with the target (exact / close / different / missing).
3. Write build_extlib_full.py that produces out_full/ (ext_mz.npy, ext_in.npy, ext_meta.parquet) = all target rows EXCEPT the
   GNPS-NIST14-MATCHES rows (and any other row whose source_library mentions NIST), in target order, with every row's peaks taken from a
   public source by the script (no copying from the target arrays). Rows that still have no public source: list them and leave them OUT.
   Also write out_full/SOURCES.csv (per source file: url, version, sha256, licence) and out_full/row_provenance.parquet (source file + id per row).
4. Final comparison table of out_full vs target (restricted to kept rows).

## Rules
- Write only inside /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/midx2_repro/extlib. Read ../massbank/downloads read-only.
- Python: /home/ri/Dev/CASMI/.venv479/bin/python ; prefix with `taskset -c 10-11`; RSS < 12 GB. No installs, no git push, no Kaggle API.
- Do not start or stop other processes.

## Deliverable
REPORT2.md: sources fetched, per-family results, rows dropped (NIST) and rows still without a public source, rebuild command.
