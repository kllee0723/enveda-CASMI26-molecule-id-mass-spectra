# Task (from Claude, CASMI project): reproduce taeyangg4/casmi26-extlib-gnps-full from public spectra

## Target (read only)
/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/public_backup/datasets/taeyangg4__casmi26-extlib-gnps-full/
  BUILD.json        (198,581 rows; by_library counts; format: "ext_mz/ext_in float32 [N,128], m/z ascending, sqrt(intensity/max), zero padded")
  ext_meta.parquet  (inchikey14, normalized_smiles, adduct, ionization_mode, instrument_type, precursor_mz, source_library, source_id, licence)
  ext_mz.npy, ext_in.npy  (float32 [198581,128])

## Public sources (read only)
- raw/MULTIPLEX-SYNTHESIS-LIBRARY-ALL-PARTITION-{1..6}.mgf   (GNPS, downloaded 12-12; ~98% of the target rows; spectra keyed by SPECTRUMID=CCMSLIB...)
- /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/external_s3/scigantic-gnps-libraries/gnps_community_spectra.parquet  (GNPS libraries, spectrum_id, mz/intensity lists)
  and its libraries/*.mgf
- /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/external_s3/scigantic-massbank/massbank_open_spectra.parquet  (MassBank)
Read the MIRROR.md files next to them first.

## Do
1. Join every target row to its public spectrum by source_id (and library). Report join coverage per source_library (BUILD.json by_library).
2. Infer the exact peak processing that turns a public spectrum into the target ext_mz/ext_in row, using a few hundred joined rows:
   candidates: which peaks are kept (top-128 by intensity? before/after removing peaks above the precursor? de-duplication of equal m/z?),
   intensity = sqrt(I / max I) (max over all peaks or over kept peaks?), m/z ascending, zero padding, float32. Iterate until rows match exactly
   (np.array_equal) for the large majority; record the rule.
3. Write build_extlib.py (in this directory) that, given the target's ext_meta.parquet (the row list) and the public sources, writes
   out/ext_mz.npy, out/ext_in.npy, out/ext_meta.parquet in the same order, then compares with the target: rows exactly equal, rows close
   (max abs diff < 1e-6), rows different, rows missing a public spectrum — overall and per source_library. Also compare ext_meta columns
   (inchikey14 / smiles / adduct / precursor_mz) for joined rows.
4. Run it.

## Rules
- Write only inside /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/midx2_repro/extlib. Never write elsewhere.
- No network, no installs, no git, no Kaggle API. CPU only: prefix python with `taskset -c 10-11`; at most 2 worker processes; keep RSS < 12 GB
  (stream the MGF files; do not load all spectra of all libraries at once).
- Python: /home/ri/Dev/CASMI/.venv479/bin/python
- Do not start/stop other processes.

## Deliverable
REPORT.md: the inferred processing rule, join coverage per library, exact-match / close / different / missing counts overall and per library,
examples of mismatches, and the command to rebuild.
