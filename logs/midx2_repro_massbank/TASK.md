# Task (from Claude, CASMI project): reproduce samartalwar/casmi-2026-spectral-library-massbankharmonized from public MassBank data

## Target (read only)
/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/public_backup/datasets/samartalwar__massbankharmonized/spectra.parquet
  139,744 rows; columns spectrum_id (MSBNK-...), source, source_institution, name, smiles, inchikey, formula, exact_mass, precursor_mz,
  adduct, ion_mode, ms_type, instrument_type, collision_energy, resolution, retention_time_min, num_peaks, peaks (mz / intensity lists),
  license, authors, publication, copyright, is_casmi_subset.
It is used by the midx pipeline's APEX external-library stage; no build script was published. We need: which MassBank release it came from,
the exact transformation (field harmonization, peak processing, filters), a build script that regenerates it, and an exact comparison.

## Public source
MassBank-data releases on GitHub: https://github.com/MassBank/MassBank-data/releases (e.g. tag 2026.03; MassBank.json / MassBank_NISTformat.msp
release assets; also doi:10.5281/zenodo.3378723). The full release includes NonCommercial-licensed records (allowed by the competition host's
ruling 750330). A local open-licence-only mirror exists (read only) at
/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/external_s3/scigantic-massbank/ (MIRROR.md, massbank_open_spectra.parquet, 96,949 records)
— useful to start the analysis, but it lacks the NC records, so download the full release.
You MAY download from github.com / zenodo.org (only MassBank-data release assets). Record URL, size, sha256 and date of each download.

## Do
1. Find the release the target matches (accession coverage, record counts, field values). Try the release(s) closest to the target's date.
2. Infer the harmonization: how adduct / ion_mode / instrument_type / collision_energy / etc. are derived from the MassBank record fields,
   which records are kept or dropped, and the peak processing (are peaks unchanged? normalized? filtered?). Iterate on samples until
   rows match exactly.
3. Write build_massbank.py (here) that rebuilds out/spectra.parquet from the release in the target's row order, and compare with the target:
   rows matched by spectrum_id, per column equal / unequal counts, peaks exactly equal (lists), and the list of target rows with no source record.
4. Run it.

## Rules
- Write only inside /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/midx2_repro/massbank. Never write elsewhere.
- Python: /home/ri/Dev/CASMI/.venv479/bin/python ; prefix with `taskset -c 10-11`; RSS < 12 GB. No installs, no git push, no Kaggle API.
- Do not start or stop other processes.

## Deliverable
REPORT.md: release identified (and evidence), the transformation rules, per-column match table, peak match counts, unmatched rows, rebuild command.
