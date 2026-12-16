# MassBank harmonized reproduction report

## Result and limitation

Rebuilt `out/spectra.parquet`: **139,744/139,744 rows exactly equal in all 24 columns**, with **139,744/139,744 pairs of peak lists exactly equal**. Accession membership, row order and Arrow column types match. Missing source records: **0**. The comparison uses exact values and ordered lists, with null equal to null; no rounding or tolerance.

**The target does not exactly match either adjacent published release.** It is consistent with a MassBank development snapshot between 2026.03 and 2026.11. A precise historical commit cannot be identified from these release assets alone. The exact reconstruction uses whole BAFG records from 2026.03 and whole records from 2026.11 for every other institution. No target metadata or peaks are copied or patched into the output.

`target_order.txt` is an explicit accession-only membership/order manifest extracted from the target. This is necessary to reproduce the unpublished snapshot selection and arbitrary traversal order. The result is an exact, reproducible **two-release reconstruction**, not a claim to have recovered an unpublished original build script or to regenerate the original selection/order from one release alone. `--no-compare` rebuilds without opening the target parquet.

## Release evidence

The [GitHub release listing](https://github.com/MassBank/MassBank-data/releases) places 2026.03 before the target's filesystem mtime (2026-09-17T12:16:22+00:00) and 2026.11 after it. An mtime is supporting context, not proof of creation date. The raw archives were downloaded from the versioned Zenodo records [2026.03](https://zenodo.org/records/19590880) and [2026.11](https://zenodo.org/records/24082491), corresponding to archive roots `705afb7` and `72980b3`.

| Raw archive | Source records | Target IDs present | Target IDs missing | Source IDs outside target | Rows used in reconstruction |
|---|---:|---:|---:|---:|---:|
| MassBank-data-2026.03.zip | 139,240 | 137,967 | 1,777 | 1,273 | 20,658 |
| MassBank-data-2026.11.zip | 144,947 | 139,744 | 0 | 5,203 | 119,086 |

Using the same final transformation independently on 2026.03 gives 132,361 fully equal rows among 137,967 matching accessions; 1,777 target accessions are absent. Using only 2026.11 covers all accessions, but only 119,107 rows match completely. The later release has 20,637 BAFG rows whose license, authors and copyright differ; 554 names and 33 structures/InChIKeys also differ, all within those BAFG rows. Their older raw records reproduce the target. Conversely, 2026.03 still has mFam author placeholders (`NA`, `TODO`), `Copyright (C) NA`, and 5,606 publication differences (mostly `NA` placeholders, plus one UFZ publication); 2026.11 supplies the target versions of those records. Therefore simply preferring the older release globally is insufficient. All peaks match even with 2026.11 alone.

The 2026.03 JSON and NIST MSP exports each contain 139,006 distinct accessions, missing 2,011 target IDs and including 1,273 IDs outside the target. They are not equivalent to all raw records in the archive. The JSON contains schema.org dataset/chemical descriptions, not full peak records; the MSP supplies relative rather than target raw intensities and omits needed provenance fields. Therefore the build uses raw `.txt` records from the full release archives, including NonCommercial records, rather than the open-only local mirror or MSP/JSON export.

## Transformation reproduced

- Parse UTF-8 MassBank records. Use the first occurrence of each requested field/subfield; strip surrounding whitespace. Missing optional values become null.
- `spectrum_id`: `ACCESSION`; `source`: constant `MassBank`; `source_institution`: record directory name (for example `Agilent`, while its accession prefix is `AGILENT`).
- `name`: first `CH$NAME`; `formula`: `CH$FORMULA`; `exact_mass`: numeric `CH$EXACT_MASS`.
- `smiles`: RDKit `MolFromSmiles(CH$SMILES)` followed by default `MolToSmiles`, retaining stereochemistry. `inchikey`: `MolToInchiKey` of that molecule, **not** a copy of `CH$LINK: INCHIKEY`. This accounts for source/target structure-key inconsistencies without editing structures to fit the supplied key.
- `precursor_mz`: first numeric token in `MS$FOCUSED_ION: PRECURSOR_M/Z`; `adduct`: `MS$FOCUSED_ION: PRECURSOR_TYPE` unchanged. No adduct normalization or precursor inference.
- `ion_mode`, `ms_type`, `collision_energy`, `resolution`: corresponding `AC$MASS_SPECTROMETRY` subfields unchanged. `instrument_type`: `AC$INSTRUMENT_TYPE` unchanged. Collision energy and resolution remain strings, preserving units, ranges and annotations.
- `retention_time_min`: first numeric token of `AC$CHROMATOGRAPHY: RETENTION_TIME`. Despite the column name, **no seconds-to-minutes conversion** is applied. For example `0.58-0.89 min` becomes 0.58 and `Peaks: 69` becomes 69.0. A precursor string `763.60/689.30` becomes 763.6. The parser accepts signed decimal/scientific notation.
- `license`, `authors`, `publication`, `copyright`: first `LICENSE`, `AUTHORS`, `PUBLICATION`, `COPYRIGHT`, respectively. License text is preserved, including versionless CC strings and `dl-de/by-2-0`; NC records are retained.
- `mzs` and `intensities`: first and second numbers of each `PK$PEAK` line, parsed as float64 and retained in source order. The third, relative-intensity number is ignored. No normalization, sorting, binning, merging, thresholding, trimming or rounding. `num_peaks` is the parsed list length.
- `is_casmi_subset`: accession institution starts with `CASMI` (648 target rows: CASMI_2012 and CASMI_2016). All MS types and ion modes present in the target are retained; this is not an MS2-only library.

These rules are empirically sufficient for exact equality on the supplied dataset; behavior on unobserved records cannot establish the unpublished implementation uniquely.

## Selection and excluded records

The exact membership rule in the delivered builder is the frozen accession manifest. `out/source_audit.json` records every source-only accession, its source date, license and structure category. In 2026.11, the 5,203 excluded records divide as follows:

| Institution | Observed category | Count |
|---|---|---:|
| BAFG | additional_valid_record_in_release | 1,264 |
| BS | structure_cannot_generate_InChIKey | 64 |
| Eawag | additional_valid_record_in_release | 1,961 |
| Eawag_Additional_Specs | structure_cannot_generate_InChIKey | 228 |
| Empa_Air_Pollution | additional_valid_record_in_release | 107 |
| Fac_Eng_Univ_Tokyo | structure_cannot_generate_InChIKey | 660 |
| HBM4EU | structure_cannot_generate_InChIKey | 80 |
| IPB_Halle | structure_cannot_generate_InChIKey | 72 |
| MSSJ | additional_valid_record_in_release | 598 |
| MSSJ | structure_cannot_generate_InChIKey | 1 |
| Metabolon | CC BY-NC-ND | 149 |
| UoB | structure_cannot_generate_InChIKey | 19 |

The structure failures and exclusion of all 149 Metabolon `CC BY-NC-ND` records are consistent with structure validation and a NoDerivatives/directory exclusion in the original build. This is evidence, not proof of the original filter code. The other valid source-only records reflect snapshot membership differences and cannot be explained safely by record `DATE` alone: those dates need not equal repository addition dates. No invented date cutoff or blanket NC-license exclusion is used.

The accession count is explained exactly by 139,240 older raw records minus 1,124 records unable to generate an InChIKey minus 149 NoDerivatives records, plus 1,777 snapshot additions (1,100 MUI, 670 Eawag, 7 Tolmar): 139,744. The later release has another 3,930 valid records absent from the target. The added-accession lists and all exclusions are retained in the coverage/audit files.

The target is grouped into 60 institution runs, beginning with Eawag_Additional_Specs, ACES_SU and Osaka_Univ; this is not the archive's lexicographic order. `target_order.txt` preserves all 139,744 accession positions without storing target field values. Its SHA-256 is `8be211a2ba5052b3ab2538b86edabce560de06aecc083d763e83ef905dd6d7bb`. Per-row archive, member path and raw-record SHA-256 are in `out/row_provenance.tsv`.

## Exact comparison

| Column | Equal | Unequal |
|---|---:|---:|
| spectrum_id | 139,744 | 0 |
| source | 139,744 | 0 |
| source_institution | 139,744 | 0 |
| name | 139,744 | 0 |
| smiles | 139,744 | 0 |
| inchikey | 139,744 | 0 |
| formula | 139,744 | 0 |
| exact_mass | 139,744 | 0 |
| precursor_mz | 139,744 | 0 |
| adduct | 139,744 | 0 |
| ion_mode | 139,744 | 0 |
| ms_type | 139,744 | 0 |
| instrument_type | 139,744 | 0 |
| collision_energy | 139,744 | 0 |
| resolution | 139,744 | 0 |
| retention_time_min | 139,744 | 0 |
| num_peaks | 139,744 | 0 |
| mzs | 139,744 | 0 |
| intensities | 139,744 | 0 |
| license | 139,744 | 0 |
| authors | 139,744 | 0 |
| publication | 139,744 | 0 |
| copyright | 139,744 | 0 |
| is_casmi_subset | 139,744 | 0 |

Both peak lists equal together: **139,744**; unequal pairs: **0**. All-column equal rows: **139,744**. Target rows without any source record: **none** (`out/unmatched_target_rows.txt` is empty). `out/comparison.tsv`, `out/comparison.json`, and `out/mismatches.jsonl` provide machine-readable results. Separate single-release comparisons are retained in `out/release03/` and `out/release11/`, including the missing-accession list for 2026.03.

This is logical row/column equality, not byte-for-byte Parquet equality. Compression, row groups and pandas schema metadata need not match the original file.

## Downloads and integrity

Full provenance is in `downloads/manifest.json`. The two ZIP MD5 values were also checked against Zenodo's release metadata. Interrupted initial transfers were resumed; only complete final files are used. The versions API response is discovery metadata, not a spectral input.

- **downloads/MassBank-2026.03.json** (534,488,171 bytes), retrieved 2026-12-11T23:19:48.861431+00:00.
  URL: https://github.com/MassBank/MassBank-data/releases/download/2026.03/MassBank.json
  SHA-256: `104444a8e9b0c04443b8443e89b483f1c3ef9f1647b58fc332f7ae2b1dbf86dd`

- **downloads/MassBank-2026.03.msp** (137,309,196 bytes), retrieved 2026-12-11T23:19:48.912412+00:00.
  URL: https://github.com/MassBank/MassBank-data/releases/download/2026.03/MassBank_NISTformat.msp
  SHA-256: `cf49e1b293f1c8c1b4a645123638826eea70db656bd76e09ea0c47a1a56fc269`

- **downloads/zenodo-versions.json** (101,042 bytes), retrieved 2026-12-11T23:19:48.912548+00:00.
  URL: https://zenodo.org/api/records/24082491/versions
  SHA-256: `79eedf5b8f390f23703723337f50a3305d061d8a49acd9eb16cac867f4784333`

- **downloads/MassBank-data-2026.03.zip** (239,602,156 bytes), retrieved 2026-12-11T23:30:27.736331+00:00.
  URL: https://zenodo.org/api/records/19590880/files/MassBank/MassBank-data-2026.03.zip/content
  SHA-256: `12c6a922929f9bf2484c46586b6101512a415e44680558883b0630c6e47905fb`

- **downloads/MassBank-data-2026.11.zip** (249,795,019 bytes), retrieved 2026-12-11T23:22:05.229440+00:00.
  URL: https://zenodo.org/api/records/24082491/files/MassBank/MassBank-data-2026.11.zip/content
  SHA-256: `4e755a67608d86a5be13ade32da4d388da8c1380ee5f53556777bb8d6639766b`

Target (read only): `/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/public_backup/datasets/samartalwar__massbankharmonized/spectra.parquet`; 43,941,912 bytes; SHA-256 `6ebb46b32ddd344d988c3bdb90e7160d4ce46e6d0b900a1217607aa2234c9477`. Rebuilt Parquet SHA-256: `6bb22c8bde46464dcaeb8e5d351f74d453549ecd0e251ea36770da7309f7c752`.

## Rebuild and verification commands

Run from this task directory with the downloaded archives and accession manifest in place:

```bash
taskset -c 10-11 /home/ri/Dev/CASMI/.venv479/bin/python -B build_massbank.py
```

For an independent build that does not open the target:

```bash
taskset -c 10-11 /home/ri/Dev/CASMI/.venv479/bin/python -B build_massbank.py --no-compare --out out/independent
```

The independent command was also run with `--target out/DOES_NOT_EXIST.parquet`; it succeeded and produced the identical rebuilt Parquet SHA-256. `out/validation.json` records this check, exact comparison assertions, an unchanged target SHA-256, CPU/memory checks, and successful watchdog termination.

Source audit:

```bash
taskset -c 10-11 /home/ri/Dev/CASMI/.venv479/bin/python -B audit_sources.py
```

The final run used RDKit 2026.03.3, PyArrow 26.0.1, CPU affinity [10, 11], and peak RSS 2,241,744 KiB (below 12 GB). No installs, Kaggle API, git push, or changes outside the task directory. Source/target files were read only. The detached download controller and separate watchdog use task-owned process IDs, 60-second polling, durable partial files, exclusive controller locking, bounded retries, and task-local status logs. They stop at `download_job/SUCCESS`; no unrelated processes were started or stopped. No GPU was needed.
