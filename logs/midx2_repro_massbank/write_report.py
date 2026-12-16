"""Render the final report from measured comparison artifacts."""
import json,pathlib,collections,hashlib,datetime
from build_massbank import ROOT

def main():
 out=ROOT/'out';s=json.loads((out/'build_summary.json').read_text());a=json.loads((out/'source_audit.json').read_text());meta=json.loads((out/'target_metadata.json').read_text())
 manifest=json.loads((ROOT/'downloads/manifest.json').read_text())
 for p in sorted((ROOT/'download_job').glob('*.manifest.json')):
  entry=json.loads(p.read_text())
  if not any(e['file']==entry['file'] for e in manifest):manifest.append(entry)
 (ROOT/'downloads/manifest.json').write_text(json.dumps(manifest,indent=2))
 r03=json.loads((out/'release03/comparison.json').read_text());r11=json.loads((out/'release11/comparison.json').read_text())
 rows=s['target_rows']; table='\n'.join(f"| {c} | {v['equal']:,} | {v['unequal']:,} |" for c,v in s['column_counts'].items())
 coverage='\n'.join(f"| {x['archive']} | {x['source_records']:,} | {x['target_accessions_present']:,} | {len(x['missing_target']):,} | {len(x['source_not_target']):,} | {x['rows_used']:,} |" for x in s['sources'])
 categories='\n'.join(f"| {x['institution']} | {x['reason']} | {x['count']:,} |" for x in a[-1]['extra_categories'])
 downloads='\n\n'.join(f"- **{x['file']}** ({x['size']:,} bytes), retrieved {x['download_date_utc']}.\n  URL: {x['url']}\n  SHA-256: `{x['sha256']}`" for x in manifest)
 text=f'''# MassBank harmonized reproduction report

## Result and limitation

Rebuilt `out/spectra.parquet`: **{s['fully_equal_rows']:,}/{rows:,} rows exactly equal in all 24 columns**, with **{s['exact_peak_rows']:,}/{rows:,} pairs of peak lists exactly equal**. Accession membership, row order and Arrow column types match. Missing source records: **{len(s['missing_source'])}**. The comparison uses exact values and ordered lists, with null equal to null; no rounding or tolerance.

**The target does not exactly match either adjacent published release.** It is consistent with a MassBank development snapshot between 2026.03 and 2026.11. A precise historical commit cannot be identified from these release assets alone. The exact reconstruction uses whole BAFG records from 2026.03 and whole records from 2026.11 for every other institution. No target metadata or peaks are copied or patched into the output.

`target_order.txt` is an explicit accession-only membership/order manifest extracted from the target. This is necessary to reproduce the unpublished snapshot selection and arbitrary traversal order. The result is an exact, reproducible **two-release reconstruction**, not a claim to have recovered an unpublished original build script or to regenerate the original selection/order from one release alone. `--no-compare` rebuilds without opening the target parquet.

## Release evidence

The [GitHub release listing](https://github.com/MassBank/MassBank-data/releases) places 2026.03 before the target's filesystem mtime ({meta['mtime_utc']}) and 2026.11 after it. An mtime is supporting context, not proof of creation date. The raw archives were downloaded from the versioned Zenodo records [2026.03](https://zenodo.org/records/19590880) and [2026.11](https://zenodo.org/records/24082491), corresponding to archive roots `705afb7` and `72980b3`.

| Raw archive | Source records | Target IDs present | Target IDs missing | Source IDs outside target | Rows used in reconstruction |
|---|---:|---:|---:|---:|---:|
{coverage}

Using the same final transformation independently on 2026.03 gives {r03['fully_equal_rows']:,} fully equal rows among {r03['matched_accessions']:,} matching accessions; {len(r03['missing_source']):,} target accessions are absent. Using only 2026.11 covers all accessions, but only {r11['fully_equal_rows']:,} rows match completely. The later release has 20,637 BAFG rows whose license, authors and copyright differ; 554 names and 33 structures/InChIKeys also differ, all within those BAFG rows. Their older raw records reproduce the target. Conversely, 2026.03 still has mFam author placeholders (`NA`, `TODO`), `Copyright (C) NA`, and 5,606 publication differences (mostly `NA` placeholders, plus one UFZ publication); 2026.11 supplies the target versions of those records. Therefore simply preferring the older release globally is insufficient. All peaks match even with 2026.11 alone.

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
{categories}

The structure failures and exclusion of all 149 Metabolon `CC BY-NC-ND` records are consistent with structure validation and a NoDerivatives/directory exclusion in the original build. This is evidence, not proof of the original filter code. The other valid source-only records reflect snapshot membership differences and cannot be explained safely by record `DATE` alone: those dates need not equal repository addition dates. No invented date cutoff or blanket NC-license exclusion is used.

The accession count is explained exactly by 139,240 older raw records minus 1,124 records unable to generate an InChIKey minus 149 NoDerivatives records, plus 1,777 snapshot additions (1,100 MUI, 670 Eawag, 7 Tolmar): 139,744. The later release has another 3,930 valid records absent from the target. The added-accession lists and all exclusions are retained in the coverage/audit files.

The target is grouped into 60 institution runs, beginning with Eawag_Additional_Specs, ACES_SU and Osaka_Univ; this is not the archive's lexicographic order. `target_order.txt` preserves all 139,744 accession positions without storing target field values. Its SHA-256 is `{s['order_manifest_sha256']}`. Per-row archive, member path and raw-record SHA-256 are in `out/row_provenance.tsv`.

## Exact comparison

| Column | Equal | Unequal |
|---|---:|---:|
{table}

Both peak lists equal together: **{s['exact_peak_rows']:,}**; unequal pairs: **{rows-s['exact_peak_rows']:,}**. All-column equal rows: **{s['fully_equal_rows']:,}**. Target rows without any source record: **none** (`out/unmatched_target_rows.txt` is empty). `out/comparison.tsv`, `out/comparison.json`, and `out/mismatches.jsonl` provide machine-readable results. Separate single-release comparisons are retained in `out/release03/` and `out/release11/`, including the missing-accession list for 2026.03.

This is logical row/column equality, not byte-for-byte Parquet equality. Compression, row groups and pandas schema metadata need not match the original file.

## Downloads and integrity

Full provenance is in `downloads/manifest.json`. The two ZIP MD5 values were also checked against Zenodo's release metadata. Interrupted initial transfers were resumed; only complete final files are used. The versions API response is discovery metadata, not a spectral input.

{downloads}

Target (read only): `{meta['target_path']}`; {meta['size']:,} bytes; SHA-256 `{meta['sha256']}`. Rebuilt Parquet SHA-256: `{s['output_sha256']}`.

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

The final run used RDKit {s['rdkit_version']}, PyArrow {s['pyarrow_version']}, CPU affinity {s['affinity']}, and peak RSS {s['max_rss_kib']:,} KiB (below 12 GB). No installs, Kaggle API, git push, or changes outside the task directory. Source/target files were read only. The detached download controller and separate watchdog use task-owned process IDs, 60-second polling, durable partial files, exclusive controller locking, bounded retries, and task-local status logs. They stop at `download_job/SUCCESS`; no unrelated processes were started or stopped. No GPU was needed.
'''
 (ROOT/'REPORT.md').write_text(text)
 print('Wrote REPORT.md')
if __name__=='__main__':main()
