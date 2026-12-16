"""Generate the final audit report from receipts and independent comparison artifacts."""
import csv,json,resource
from collections import Counter
from pathlib import Path
resource.setrlimit(resource.RLIMIT_AS,(10*1024**3,10*1024**3))
import pyarrow.parquet as pq
from download_sources import ROOT,TARGET

def main():
 receipts=[json.loads(p.read_text()) for p in sorted((ROOT/'logs').glob('*.receipt.json'))]
 cols=list(csv.DictReader((ROOT/'rebuilt/column_comparison.csv').open()))
 summary=json.loads((ROOT/'rebuilt/summary.json').read_text())
 target=pq.read_table(TARGET/'external_delta.parquet').to_pylist(); rebuilt=pq.read_table(ROOT/'rebuilt/external_delta.parquet').to_pylist()
 ids={(r['source'],r['record_id']) for r in rebuilt};tc=Counter(r['source'] for r in target);rc=Counter(r['source'] for r in rebuilt)
 lines=['# External reference spectra reproduction report','',
 '**Status: partial reproduction; not an exact replacement for the three target files.** Source-derived values and peak arrays were reconstructed by target record identifier. Undocumented processing fields remain null or are explicitly identified as inferred below. No target spectrum, chemical value, similarity score, or SID was copied into the rebuilt rows. Target identifiers, ordering, and schemas define the requested reconstruction set; target values are used for comparison and for evaluating general normalization hypotheses.','',
 '## Downloads','',
 'Only exact URLs in `DOWNLOADS.csv` were requested. The explicitly listed MassBank URL uses `codeload.github.com/MassBank`; no unlisted discovery or mirror URLs were used. Python HTTP redirects are allowed only to another exact manifest URL; curl does not follow redirects. GNPS initially returned HTTP 403 to urllib; curl recovered the exports. Receipts preserve those failures and the successful retry. No installs, Kaggle API calls, or pushes were made.','',
 '| File | Result | Actual bytes | Actual SHA-256 | Expected SHA-256 |',
 '|---|---|---:|---|---|']
 for r in receipts:lines.append(f"| {r['file']} | {r['status']} | {r.get('actual_bytes','—')} | {r.get('actual_sha256','unavailable')} | {r['sha256']} |")
 lines+=['',f"Receipts: {len(receipts)}/24. Results: {dict(Counter(r['status'] for r in receipts))}. `logs/*.receipt.json` contain URLs, retrieval times, response information and hashes. GNPS/MoNA mismatches are expected live-export drift, not evidence that individual spectra changed.",'',
 '## Reconstructed and unresolved rules','',
 '- **Selection:** identifier-guided extraction from each downloaded source, not a fresh independent discovery of the original delta. Source parsers never fall back to target values.',
 '- **Licences:** MassBank `LICENSE` is authoritative; retain CC0/CC BY and reject NC/SA/unknown. GNPS is limited to the direct manifest collections and rejects obvious NIST/METLIN/HMDB, suspect and propagated contributions. MoNA defaults to CC BY 4.0, with explicit record exceptions overriding it. These conservative filters are not proof of the unpublished full imported-source classifier. Original attributions are retained.',
 '- **MSnLib:** each NDJSON record is inspected; only explicit MS2 not marked `ALL_MSN_TO_PSEUDO_MS2` passes the stage/type screen. File names do not establish eligibility. `rebuilt/msnlib_audit.json` gives counts before other screens. The reference delta contains zero MSnLib rows; no claim is made that their complete overlap/conflict screening has been reproduced.',
 '- **Chemistry:** RDKit 2026.03.3; parse SMILES (InChI fallback), remove stereochemistry, canonicalize tautomer, use first InChIKey block. No neutralization or largest-fragment selection. Recompute formula, exact mass, formal charge and heavy atoms. Chemistry cache is local and contains computed results.',
 '- **MoNA metadata:** repeated metadata names use the last value; identical duplicate record IDs are collapsed. The export contains 33 duplicated target IDs with byte-equivalent decoded objects. Some target records retain an earlier `MS2-MS4 Composite` label and a later `MS2` label; last-value precedence plus accepting MS2-prefixed composite labels reproduces the historical selection but does not establish that those acquisitions were pure MS2.',
 '- **Peaks:** preserve finite positive peaks, sort by m/z and divide raw intensity by base-peak intensity. Compare lists exactly, including ordering, lengths and every double; no tolerance or rounding is used for equality.',
 '- **Units:** parse a single collision-energy number; `eV` gives eV, percent/NCE gives NCE, and bare numbers or V remain unspecified. Ranges are not converted to a scalar. Instrument/adduct mappings are implemented in the source parsers; residual mismatches are measured, not hidden.',
 '- **Search peaks and hash:** the documented runtime cleaning (512 peaks, 0.001 floor, precursor +2 Da cutoff) does not reproduce the stored `n_search_peaks`. The original search-cleaning implementation and spectrum-hash serialization were not published in the supplied materials. These fields remain unresolved. Runtime-cleaning prose must not be silently treated as the delta-building algorithm.',
 '- **Training:** membership and context are computed using the pinned structure table and streamed competition training metadata. New-to-training structures can still match spectra of different structures; their similarity maxima must not be assumed zero. The exact/near-duplicate thresholds, matching tolerances, spectrum preprocessing, entropy weighting and aggregation are not specified; both similarity fields remain null for every row. The near-duplicate exclusion is therefore **not independently reproduced**, and extraction by target IDs cannot establish it.',
 '- **Quality:** recognized-adduct mass shifts are reconstructed from conventional exact isotope/electron masses and the target diagnostics. `abs(error) <= max(0.02 Da, 50 ppm × neutral mass)` plus charged-input and unrecognized-adduct states is an **inferred** rule, consistent with the original statuses but not uniquely identifiable (0.025 Da also fits the target). It is not claimed as a documented historical threshold.',
 '- **SID links:** enumerate mass-compatible or key-compatible structure rows; verify scorer identity and that the recomputed training-structure mass matches its stored library mass within 1e-5 Da. This check is not against external precursor-derived mass: charged external QEDPUVGSSDPBMD maps to the neutral/zwitterionic training SID. Count verified candidates before reachability filtering; select a pool-reachable candidate, preferring identical library key and then smallest SID. Read-only structure and pool files match both `INTEGRATION.json` SHA-256 pins.','',
 '## Match table','',
 '| Source | Target rows | Rebuilt rows |', '|---|---:|---:|']
 for src in sorted(tc):lines.append(f'| {src} | {tc[src]} | {rc[src]} |')
 lines+=['','All equality counts below use matching identifiers. Missing rows do not count as equal. Null-to-null compares equal; rebuilt null counts show unresolved fields. Byte-level Parquet equality is not claimed.','',
 '| File | Column | Target rows | Rebuilt rows | Equal values | Rebuilt nulls |','|---|---|---:|---:|---:|---:|']
 for c in cols:lines.append(f"| {c['file']} | {c['column']} | {c['target_rows']} | {c['rebuilt_rows']} | {c['equal']} | {c['rebuilt_null']} |")
 missing=list(csv.DictReader((ROOT/'rebuilt/unmatched_rows.csv').open()))
 lines+=['','## Unmatched rows and upstream availability','',f"{len(missing)} target rows are listed in `rebuilt/unmatched_rows.csv`, with source, collection, record identifier and status. An absent ID in a successfully downloaded export establishes absence from that export only; it does not prove global upstream deletion. A failed download is classified as untestable, never as a missing record.",'',f"Parser/filter failures: {json.dumps(summary['errors'])}."]
 if len(missing)<=30:
  lines+=['','| Source | Record ID | Status |','|---|---|---|']+[f"| {r['source']} | {r['record_id']} | {r['status']} |" for r in missing]
 lines+=['','## Rebuild and artifacts','',
 'From this directory, use the required interpreter and CPU affinity:', '', '```bash',
 'taskset -c 8-9 /home/ri/Dev/CASMI/.venv479/bin/python -B download_sources.py',
 'taskset -c 8-9 /home/ri/Dev/CASMI/.venv479/bin/python -B retry_gnps.py',
 'taskset -c 8-9 /home/ri/Dev/CASMI/.venv479/bin/python -B build_kt_spectra.py',
 'taskset -c 8-9 /home/ri/Dev/CASMI/.venv479/bin/python -B audit_msnlib.py',
 'taskset -c 8-9 /home/ri/Dev/CASMI/.venv479/bin/python -B write_report.py', '```','',
 'Downloads are reused only through local receipts. Remove a particular local receipt and its downloaded file to force a new fetch; do not run competing download controllers. All writes are confined to this task directory; targets, pinned assets and training are read-only. Python address space is limited to 10 GiB, below the 12 GB RSS ceiling. Large source JSON is streamed; ZIP entries are read without extraction. No GPU is needed.','',
 '`rebuilt/` contains the three partial Parquets, `column_comparison.csv`, `unmatched_rows.csv`, `summary.json`, and MSnLib counts. `watchdog.py` polls every 60 seconds, logs task controller/worker liveness, CPU, RSS and artifact advancement, avoids duplicate workers, and permits at most three safe restarts. Stalls create `WATCHDOG_NEEDS_ATTENTION`; `logs/TASK_TERMINAL` stops it. These Parquets must not be represented as an exact reproduced pipeline input while the unresolved fields above remain.','']
 (ROOT/'REPORT.md').write_text('\n'.join(lines))
if __name__=='__main__':main()
