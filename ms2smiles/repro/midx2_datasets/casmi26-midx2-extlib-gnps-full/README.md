# casmi26-midx2-extlib-gnps-full — external reference spectra rebuilt from public libraries, NIST-derived rows removed

`casmi26-extlib-gnps-full/{ext_meta.parquet, ext_mz.npy, ext_in.npy, BUILD.json}`: 197,560 reference spectra (146,745 structures) in the format of
taeyangg4/casmi26-extlib-gnps-full (float32 [N,128]; m/z ascending; sqrt(intensity/max); zero padded), used by the CASMI 2026 midx pipeline's
external-library (APEX) stage. Every row's peaks are computed by `rebuild/build_extlib.py` from a public spectrum:
GNPS MULTIPLEX-SYNTHESIS-LIBRARY-ALL partitions 1–6 (external.gnps2.org, 2026-12-12 download, sha256 in `rebuild/raw_SHA256SUMS.txt`),
GNPS community libraries (GNPS direct contributions, CC0) and MassBank records, joined by the original row's source_id.
Peak rule (inferred, bit-exact on all GNPS / MassBank rows): drop zero-intensity peaks, keep the 128 most intense (numpy default sort), sort by
m/z, intensity = sqrt(float32(I) / max). Compared with the original 198,581 rows (`rebuild/REPORT.md`): 197,415 bit-identical.

## Removed relative to the original
- 117 rows of GNPS-NIST14-MATCHES (NIST-derived; the competition host bans NIST and derivatives, ruling 750330).
- 904 rows for which no public source spectrum was found (MoNA / MSnLib / MassSpecGym / some GNPS import and MS2DeepScore rows).
`rebuild/finalize_extlib.py` makes this selection from the rebuild output.

## Licence
Per-record source terms apply (GNPS direct contributions CC0; MassBank record licences; see `licence` column of ext_meta.parquet).
Credit: GNPS / GNPS2 (Wang et al. 2016), MassBank consortium, taeyangg4 (original selection and format).
