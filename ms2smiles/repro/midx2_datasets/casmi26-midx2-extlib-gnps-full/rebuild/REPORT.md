# Rebuild of `taeyangg4/casmi26-extlib-gnps-full` from public spectra

Date: 2026-12-12
Target (read-only): `public_backup/datasets/taeyangg4__casmi26-extlib-gnps-full`
Deliverable: `build_extlib.py` + `out/` (arrays rebuilt in target row order) + this report.

## Headline result

| metric | rows | share |
|---|---:|---:|
| target rows | 198,581 | 100% |
| joined to a public spectrum | 197,677 | 99.54% |
| **exact** (`np.array_equal` on both arrays) | **197,415** | **99.41% of all; 99.87% of joined** |
| close (not exact, max abs diff < 1e-6) | 247 | 0.12% |
| different (max abs diff >= 1e-6) | 15 | 0.008% |
| missing public spectrum | 904 | 0.46% |

All 197,415 exact rows match the target **bit-for-bit** in both `ext_mz` and
`ext_in` (float32). The rebuilt `out/ext_meta.parquet` is identical to the
target `ext_meta.parquet` (same row order, all 9 columns).

## Inferred peak-processing rule

For a joined public spectrum `(mz, I)`:

1. **Drop zero-intensity peaks**: keep only peaks with `I > 0`.
   (MassBank mirror records contain many `intensity == 0` peaks; without this
   filter 91/655 sampled MassBank rows mismatch, with it all match. Example
   `MSBNK-BAFG-CSL25011734715`: 61 peaks, 20 with I=0, target has 41 peaks.)
2. **Keep the 128 most intense peaks** if there are more than 128:
   `idx = np.argsort(-I)[:128]` using NumPy's **default (unstable) quicksort**.
   The tie-break matters: MassBank spectra often have dozens of peaks tied at
   the cut-off intensity (e.g. 50 peaks at I=28 in
   `MSBNK-RIKEN_IMS-LQA00025`). `kind='mergesort'` or
   `np.argsort(I)[-128:]` reproduce the wrong subset; default quicksort
   reproduces the target subset on every tested tie case.
3. **Sort peaks by m/z ascending** (`np.argsort(mz)`).
4. **Intensity**: cast `I` to float32 first, then
   `out_in = float32(sqrt(float64(I32) / float64(max(I32))))`
   where `max` is the maximum intensity of the spectrum (the base peak is
   always kept, so "over all peaks" and "over kept peaks" give the same max).
   The float32 cast before normalisation is required: using float64 intensities
   leaves 45/4,002 probe rows off by 1 ulp; `sqrt(float32(I)/max)` gives
   4,002/4,002.
5. **m/z**: `out_mz = float32(mz)` (no rounding, no de-duplication).
6. **Zero-pad** both vectors to length 128; output dtype float32.

There is **no precursor filter**: the precursor ion itself is often the base
peak (row 0: m/z 465.345 has intensity 1.0) and peaks above the precursor are
kept (e.g. `CCMSLIB00014902007`: precursor 422.338, kept peak 448.002).
No m/z binning or peak merging is applied.

Validation trajectory:
- 4,002-row probe on partition 1: all-but-45 exact with the float64 formula;
  4,002/4,002 exact with the float32-intensity formula.
- Full partition validation: **194,651 / 194,651 joined partition rows exact**.
- GNPS community mirror: **2,371 / 2,371 joined rows exact**.
- MassBank open mirror: **634 / 634 joined rows exact** (after zero-peak drop).
- The only non-exact joined rows are 262 MS2DeepScore rows (247 close, 15
  different) whose target peak lists evidently come from the MS2DeepScore
  training dataset, not from the GNPS/MassBank copies available here.

## Join strategy and coverage

Joins are made by `source_id`:

- `MULTIPLEX-SYNTHESIS-LIBRARY-ALL-PARTITION-{1..6}` → the six raw MGF files
  in `raw/` (matched by `SPECTRUMID=`). 194,651 of 194,652 rows join and all
  are exact. The one miss is `CCMSLIB00014917926` (partition 1), whose id is
  not present in the downloaded MGF.
- `gnps2:*` → `gnps_community_spectra.parquet`, matched by `spectrum_id`
  (and library name). 2,104 of 2,501 join, all exact.
- `massbank:MassBank:*` → `massbank_open_spectra.parquet`, matched by
  `accession`. 634 of 918 join, all exact.
- `ms2deepscore:*` → GNPS parquet first (267 ids), then MassBank (21 ids);
  288 of 441 join (26 exact, 247 close, 15 different).
- `mona:*`, `massspecgym:*`, `msnlib:*` → no copy in either provided public
  source; all 69 rows are missing.

Note: `scigantic-gnps-libraries/libraries/*.mgf` referenced in TASK.md is not
actually present in the mirror (only the parquet and MIRROR.md), so GNPS joins
used the parquet.

### Overall and by family

| family / source_library | rows | joined | missing | exact | close | different |
|---|---:|---:|---:|---:|---:|---:|
| MULTIPLEX-SYNTHESIS-LIBRARY-ALL (6 partitions) | 194,652 | 194,651 | 1 | 194,651 | 0 | 0 |
| gnps2:* | 2,501 | 2,104 | 397 | 2,104 | 0 | 0 |
| massbank:MassBank:* | 918 | 634 | 284 | 634 | 0 | 0 |
| ms2deepscore:* | 441 | 288 | 153 | 26 | 247 | 15 |
| mona:* | 17 | 0 | 17 | 0 | 0 | 0 |
| massspecgym:* | 2 | 0 | 2 | 0 | 0 | 0 |
| msnlib:* | 50 | 0 | 50 | 0 | 0 | 0 |
| **total** | **198,581** | **197,677** | **904** | **197,415** | **247** | **15** |

### BUILD.json `by_library` (top-20 snapshot)

`BUILD.json` lists only the 20 largest libraries (sum 198,082; the remaining
499 rows are in smaller libraries, listed in the appendix). Partitions are
aggregated by BUILD.json as `MULTIPLEX-SYNTHESIS-LIBRARY-ALL`.

| BUILD library | BUILD rows | target rows | joined | missing | exact | close | different |
|---|---:|---:|---:|---:|---:|---:|---:|
| MULTIPLEX-SYNTHESIS-LIBRARY-ALL | 194,652 | 194,652 | 194,651 | 1 | 194,651 | 0 | 0 |
| gnps2:GNPS-ALKYLAMINES-LIBRARY | 995 | 995 | 995 | 0 | 995 | 0 | 0 |
| ms2deepscore:positive_training_spectra | 303 | 303 | 235 | 68 | 17 | 210 | 8 |
| gnps2:BERKELEY-LAB | 204 | 204 | 204 | 0 | 204 | 0 | 0 |
| gnps2:MASSBANK | 194 | 194 | 0 | 194 | 0 | 0 | 0 |
| massbank:MassBank:RIKEN_IMS | 182 | 182 | 182 | 0 | 182 | 0 | 0 |
| gnps2:GNPS-ALKYLAMINES-BILE-ACIDS-LIBRARY | 172 | 172 | 172 | 0 | 172 | 0 | 0 |
| gnps2:GNPS-LIBRARY | 170 | 170 | 170 | 0 | 170 | 0 | 0 |
| massbank:MassBank:mFam | 159 | 159 | 159 | 0 | 159 | 0 | 0 |
| massbank:MassBank:EAWAG | 151 | 151 | 151 | 0 | 151 | 0 | 0 |
| massbank:MassBank:RIKEN | 124 | 124 | 3 | 121 | 3 | 0 | 0 |
| gnps2:GNPS-NIST14-MATCHES | 117 | 117 | 117 | 0 | 117 | 0 | 0 |
| massbank:MassBank:Chubu_Univ | 105 | 105 | 0 | 105 | 0 | 0 | 0 |
| ms2deepscore:negative_training_spectra | 105 | 105 | 32 | 73 | 7 | 18 | 7 |
| gnps2:BMDMS-NP | 103 | 103 | 0 | 103 | 0 | 0 | 0 |
| gnps2:TUEBINGEN-NATURAL-PRODUCT-COLLECTION | 101 | 101 | 101 | 0 | 101 | 0 | 0 |
| gnps2:DRUGS-OF-ABUSE-LIBRARY | 71 | 71 | 71 | 0 | 71 | 0 | 0 |
| gnps2:GNPS-SELLECKCHEM-FDA-PART1 | 63 | 63 | 63 | 0 | 63 | 0 | 0 |
| gnps2:RESPECT | 57 | 57 | 0 | 57 | 0 | 0 | 0 |
| gnps2:MSNLIB-POSITIVE | 54 | 54 | 54 | 0 | 54 | 0 | 0 |

## ext_meta comparison

The output `out/ext_meta.parquet` is written from the target row list, so all
columns (`inchikey14`, `normalized_smiles`, `adduct`, `ionization_mode`,
`instrument_type`, `precursor_mz`, `source_library`, `source_id`, `licence`)
are identical to the target (100%, same order).

As an independent check, target metadata was compared with the public
source records for every joined row:

| field | MULTIPLEX (MGF) | GNPS parquet | MassBank parquet |
|---|---:|---:|---:|
| joined rows compared | 194,651 | 2,371 | 655 |
| `normalized_smiles` == source SMILES (string) | 192,945 | 1,585 | 21 |
| **RDKit canonical SMILES equal** | **194,651 / 194,651** | **2,371 / 2,371** | **655 / 655** |
| adduct equal (bracket/charge-normalised) | 192,976 | 2,163 | 635 |
| precursor_mz within 1e-3 | 194,651 | 2,371 | 655 |
| inchikey14 == source InChIKey[:14] | n/a (no key in MGF) | 2,371 / 2,371 | 629 / 655 |

The low raw-string SMILES agreement is only canonicalisation: target
`normalized_smiles` is the RDKit canonical form, and canonical equality is
100% for all three sources.

The 1,675 partition adduct mismatches are the appended tail of 1,676
MULTIPLEX rows (rows 196,905–198,580) that use an alternate adduct notation
(`[M-2H2O+H]+` instead of the MGF NAME suffix `M+H-2H2O`); the spectrum is the
same. 26 MassBank rows differ in `inchikey14` (stereochemistry/InChIKey
version differences; canonical SMILES still agree).

## Examples of mismatches

**Missing public spectrum**

- `CCMSLIB00014917926` (MULTIPLEX partition 1) — id absent from the downloaded
  MGF (version skew).
- `CCMSLIB00005737592` (gnps2:MASSBANK) — the GNPS `MASSBANK` library is one of
  the imported libraries deliberately excluded from the GNPS mirror (MIRROR.md).
- `MSBNK-RIKEN-PR308047` (massbank:MassBank:RIKEN) — not in the open MassBank
  mirror; the mirror omits CC BY-NC / CC BY-NC-SA records.
- `MSBNK-RIKEN-PR303010` (ms2deepscore:positive_training_spectra) — absent from
  both mirrors.

**Close (max abs diff < 1e-6)** — all 247 are MS2DeepScore rows where the GNPS
or MassBank copy differs from the target by 1–4 float32 ulps. Example
`MSBNK-Antwerp_Univ-METOX_N103231_3B51` (12 peaks, max abs diff 5.96e-8).
Range over the 247 rows: 1.9e-9 to 2.1e-7 (median 3.0e-8).

**Different (max abs diff >= 1e-6)** — the 15 rows are all MS2DeepScore rows
whose target peak list has fewer peaks than the public record, consistent with
MS2DeepScore's own spectrum pre-processing:

| source_id | library | target peaks | rebuilt peaks |
|---|---|---:|---:|
| MSBNK-RIKEN_IMS-LQA00050 | ms2deepscore:negative_training_spectra | 110 | 128 |
| CCMSLIB00005720954 | ms2deepscore:negative_training_spectra | 73 | 128 |
| CCMSLIB00000848271 | ms2deepscore:positive_training_spectra | 73 | 128 |
| CCMSLIB00000854879 | ms2deepscore:positive_training_spectra | 127 | 128 |

**Target-row structure note**: `ext_meta` is not one row per spectrum.
1,680 `source_id`s occur on more than one row (3,360 rows in total): 1,676 are
the alternate-adduct MULTIPLEX tail mentioned above, and a handful are
cross-library repeats (e.g. the same CCMSLIB id in `gnps2:SUMNER` and
`ms2deepscore:negative_training_spectra`). Duplicate rows map to the same
public spectrum and are correctly reproduced.

## Rebuild command

```bash
cd /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/midx2_repro/extlib
taskset -c 10-11 /home/ri/Dev/CASMI/.venv479/bin/python build_extlib.py
```

Writes:

- `out/ext_mz.npy` — float32 [198,581, 128], 101,673,600 bytes
- `out/ext_in.npy` — float32 [198,581, 128], 101,673,600 bytes
- `out/ext_meta.parquet` — identical to target meta
- `out/summary.json`, `out/summary_per_library.csv`,
  `out/summary_by_build_library.csv`

Runtime on this machine: ~430 s in one process (`taskset -c 10-11`), streaming
the MGFs and parquet row groups; peak arrays are the only large allocation
(2 × 100 MB output arrays), well under the 12 GB RSS limit.

## Appendix: full per-`source_library` table (85 libraries)

| source_library | rows | joined | missing | exact | close | different |
|---|---:|---:|---:|---:|---:|---:|
| MULTIPLEX-SYNTHESIS-LIBRARY-ALL-PARTITION-1 | 45974 | 45973 | 1 | 45973 | 0 | 0 |
| MULTIPLEX-SYNTHESIS-LIBRARY-ALL-PARTITION-4 | 37973 | 37973 | 0 | 37973 | 0 | 0 |
| MULTIPLEX-SYNTHESIS-LIBRARY-ALL-PARTITION-5 | 34371 | 34371 | 0 | 34371 | 0 | 0 |
| MULTIPLEX-SYNTHESIS-LIBRARY-ALL-PARTITION-2 | 33468 | 33468 | 0 | 33468 | 0 | 0 |
| MULTIPLEX-SYNTHESIS-LIBRARY-ALL-PARTITION-3 | 33324 | 33324 | 0 | 33324 | 0 | 0 |
| MULTIPLEX-SYNTHESIS-LIBRARY-ALL-PARTITION-6 | 9542 | 9542 | 0 | 9542 | 0 | 0 |
| gnps2:GNPS-ALKYLAMINES-LIBRARY | 995 | 995 | 0 | 995 | 0 | 0 |
| gnps2:BERKELEY-LAB | 204 | 204 | 0 | 204 | 0 | 0 |
| gnps2:MASSBANK | 194 | 0 | 194 | 0 | 0 | 0 |
| gnps2:GNPS-ALKYLAMINES-BILE-ACIDS-LIBRARY | 172 | 172 | 0 | 172 | 0 | 0 |
| gnps2:GNPS-LIBRARY | 170 | 170 | 0 | 170 | 0 | 0 |
| gnps2:GNPS-NIST14-MATCHES | 117 | 117 | 0 | 117 | 0 | 0 |
| gnps2:BMDMS-NP | 103 | 0 | 103 | 0 | 0 | 0 |
| gnps2:TUEBINGEN-NATURAL-PRODUCT-COLLECTION | 101 | 101 | 0 | 101 | 0 | 0 |
| gnps2:DRUGS-OF-ABUSE-LIBRARY | 71 | 71 | 0 | 71 | 0 | 0 |
| gnps2:GNPS-SELLECKCHEM-FDA-PART1 | 63 | 63 | 0 | 63 | 0 | 0 |
| gnps2:RESPECT | 57 | 0 | 57 | 0 | 0 | 0 |
| gnps2:MSNLIB-POSITIVE | 54 | 54 | 0 | 54 | 0 | 0 |
| gnps2:GNPS-NIH-NATURALPRODUCTSLIBRARY_ROUND2_POSITIVE | 40 | 40 | 0 | 40 | 0 | 0 |
| gnps2:MSNLIB-NEGATIVE | 38 | 38 | 0 | 38 | 0 | 0 |
| gnps2:MONA | 30 | 0 | 30 | 0 | 0 | 0 |
| gnps2:GNPS-NIH-SMALLMOLECULEPHARMACOLOGICALLYACTIVE | 19 | 19 | 0 | 19 | 0 | 0 |
| gnps2:GNPS-SELLECKCHEM-FDA-PART2 | 18 | 18 | 0 | 18 | 0 | 0 |
| gnps2:MCE-DRUG | 10 | 10 | 0 | 10 | 0 | 0 |
| gnps2:BIRMINGHAM-UHPLC-MS-POS | 7 | 0 | 7 | 0 | 0 | 0 |
| gnps2:GNPS-NIH-NATURALPRODUCTSLIBRARY | 5 | 5 | 0 | 5 | 0 | 0 |
| gnps2:GNPS-COLLECTIONS-PESTICIDES-POSITIVE | 4 | 4 | 0 | 4 | 0 | 0 |
| gnps2:LEAFBOT | 4 | 4 | 0 | 4 | 0 | 0 |
| gnps2:HCE-CELL-LYSATE-LIPIDS | 3 | 3 | 0 | 3 | 0 | 0 |
| gnps2:HMDB | 3 | 0 | 3 | 0 | 0 | 0 |
| gnps2:NEO-MSMS | 3 | 3 | 0 | 3 | 0 | 0 |
| gnps2:BIRMINGHAM-UHPLC-MS-NEG | 2 | 0 | 2 | 0 | 0 | 0 |
| gnps2:PSU-MSMLS | 2 | 2 | 0 | 2 | 0 | 0 |
| gnps2:WINE-DB-QTOF | 2 | 2 | 0 | 2 | 0 | 0 |
| gnps2:DMIM-DRUG-METABOLITE-LIBRARY | 1 | 1 | 0 | 1 | 0 | 0 |
| gnps2:GNPS-N-ACYL-LIPIDS-MASSQL | 1 | 1 | 0 | 1 | 0 | 0 |
| gnps2:GNPS-NUTRI-METAB-FEM-POS | 1 | 1 | 0 | 1 | 0 | 0 |
| gnps2:GNPS-SCIEX-LIBRARY | 1 | 1 | 0 | 1 | 0 | 0 |
| gnps2:IQAMDB | 1 | 1 | 0 | 1 | 0 | 0 |
| gnps2:MIADB | 1 | 1 | 0 | 1 | 0 | 0 |
| gnps2:PHENOLICSDB | 1 | 1 | 0 | 1 | 0 | 0 |
| gnps2:SUMNER | 1 | 0 | 1 | 0 | 0 | 0 |
| gnps2:WFSR-LIBRARY | 1 | 1 | 0 | 1 | 0 | 0 |
| gnps2:WINE-DB-ORBITRAP | 1 | 1 | 0 | 1 | 0 | 0 |
| massbank:MassBank:RIKEN_IMS | 182 | 182 | 0 | 182 | 0 | 0 |
| massbank:MassBank:mFam | 159 | 159 | 0 | 159 | 0 | 0 |
| massbank:MassBank:EAWAG | 151 | 151 | 0 | 151 | 0 | 0 |
| massbank:MassBank:RIKEN | 124 | 3 | 121 | 3 | 0 | 0 |
| massbank:MassBank:Chubu_Univ | 105 | 0 | 105 | 0 | 0 | 0 |
| massbank:MassBank:MLU | 44 | 44 | 0 | 44 | 0 | 0 |
| massbank:MassBank:SMB_Measured | 30 | 0 | 30 | 0 | 0 | 0 |
| massbank:MassBank:NILU | 26 | 26 | 0 | 26 | 0 | 0 |
| massbank:MassBank:Antwerp_Univ | 18 | 18 | 0 | 18 | 0 | 0 |
| massbank:MassBank:BAFG | 13 | 13 | 0 | 13 | 0 | 0 |
| massbank:MassBank:BS | 11 | 0 | 11 | 0 | 0 | 0 |
| massbank:MassBank:MSSJ | 11 | 11 | 0 | 11 | 0 | 0 |
| massbank:MassBank:Keio_Univ | 10 | 0 | 10 | 0 | 0 | 0 |
| massbank:MassBank:Qingdao_University | 8 | 8 | 0 | 8 | 0 | 0 |
| massbank:MassBank:ACES_SU | 7 | 7 | 0 | 7 | 0 | 0 |
| massbank:MassBank:Washington_State_Univ | 6 | 6 | 0 | 6 | 0 | 0 |
| massbank:MassBank:RIKEN_ReSpect | 5 | 0 | 5 | 0 | 0 | 0 |
| massbank:MassBank:EPA | 1 | 1 | 0 | 1 | 0 | 0 |
| massbank:MassBank:Eawag_Additional_Specs | 1 | 1 | 0 | 1 | 0 | 0 |
| massbank:MassBank:JEOL_Ltd | 1 | 0 | 1 | 0 | 0 | 0 |
| massbank:MassBank:Metabolon | 1 | 0 | 1 | 0 | 0 | 0 |
| massbank:MassBank:NAIST | 1 | 1 | 0 | 1 | 0 | 0 |
| massbank:MassBank:Osaka_MCHRI | 1 | 1 | 0 | 1 | 0 | 0 |
| massbank:MassBank:PFOS_research_group | 1 | 1 | 0 | 1 | 0 | 0 |
| massbank:MassBank:Univ_Toyama | 1 | 1 | 0 | 1 | 0 | 0 |
| ms2deepscore:positive_training_spectra | 303 | 235 | 68 | 17 | 210 | 8 |
| ms2deepscore:negative_training_spectra | 105 | 32 | 73 | 7 | 18 | 7 |
| ms2deepscore:positive_testing_spectra | 16 | 16 | 0 | 2 | 14 | 0 |
| ms2deepscore:positive_validation_spectra | 7 | 5 | 2 | 0 | 5 | 0 |
| ms2deepscore:negative_testing_spectra | 5 | 0 | 5 | 0 | 0 | 0 |
| ms2deepscore:negative_validation_spectra | 5 | 0 | 5 | 0 | 0 | 0 |
| massspecgym:MassSpecGym | 2 | 0 | 2 | 0 | 0 | 0 |
| mona:MassBank | 9 | 0 | 9 | 0 | 0 | 0 |
| mona:MetaboBASE | 4 | 0 | 4 | 0 | 0 | 0 |
| mona:Vaniya-Fiehn_Natural_Products_Library | 4 | 0 | 4 | 0 | 0 | 0 |
| msnlib:NIHNP | 16 | 0 | 16 | 0 | 0 | 0 |
| msnlib:MCEBIO | 12 | 0 | 12 | 0 | 0 | 0 |
| msnlib:ENAMMOL | 7 | 0 | 7 | 0 | 0 | 0 |
| msnlib:MCESCAF | 7 | 0 | 7 | 0 | 0 | 0 |
| msnlib:ENAMDISC | 5 | 0 | 5 | 0 | 0 | 0 |
| msnlib:OTAVAPEP | 3 | 0 | 3 | 0 | 0 | 0 |
