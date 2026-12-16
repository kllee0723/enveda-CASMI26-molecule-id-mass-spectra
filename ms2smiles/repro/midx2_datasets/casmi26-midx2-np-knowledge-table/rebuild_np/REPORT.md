# Rebuild of `natural_products.parquet` and `candidate_joins.parquet`

CASMI26 natural-product knowledge table (dmitriigluzdov). Rebuilt on 2026-12-12
from public inputs with the published `build_np.py` and a re-implementation of
`candidate_joins`; compared against the two published files.

Environment: `/home/ri/Dev/CASMI/.venv479/bin/python`, RDKit 2026.03.3,
pandas 2.3.3, numpy 2.4.6, pyarrow 26.0.1, 4 worker processes
(`taskset -c 20-23`).

## Verdict

| File | Verdict |
|---|---|
| `natural_products.parquet` | **Within expected drift** — 22 of 28 columns are identical; the four PubChem-derived columns drift with the newer snapshots, and `pubmed_articles` is a proxy (see below), not a reproduction of the published quantity. |
| `candidate_joins.parquet` | **Within expected drift** — every join definition is reproduced; row indices move because the rebuilt pool/tier have different row order or 176,529 extra rows. PubChemLite columns are identical. |

Short form: the structural/annotation table is reproduced exactly; the only
substantive non-reproduction is the `pubmed_articles` column, because
`CID-PMID.gz` no longer exists on the PubChem FTP.

---

## 1. Inputs and integrity checks

| Input | Published receipt | Observed here | Match |
|---|---|---|---|
| LOTUS `260413_frozen_metadata.csv.gz` (90,298,678 B) | md5 `b17048b3b77daae9ab1e480b6591aabd`, sha256 `09885dcf…b68844` (`LOTUS_REFRESH.json`) | same | **yes** |
| NPAtlas `NPAtlas_download.tsv` (33,671,731 B) | md5 `10fd08163f5cda420e104dc21246db4f`, sha256 `4fa5ce93…cc72b` (`npatlas_equivalence`) | same | **yes** |
| `CID-Patent.gz` (downloaded) | 6,598,443,543 B, md5 `b10431911b26907a3b772fb8c8fec59b`, sha256 `474a3f11…90872` | identical bytes/hashes | **yes** |
| `CID-InChI-Key.gz` (downloaded) | 7,371,322,721 B, md5 `69fda88f5674d0767edd0d459796a3e0`, sha256 `70b59681…44a35` (2026-10-20) | 7,395,212,971 B, md5 `d2c9e4b0be2f3e8900b0027c58b3f523`, sha256 `99b454c6…fa64e`; Last-Modified 2026-12-11 | **no — newer snapshot** |
| `CID-SID.gz` (pre-existing, read from `../pubchem_annot/raw`) | 2,034,570,162 B, md5 `269ca38b…`, sha256 `18181aa4…63226` (2026-10-20) | 2,043,549,543 B, sha256 `f84b7e60…990df` | **no — newer snapshot** |
| `CID-PMID.gz` | 326,400,588 B, sha256 `33609732…82a89` (2026-10-20) | **no longer published** | n/a |
| `Literature/cid_literature.tsv.gz` | — (replacement file) | 289,325,298 B, md5 `b8c05746…e001`, sha256 `85117ef4…be10d` | n/a |

Download receipts (url, bytes, md5, sha256, UTC) are in `raw/DOWNLOADS.txt`.
The PubChem gz files were streamed with pandas chunks (20–50 M rows) and never
loaded whole.

Additional inputs:

* Candidate pool: `v2pool/work/pool_meta.parquet` (our rebuild, 710,699 rows;
  the published pool has 710,701; the two missing keys are `WEYVCQFUGFRXOM`
  and `XVQIOHOXFFTSLD`, neither of which occurs in the knowledge table). Used as
  mandated.
* Training structures: `raw/folds_structures.parquet`, built by
  `src/build_folds.py` from `/home/ri/Dev/CASMI/data/train.parquet`
  (2,539,608 spectra, 275,950 distinct InChIKeys). One row per distinct
  structure (275,814 rows); `inchikey14` = first 14 characters, `scorer_key` =
  the exact `build_np._chem` procedure (stereo-free SMILES → RDKit 2026.03.3
  tautomer canonicalization → InChIKey[:14]). Its 275,810 unique `inchikey14`
  values are **exactly the same set** as the public `structure_splits.parquet`.
* PubChem tier rebuild: `pubchem_tier/build/{pc_mass,pc_off,pc_smiles}.npy` +
  `build/bins/b000..b063.parquet`: 106,052,018 rows versus 105,875,489
  published (+176,529, +0.167%). 199,998 of 200,000 sampled published rows are
  present in the rebuild.
* PubChemLite: `v4g_sub/pubchemlite/pubchemlite_meta.pkl` (385,760 unique keys,
  zero duplicate keys).

Per-CID arrays built by `src/build_cid_arrays.py`:

* `cid_ik14.npy` — CID → InChIKey[:14] (125,089,891 CIDs with a key).
* `cid_sid.npy` — CID → number of CID–SID links (125,089,894 CIDs).
* `cid_pmid.npy` — CID → number of distinct literature records. **Adaptation:**
  `CID-PMID.gz` is gone, so this counts distinct PubChem literature IDs
  (`pclid`) from `Literature/cid_literature.tsv.gz`, not PubMed IDs. Two rows
  with `cid ≥ 200,000,000` (both `363,602,639`) were dropped to fit the
  published array length.
* `cid_patent.npy` — CID → number of CID–Patent rows (no dedupe, matching the
  reference `build_annot.patent()`); 39,139,412 CIDs have a patent.

## 2. Script changes

`src/build_np.py` is **byte-identical** to the published script
(sha256 `56d9d7da…71ef7`, md5 `f35196f025795c45a818c9219c28ca76`). All inputs
are CLI arguments, so no code change was needed. Deviations from the author's
likely invocation are only `processes=4`, and no optional
`retained_knowledge.parquet` argument (so PubChem columns come from fresh
counts). See `CHANGES.txt`.

Memory: the unmodified script peaks at **13,700,356 kB (13.7 GB) RSS**, above
the 12 GB budget, because of a single `np.isin` over the 200 M-row CID array.
A runtime-only shim (`src/lowmem/sitecustomize.py`, loaded with `PYTHONPATH`;
the script is not imported or edited) chunks that call. The shim changes no
output: the two runs produced **byte-identical** `natural_products.parquet`
(sha256 `832390eb…82ac`), CSV, `SUMMARY.json` and `lotus_structure_genus`
outputs. The reported run used the shim and peaked at **8,177,996 kB (8.18 GB)**.
Wall time 28:06.

`candidate_joins` has no published generator. It was re-implemented from
`TECHNICAL_NOTES.md` / `JOIN_NOTES.json` in `src/build_candidate_joins.py`.
The tier side is fed by `src/build_tier_map.py`, which recovers the missing
`pc_ik14` for the rebuilt tier: it matches each final mass-sorted tier row back
to the intermediate `(cid, mass, flat SMILES)` bins via `cid_ik14.npy`. The
published semantics `pc_ik14 = cid_ik14[pc_cid]` were confirmed on the original
tier (105,872,344 / 105,873,462 non-zero rows equal, 99.9989%), and recomputing
the join from the original `pc_ik14` reproduces the published
`tier_match_count` for all 153,964 rows and `tier_row` for all 144,153 matched
rows.

## 3. Commands

```bash
# per-CID arrays (streamed)
taskset -c 20-23 .venv479/bin/python src/build_cid_arrays.py ik
taskset -c 20-23 .venv479/bin/python src/build_cid_arrays.py sid
taskset -c 20-23 .venv479/bin/python src/build_cid_arrays.py patent
taskset -c 20-23 .venv479/bin/python src/build_cid_arrays.py pmid

# training folds
taskset -c 20-23 .venv479/bin/python src/build_folds.py \
    /home/ri/Dev/CASMI/data/train.parquet raw/folds_structures.parquet 4

# main build (byte-identical script, runtime-only memory shim)
taskset -c 20-23 /usr/bin/time -v env PYTHONPATH=src/lowmem \
    .venv479/bin/python src/build_np.py \
    .../external/lotus/260413_frozen_metadata.csv.gz \
    .../fr3to25/raw/NPAtlas_download.tsv \
    .../v2pool/work/pool_meta.parquet \
    raw/folds_structures.parquet raw/pop_tmp out 4

# tier -> raw-ik14 map for the rebuilt tier
taskset -c 20-23 .venv479/bin/python src/build_tier_map.py \
    out/natural_products.parquet .../pubchem_tier/build \
    raw/pop_tmp/cid_ik14.npy .../pubchem_tier/build.log raw/tier_np_map.npz

# candidate joins
taskset -c 20-23 .venv479/bin/python src/build_candidate_joins.py \
    out/natural_products.parquet .../v2pool/work/pool_meta.parquet \
    raw/tier_np_map.npz .../v4g_sub/pubchemlite/pubchemlite_meta.pkl \
    out/candidate_joins.parquet

# comparison
.venv479/bin/python src/compare.py <orig_dir> out <orig_tier> <new_tier> \
    <orig_pool> <new_pool>
.venv479/bin/python src/extra_stats.py <orig_dir> out <orig_pool>
```

## 4. `natural_products.parquet` — comparison

Same 153,964 rows, same 28 columns, same dtypes, same `ik14` set
(153,964 / 153,964; none missing on either side). Row order differs: 43,087 of
153,964 positions hold the same `ik14`; at every differing position the
`mono_mass` is equal. This is the unstable tie order of
`sort_values('mono_mass')` between the original pandas build and pandas 2.3.3;
the file is still sorted ascending by mass.

| Column group | Exact fraction | Differing rows | Comment |
|---|---:|---:|---|
| `ik14`, `scorer_key`, `smiles`, `formula`, `mono_mass`, `n_heavy` | 1.000000 | 0 | identical |
| `in_lotus`, `in_npatlas`, `in_casmi_pool`, `in_casmi_train` | 1.000000 | 0 | identical |
| `np_pathway`, `np_superclass`, `np_class` | 1.000000 | 0 | identical |
| `n_organisms`, `n_references`, `n_stereoisomers`, `kingdoms` | 1.000000 | 0 | identical |
| `npatlas_id/name/origin/genera/first_year` | 1.000000 | 0 | identical |
| `top_families` | 0.996486 | 541 | tie order only |
| `top_genera` | 0.992362 | 1,176 | tie order only |
| `pubchem_cid` | 0.993921 | 936 | newer CID-InChI-Key |
| `pubchem_substances` | 0.763847 | 36,359 | newer CID-SID |
| `pubmed_articles` | 0.047998 | 146,574 | **different quantity** (PCLID, not PMID) |
| `patents` | 0.901360 | 15,187 | CID set changed |

`SUMMARY.json` matches the published one except `in_pubchem`: 151,113 vs
151,111 (+2, the two CIDs added since October). All other summary counters
(rows, lotus, npatlas, both, in pool, in train, new_vs_pool, valid, genus pairs,
pathway counts, mass range) are identical.

Totals of the count columns:

| Column | Published sum | Rebuilt sum | Change |
|---|---:|---:|---:|
| `pubchem_substances` | 24,122,760 | 24,453,848 | +331,088 (+1.37%) |
| `pubmed_articles` | 19,625,210 | 35,419,668 | +15,794,458 (+80.5%) — different quantity |
| `patents` | 280,609,969 | 282,335,632 | +1,725,663 (+0.61%) |

`pubchem_cid` stores the representative CID, not a count: 2,851 rows are zero
(published 2,853), 590 values increased and 346 decreased.

### Why `top_genera` / `top_families` differ

`build_np.top_lotus` takes the three most frequent organism labels. In every one
of the 719 genus and 333 family rows whose top-3 **set** changed, the count at
rank 3 equals the count at rank 4 (for example `Aloysia 3, Cuminum 2,
Solidago 2, Piper 2`); the remaining 457 / 208 changes are only the order inside
an already tied set. The tie is broken by pandas' internal `value_counts` order,
which changed between the original build and pandas 2.3.3. No label frequency
changed.

## 5. `candidate_joins.parquet` — comparison

Same 153,964 rows (aligned one-for-one with the rebuilt knowledge table), same
7 columns and dtypes.

| Column | Raw equality | Interpretation |
|---|---:|---|
| `scorer_key` | 153,964 / 153,964 | identical |
| `pool_row` | 18,720 / 153,964 | row numbers differ; the **key reached is identical for all 151,114 matches** |
| `tier_row` | 9,811 / 153,964 | 9,809 equal values are the −1 rows, plus 2 rows whose index happened not to move; all matched row numbers shift with the larger tier |
| `tier_match_count` | 153,620 / 153,964 (99.78%) | 258 increased, 86 decreased; max +5 / −2 |
| `pubchemlite_row` | 153,964 / 153,964 | identical |
| `pubchemlite_match_count` | 153,964 / 153,964 | identical |

Match rates: pool 151,114 (identical), tier 144,155 versus 144,153 (+2 newly
matched keys `PTJZMPPPHSDIMU`, `AWUNHMGGXOAUQB`), PubChemLite 7,107 (identical).

Tier content check for the 144,153 keys matched in both files:

* mass equal within 1e-6: 144,153 / 144,153;
* same SMILES: 144,150 / 144,153; the other 3 are the same molecule written
  with `[CH]` versus `C` (e.g. `CC=CC1=CC2=C(C=C1)O[CH]([CH]2CO)…` versus
  `…OC(C2CO)…`); RDKit gives the same InChIKey14 and the same mass for both
  spellings;
* row shift: min 0, median +89,867, max +176,528, no negative shifts — exactly
  the effect of inserting 176,529 extra PubChem rows.

`tier_match_count` sum is 584,198 versus 584,007 (+191, +0.033%). The 86
decreases are PubChem structure revisions: a CID whose SMILES/mass changed moves
out of a connectivity's row set while the new snapshot adds rows elsewhere.

Pool join: with the rebuilt pool the row numbers differ from the published ones
(pool order changes after row 166), but resolving each `pool_row` through its
pool gives the **same key for 151,114 / 151,114** rows. Recomputing the join
against the original pool changes 135,244 row numbers relative to the rebuilt
pool (pure ordering), while no match becomes or stops being a match. The
`in_casmi_pool` flag computed from the original pool is unchanged for all
153,964 rows.

## 6. Where the differences come from

1. **PubChem snapshot drift.** `CID-InChI-Key.gz` grew by 23,890,250 bytes and
   `CID-SID.gz` by 8,979,381 bytes since 2026-10-20. Summing per-CID arrays over
   a larger CID set raises the count columns: substances +1.37% and patents
   +0.61% overall; 2 rows that had no CID now have one. `CID-Patent.gz` itself
   is byte-identical, so the patent changes come only from the larger CID set
   (and a few revised CIDs).
2. **`pubmed_articles` is not the published quantity.** `CID-PMID.gz` has been
   retired. The permitted replacement, `Literature/cid_literature.tsv.gz`, maps
   CIDs to PubChem literature IDs (`pclid`), which include far more records than
   PubMed articles: only 4,900 rows are zero versus 94,781 published, and the
   median ratio among non-zero rows is 3.0. This column should be read as a
   literature-documentation proxy, not as a reproduction; it is the one clear
   non-reproduction in either file.
3. **Pool row order.** The rebuilt v2 pool has the same key set apart from two
   keys absent from the knowledge table, but its mass-sorted row order differs.
   `pool_row` therefore changes while the joined key does not.
4. **Tier growth.** The rebuilt tier has 176,529 more rows (+0.167%). Every
   matched `tier_row` therefore shifts (median +89,867); after reading the tier
   SMILES at the new index the content agrees for 144,150/144,153 keys, and the
   three exceptions are spelling differences with identical connectivity/mass.
5. **Unstable mass sort.** Both files are ascending by `mono_mass`, but ties
   are ordered differently by the two pandas versions: 110,877 row positions
   differ, all with equal mass. This also explains the file-size difference:
   the published files were written with **ZSTD** compression (pyarrow 25),
   while this environment writes **SNAPPY** (pyarrow 26) — 9,575,768 versus
   14,060,242 bytes for `natural_products.parquet`, 4,468,200 versus 7,069,122
   for `candidate_joins.parquet`. Content columns and dtypes are identical.

## 7. Limitations

* `pubmed_articles` is a PCLID-based proxy, not a PubMed count (see §6.2).
  Two literature rows with CID ≥ 200,000,000 were dropped to fit the published
  array length.
* The rebuilt tier maps rows to connectivity through the representative CID;
  this matches the published `pc_cid` semantics (99.9989% of non-zero rows), but
  a tautomer whose CID key differs from the RDKit key of its own SMILES can be
  assigned to the CID's connectivity. The 3 SMILES spelling differences above
  are the visible symptom; counts were unaffected at the file level beyond the
  documented ±2 drift.
* The tier rebuild is itself a reconstruction: the published tier has no
  generator. It has 0.167% more rows because PubChem grew, and 2 of 200,000
  sampled published rows are absent.
* Output checksums (this rebuild):
  * `natural_products.parquet` — sha256 `832390ebf686ef2263e9c24923d41c0ae6afb27795f9e155f50a61118bca82ac`, md5 `a0e809c21edf713b0ea7e09205a20b62`
  * `candidate_joins.parquet` — sha256 `cabb33bd8027bde799d11cd6f2ab45a4149bb89733d95defe2818cf901cdd8d2`, md5 `99781df122152605a45dcf8adcf7a51a`
  * `lotus_structure_genus.parquet` — sha256 `fdf7b888cca6c2f76b7fc6202a6ee420d387579739f78ed9bc9183beb20a043e`
  * `SUMMARY.json` — sha256 `502953003b084c0b52ac302171dac3724545c5f30b35195916e6c0df9ba56154`
* Published checksums for comparison: `natural_products.parquet` sha256
  `6ccb833e47d88715fca1d614b05cae92fa333fa388ae1d64226f2695a62081aa`,
  `candidate_joins.parquet` sha256
  `ba079638bfa47f0af076a1ae61510129402fce696209c4a1fd05fd7cb5854985`.
