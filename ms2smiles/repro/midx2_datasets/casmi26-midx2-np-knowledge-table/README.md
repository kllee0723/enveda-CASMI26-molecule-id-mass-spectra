# casmi26-midx2-np-knowledge-table — files of dmitriigluzdov/casmi26-natural-product-knowledge-table used by the midx2 pipeline

Folder `casmi26-natural-product-knowledge-table/` keeps the original layout (the pipeline locates it by that name).

## external_reference_spectra/ (present in this version) — reproduced
`external_delta.parquet`, `external_record_quality.parquet`, `external_scorer_sid_links.parquet` are the original files, byte-identical, because the
pipeline pins their sha256. They hold 1,384 public MassBank / MoNA / GNPS / MSnLib reference spectra (CC0 / CC BY records only; per-record licence,
authors and identifiers kept). Reproduction (`rebuild_external_spectra/`): every source file listed in DOWNLOADS.csv was downloaded again
(receipts with sha256 in `receipts/`) and all 1,384 rows were rebuilt by record identifier with `build_kt_spectra.py`: peaks (ms2_mzs /
ms2_normalized_intensities), structures, masses, adducts, instruments, licences and authors equal in all 1,384 rows; the 782 scorer-key links equal.
Not reconstructed (no documented algorithm): `n_search_peaks`, `spectrum_sha256` (hash encoding unknown) and the training-similarity fields;
`source_version` / `download_sha256` differ for live GNPS / MoNA exports re-downloaded later (expected drift). Column table: `column_comparison.csv`.

## natural_products.parquet, candidate_joins.parquet, lotus_structure_genus.parquet (present from this version) — rebuilt
Rebuilt on 2026-12-12 from public inputs with the dataset's own `build_np.py` (byte-identical to the published script) and a
re-implementation of `candidate_joins`. Inputs: LOTUS 2026-04-13 frozen metadata (CC BY 4.0) and NPAtlas (CC BY-NC 4.0), both with
sha256 equal to the published receipts; PubChem CID-InChI-Key / CID-SID / CID-Patent / literature (public domain, downloaded again,
receipts in `rebuild_np/DOWNLOADS.txt`); our rebuilt candidate pool and PubChem tier; train.parquet structures.
- `lotus_structure_genus.parquet`: identical to the published file (293,503 rows).
- `natural_products.parquet`: same 153,964 structures; 22 of 28 columns identical, including every column the midx2 pipeline scores
  with (`ik14`, `smiles`, `np_pathway`, `scorer_key`). Different: `top_families` / `top_genera` (tie order inside the lists only) and
  four PubChem count columns (newer PubChem snapshots; `pubmed_articles` counts PubChem literature records because CID-PMID.gz is no
  longer published). These six are read only by a documentation table, never for ranking.
- `candidate_joins.parquet`: every join definition reproduced; `tier_row` points into our rebuilt PubChem tier (+0.17 % rows).
- Row order: `build_np.py` sorts by `mono_mass` with an unstable sort, so the order of equal-mass rows depends on the numpy/pandas
  build and CPU. The pipeline draws training samples by row order (`DataFrame.sample(random_state=...)`), so the rebuilt rows are put
  in the published row order (same set of structures; order only), which keeps the pipeline's behaviour unchanged.
Evidence: `rebuild_np/REPORT.md` (full comparison), `SUMMARY.json`, `comparison.json`, `CHANGES.txt`, scripts in `rebuild_np/src/`.

Credit: Dmitrii Gluzdov (dataset and build_np.py), LOTUS (Rutz et al.), NPAtlas (van Santen et al.), PubChem (NCBI), MassBank consortium, MoNA (Fiehn lab), GNPS contributors, MSnLib (Brungs, Schmid, Pluskal; Zenodo 21105617).
