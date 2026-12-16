# casmi26-midx2-v4g — own copy of the files the midx2 pipeline reads from dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets

Folder `casmi26-attributed-v4g-reproduction-assets/` keeps the original layout (the pipeline locates it by that name and by
`ATTRIBUTION.md`). `REPLACED_FILES.json` lists every swapped file with its source and both sha256.

## Retrained / rebuilt by us (swapped in)
All with the authors' public code (ahmedberatozer/casmi26-training-code, MIT) and permitted data (competition train.parquet,
public pools):
- **FPNet A / B** (`casmi26-v3-models/fpnet_0.pt`, `fpnet_1.pt`; `casmi26-v4b-models/fe_A.pt`, `fpnet_0.pt`, `fe_B.pt`):
  `scripts/06_train_fpnet.py`, 40,000 steps. A: best 0.5969 vs original log 0.5962. B: seed not recorded by the author (we used 11):
  best 0.5944 vs 0.5997.
- **fe_D** (`casmi26-v4b-models/fe_D.pt`, DreamsFP): `dreams_ft` fine-tune, step-20k EMA re-wrapped with `extract_step20k_ema.py`.
- **fpnet-full1** (`casmi26-fpnet-full1/fpnet_full1.pt`): `06_train_fpnet.py` full1 run; every validation metric within 0.01 of the original log.
- **ranker_v4b** (`casmi26-v4b-models/ranker_v4b.pkl`, README 2.3): simulation `simulate_v1ctx.py` (6 shards, seed 21) with OUR
  FPNet A / B / fe_D -> 15,701 queries (= the author's count); `build_feats.py`; `train_v4_ranker.py` (500 rounds, lr 0.03, seeds 0-3).
  11,021 groups with the truth (author 11,086), 1,199,919 rows (1,204,705), 160 features (same names and order). On the same
  candidates vs the original pkl: score rank correlation 0.986 (within query 0.958), same top 1 for 98.5 % of queries.
- **res tables** (`casmi26-v4b-models/code/fe_v4/res/`, README 2.6, the tables the ranker features use): 22 files byte-identical to
  the originals; rebuilt with differences: derivation/prior_tables.pkl, fragnet/{countsA,featB,sets,stageA,stageB}, frag2/caps.txt
  (line endings only). `derivation/parity_fixture.pkl` is the original (a deployment parity check, never read by the pipeline).
- `casmi26-v4b-models/MANIFEST.json` re-pinned to the new sha256 (the pipeline checks every listed file).

## Completeness (12-13)
The folders the pipeline uses (casmi26-v3-models, casmi26-v2-pool, casmi-chebi-lmsd-structures, coconut-casmi26-candidates) are included
whole: an earlier version kept only the files a trace saw OPENED and missed files that are only located by path (v3 code/casmi/engine.py,
ranker_0.pkl) or read by subprocesses. Local check of the midx base with this bundle: no failure marker; top 1 differs from the original
bundle for 3 of 166 molecules.

## Kept as the original files (reproduced and compared, not swapped)
- `casmi26-fp-models-v2` (s2 / m1 retrained to the same quality; kept because our rebuilt rank_train used these features),
- `casmi26-v2-pool`, `coconut-casmi26-candidates`, `casmi-chebi-lmsd-structures`, `casmi26-pubchemlite-cc0-candidate-fingerprints`
  (rebuilt: 710,699 vs 710,701 pool rows, 99.6-100 % agreement, PubChemLite byte-identical; other arrays are aligned to their rows),
- `casmi26-iceberg` (copy of the public ICEBERG package).

Credit and licences: see ATTRIBUTION.md / SOURCE-LICENSES.md inside the folder (unchanged).

## 2026-12-13: rdkit-wheels/ added
The ICEBERG / GLACIER step locates `rdkit-2025.3.6-*.whl` anywhere under /kaggle/input and needs the cp313 build on Kaggle (Python 3.13).
The previous version lacked it (a Python 3.12 local check matched the bundled cp312 wheel). Added the three official PyPI wheels
(rdkit 2025.3.6 cp313, numpy 2.5.3 cp313, pillow 12.3.0 cp313; sha256 identical to pypi.org). Nothing else changed.

## 2026-12-13 (2): top-level pubchem_tier__pc_{mass,off,smiles}.npy restored
The e2e post-pass (pcf) of the fusion notebooks locates these three files by name. They are byte-identical to
casmi26-pubchem-tier/pc_{mass,off,smiles}.npy of the PubChem popularity-prior tier (same CID rows). Nothing else changed.
