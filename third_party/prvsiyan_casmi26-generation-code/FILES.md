# File guide

The Python files are source code, not tabular data, so they have no data columns. `SHA256SUMS.txt` hashes each published root file and each member under Kaggle's `source-files/` folder. The manifest's own hash is reported separately.

## Kaggle dataset files

| File | Description |
| --- | --- |
| `README.md` | Scope, reproduction status, package layout, and safe usage boundary. |
| `DATA_ATTRIBUTION.md` | Source database licenses, citations, and separation from existing Kaggle asset licenses. |
| `LICENSE` | Apache License 2.0 for source code in this package only. |
| `source-files/` | Kaggle's expanded source tree, including per-asset guides and every included script. |
| `cover.png` | Original scientific cover illustration. |
| `casmi26_generation_code_walkthrough.ipynb` | Companion guide that reads the asset notes from the source archive; it does not train a model or load data. |
| `FILES.md` | Descriptions for each published root file and every source archive member. |
| `SHA256SUMS.txt` | SHA-256 manifest for the published root files and source archive members, excluding itself. |

## Published source files: asset guides

| File | Description |
| --- | --- |
| `source-files/assets/chebi-lipidmaps-casmi26/README.md` | V1 candidate bank inputs, hashes, licensing, and missing-producer status. |
| `source-files/assets/casmi26-fp-models-v2/README.md` | V1 trainer inputs, ordered commands, output hashes, and historical binding limits. |
| `source-files/assets/casmi26-ranker-features/README.md` | V6 ranker inputs, recovered command order, cache gaps, and output hash. |

## FP model preparation sources

| File | Description |
| --- | --- |
| `source-files/src/fp-models-v2/preparation/build_coconut.py` | Builds the legacy COCONUT input table used by the preparation recipe. |
| `source-files/src/fp-models-v2/preparation/build_dataset.py` | Builds the prepared legacy spectrum/fingerprint dataset. |
| `source-files/src/fp-models-v2/preparation/build_fps.py` | Creates structure fingerprint inputs for legacy preparation. |
| `source-files/src/fp-models-v2/preparation/build_pool.py` | Builds the mass-ordered fingerprint candidate pool. |
| `source-files/src/fp-models-v2/preparation/demo_preparation_synthetic.py` | Synthetic-only preparation walkthrough; no competition rows. |
| `source-files/src/fp-models-v2/preparation/fpmodel.py` | FPNet architecture used by the preparation source. |
| `source-files/src/fp-models-v2/preparation/prepare_legacy_exports.py` | Reconstructs flat and selected legacy export caches. |
| `source-files/src/fp-models-v2/preparation/speclib.py` | Reads and prepares spectrum library arrays. |
| `source-files/src/fp-models-v2/preparation/train_fp.py` | Legacy generic fingerprint trainer. |
| `source-files/src/fp-models-v2/preparation/requirements-demo.txt` | Dependency pins for the synthetic demo, not historical training runtime pins. |

## Original V1 checkpoint trainers

| File | Description |
| --- | --- |
| `source-files/src/fp-models-v2/original-trainers/fpmodel.py` | Original six-layer, 6,930-output FPNet architecture. |
| `source-files/src/fp-models-v2/original-trainers/train_fp3.py` | Original single-spectrum S2 training entry point. |
| `source-files/src/fp-models-v2/original-trainers/train_fp4.py` | Original merged-spectrum M1 training entry point. |

## Original ranker lineage sources

| File | Description |
| --- | --- |
| `source-files/src/ranker-features/original-ranker-source/build_dataset.py` | Legacy spectrum dataset builder. |
| `source-files/src/ranker-features/original-ranker-source/build_fps.py` | Legacy structure fingerprint builder. |
| `source-files/src/ranker-features/original-ranker-source/casmi_core.py` | Candidate-pool and CASMI helpers used by the ranker. |
| `source-files/src/ranker-features/original-ranker-source/engine.py` | Spectral similarity implementation. |
| `source-files/src/ranker-features/original-ranker-source/hard_logits_combo.py` | Retained hard-query combined-logit cache source; does not establish historical cache identity. |
| `source-files/src/ranker-features/original-ranker-source/hard_logits_m1.py` | Retained M1 hard-query logit source; does not establish historical cache identity. |
| `source-files/src/ranker-features/original-ranker-source/make_ranker3.py` | Original 31-column ranker archive builder. |
| `source-files/src/ranker-features/original-ranker-source/model_logits_hard.py` | Hard-query model-logit calculation source. |
| `source-files/src/ranker-features/original-ranker-source/rankfeat.py` | Ranker feature calculations. |
| `source-files/src/ranker-features/original-ranker-source/score_model.py` | Applies trained fingerprint model scores. |
| `source-files/src/ranker-features/original-ranker-source/speclib.py` | Loads flat spectrum library arrays. |
| `source-files/src/ranker-features/original-ranker-source/train_fp.py` | Retained fingerprint trainer used by this source tree. |
| `source-files/src/ranker-features/original-ranker-source/train_fp3.py` | Retained S2 trainer copy for the ranker source tree. |

## Original chain-2 cache sources

| File | Description |
| --- | --- |
| `source-files/src/ranker-features/original-chain2/build_v4.py` | Retained earlier ranker builder. |
| `source-files/src/ranker-features/original-chain2/casmi_core.py` | Candidate-pool and CASMI helpers. |
| `source-files/src/ranker-features/original-chain2/engine.py` | Spectral similarity engine. |
| `source-files/src/ranker-features/original-chain2/engine2.py` | Second-generation similarity and analog engine. |
| `source-files/src/ranker-features/original-chain2/eval_c2.py` | Class-2 query selection, candidate collection, and metric helpers. |
| `source-files/src/ranker-features/original-chain2/eval_frag.py` | Fragment-score cache writer. |
| `source-files/src/ranker-features/original-chain2/fragscore.py` | Fragment-mass and explanation-score helpers. |
| `source-files/src/ranker-features/original-chain2/gen_feats.py` | Class-1/class-2 library and analog feature writer. |
| `source-files/src/ranker-features/original-chain2/gen_feats_hard.py` | Hard-query feature cache writer. |
| `source-files/src/ranker-features/original-chain2/libsearch.py` | Loads and searches retained library arrays. |
| `source-files/src/ranker-features/original-chain2/make_ranker2.py` | Earlier ranker matrix builder. |
| `source-files/src/ranker-features/original-chain2/make_ranker3.py` | Ranker-3 matrix builder and weight selection. |
| `source-files/src/ranker-features/original-chain2/rankfeat.py` | Candidate ranker feature calculations. |
| `source-files/src/ranker-features/original-chain2/run_c2_base.py` | Writes the retained base class-2 records, not the exact `_2` cache. |
| `source-files/src/ranker-features/original-chain2/speclib.py` | Flattens/parses spectrum data into arrays. |
| `source-files/src/ranker-features/original-chain2/test_pool2.py` | Diagnostic pool comparison script. |
| `source-files/src/ranker-features/original-chain2/unified.py` | Combined library/analog scoring helpers. |
| `source-files/src/ranker-features/original-chain2/val_hard.py` | Selects hard validation queries and writes their metadata/features. |

## Public-input reconstruction and validators

| File | Description |
| --- | --- |
| `source-files/src/ranker-features/public-rebuilds/engine2.py` | Similarity kernels for the public-input reconstruction. |
| `source-files/src/ranker-features/public-rebuilds/fragscore.py` | Fragment-scoring functions. |
| `source-files/src/ranker-features/public-rebuilds/rebuild_c2_np_recs2.py` | New reconstruction of the `_2` query cache from public inputs. |
| `source-files/src/ranker-features/public-rebuilds/rebuild_public_c2_fragscores.py` | Rebuilds a public-input fragment-score cache. |
| `source-files/src/ranker-features/public-rebuilds/rebuild_public_feature_caches.py` | Rebuilds public-input class-1/class-2 feature caches. |
| `source-files/src/ranker-features/public-rebuilds/speclib.py` | Public training spectrum reader. |
| `source-files/src/ranker-features/public-rebuilds/unified.py` | Combined public-input library/analog scoring helpers. |
| `source-files/src/ranker-features/public-rebuilds/validate_c2_np_recs2.py` | Compares reconstructed query records with a separately held reference. |
| `source-files/src/ranker-features/public-rebuilds/validate_feature_cache.py` | Compares reconstructed feature caches with a separately held reference. |
| `source-files/src/ranker-features/public-rebuilds/validate_score_cache.py` | Compares reconstructed score caches with a separately held reference. |
