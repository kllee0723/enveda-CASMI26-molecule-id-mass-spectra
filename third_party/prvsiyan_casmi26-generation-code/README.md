# CASMI 2026 generation source

Source-only code and reproduction notes for three public CASMI 2026 assets. This release contains no competition rows, candidate arrays, ranker rows, model weights, feature caches, secrets, or notebook identity files.

## Reproduction status

| Existing asset | Source status | Output status |
| --- | --- | --- |
| `prvsiyan/chebi-lipidmaps-casmi26` V1 | Exact combined-bank builder and source snapshots were not retained. | Three V1 files and their downloaded SHA-256 values are recorded in `source-files/assets/chebi-lipidmaps-casmi26/README.md`. |
| `prvsiyan/casmi26-fp-models-v2` V1 | Original FPNet and S2/M1 trainers are included with the preparation sources. Historical input versions and the final rename/export chain are unknown. | The two published checkpoint hashes are recorded in `source-files/assets/casmi26-fp-models-v2/README.md`. No weights are included here. |
| `prvsiyan/casmi26-ranker-features` V6 | Original ranker builder, retained chain-2 sources, and public-input reconstruction/validation scripts are included. Exact `c2_np_recs2` and `feat_c2` writers remain unqualified. | The published V6 archive hash and every known cache limitation are recorded in `source-files/assets/casmi26-ranker-features/README.md`. No ranker rows or caches are included here. |

The source code is licensed under Apache-2.0. That license applies to the code in this release only. The three existing Kaggle datasets currently show CC-BY-NC-SA-4.0; this source release does not change those licenses. See [data attribution and license scope](DATA_ATTRIBUTION.md).

## Files

- `source-files/` — Kaggle exposes the source tree under this folder after expanding the uploaded archive.
- `source-files/assets/*/README.md` — per-asset inputs, available command order, output file sizes and hashes, and reproduction limits.
- `source-files/src/fp-models-v2/preparation/` — retained legacy preparation/build scripts and the synthetic preparation demo.
- `source-files/src/fp-models-v2/original-trainers/` — exact retained `fpmodel.py`, `train_fp3.py`, and `train_fp4.py` sources from commit `f4b645acffa70809885eb14082fbe83af47a903d`.
- `source-files/src/ranker-features/original-ranker-source/` — original feature/ranker source files from that pinned commit.
- `source-files/src/ranker-features/original-chain2/` — source files copied from the lane's retained chain-2 source folder.
- `source-files/src/ranker-features/public-rebuilds/` — public-input cache reconstruction and comparison scripts from chain 3.
- `cover.png` and `casmi26_generation_code_walkthrough.ipynb` — original cover art and a guide reader; the notebook reads notes from `source-files/assets/` and performs no training or data loading.
- `FILES.md` — descriptions for the root files and every source archive member; source files have no table columns.
- `SHA256SUMS.txt` — SHA-256 for each published root file and source archive member except the manifest itself. The manifest's own hash is reported separately.

## Quick use

After downloading the dataset, extract the dataset download if needed. Kaggle exposes the source tree under `source-files/`; use that folder as the source root and read the three asset notes before running any script. The scripts expect separately acquired, authorized inputs in the layout documented there. They do not download competition data or model weights. Use a new working directory for any output; do not run a writer over an existing experiment folder.

No accuracy or prize-eligibility claim is made. The feature-cache and checkpoint limits are part of the release contract.
