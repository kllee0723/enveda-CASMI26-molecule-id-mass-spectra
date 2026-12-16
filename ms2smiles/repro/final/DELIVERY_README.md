# CASMI 2026 — reproducibility package (team *Ignis in Specu*, 2nd place)

§9 lists which artifacts were rebuilt and re-measured and which are covered by documentation only.

This package describes how to reproduce our winning submission end to end: training code, inference code, every intermediate artifact it uses, and the computing environment. Competition rules 2.8 define what is included; we also followed our reading of the hosts' forum replies (discussions 753775 / 762314 / 764288), which is not a confirmation for this package. [REPRODUCIBILITY_DISCLOSURE.md](../../../REPRODUCIBILITY_DISCLOSURE.md) lists what was re-run and what is recipe only.

## 1. What the package covers

| Submission | Kernel | Public | Private | Selected |
|---|---|---|---|---|
| **Pick 1 — fusion** | `wuliaokaola/casmi26-fusion-midx2-ownnmr9` v2 | 0.551 | **0.486** | yes (determines our rank) |
| **Pick 2 — e2e alone** | `wuliaokaola/casmi26-e2e-r18r-r5m4pgfc-own2` v3 | 0.551 | 0.483 | yes |

Pick 1 = Pick 2 plus one extra ranking term from our own reproducible rebuild of a public retrieval stack. Every model and dataset of Pick 2 is also used by Pick 1, so **Pick 2 is a strict subset**; a reviewer who only wants one pipeline should start there.

Both notebooks, their `kernel-metadata.json`, the dataset version list and the checksums are frozen in this directory:
`own2_e2e/`, `ownnmr9_fusion/`, [ds_versions.json](ds_versions.json), [SHA256SUMS](SHA256SUMS). Both were pulled from Kaggle on 12-15 and matched the submitted versions cell by cell (3/3 and 21/21 cells); no newer version of either kernel exists. Since 12-15 we no longer push to these kernels, to the 28 datasets or to the kernel source `wuliaokaola/casmi26-vllm-wheels`, because Kaggle mounts the latest version of each.

[FROZEN.md](FROZEN.md) is the authoritative dependency table (§3), including which datasets are mounted but never read (§5).

## 2. Documents

| Document | Covers |
|---|---|
| [Kaggle write-up](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/writeups/2nd-place-an-end-to-end-spectrum-to-smiles-model) | narrative overview of the method and of how the two final picks were chosen |
| [METHODS.md](../../../METHODS.md) | technical method description (Rules 2.5b): architecture, preprocessing, losses, training details, hyperparameters |
| [FROZEN.md](FROZEN.md) | the frozen submissions, every mounted dataset, runtime sha256 assertions, host requirements |
| [REPRO_PLAN.md](../REPRO_PLAN.md) | our plan and schedule for re-measuring each rebuild |
| [../../REPRODUCE_E2E_MIX.md](../../REPRODUCE_E2E_MIX.md) | the Qwen e2e line: `mix2 → mix3 → mix4 / mix5 → mix4prod` and the twelve stages before it |
| [../../REPRODUCE_DREAMS.md](../../REPRODUCE_DREAMS.md) | the DreaMS-encoder line, including the main sampling model `r5lprod` |
| [../../REPRODUCE_CONT2PROD.md](../../REPRODUCE_CONT2PROD.md) | the fourth sampling model (`cont2prod`), retrained by us, and its ancestors (clean 0.8B → `cont2`) |
| [../../REPRODUCE_FPNET.md](../../REPRODUCE_FPNET.md) | FPNet (spectrum → fingerprint), used for candidate expansion and one scoring term |
| [../../REPRODUCE_GLACIER.md](../../REPRODUCE_GLACIER.md) | the GLACIER spectrum simulator that produced the simulated training spectra and one scoring term |
| [../../REPRODUCE_ASSETS.md](../../REPRODUCE_ASSETS.md) | the remaining data assets: formula counts, popularity prior, inference packages, caches |
| [LICENCE_NIST_AUDIT.md](LICENCE_NIST_AUDIT.md) | licence and NIST audit over every input and intermediate |
| [../../../midx2_deps.md](../../../midx2_deps.md) | the retrieval side of Pick 1: every third-party dataset, what we rebuilt, and the evidence |

Reconstructed or copied build scripts live in [../](..) (`build_mix*_data.sh`, `build_pubchem_tier.py`, `build_v4g_own.py`, `cont2prod/`, `fpnet/`, `glacier/`, `dreams/`, `recovered/`).

## 3. Environment

**Inference (the submitted notebooks).** Kaggle notebook, 2× NVIDIA T4, internet disabled, image `gcr.io/kaggle-private-byod/python@sha256:9a6bcfda6d03b2cd9aa347ee8c1bae62043328ed0f4afe9bda014e4f8bbf9435`, under the 9-hour limit. vLLM 0.20.1 (cu129 wheels, `TRITON_ATTN` backend) is installed from the kernel source `wuliaokaola/casmi26-vllm-wheels`; rdkit comes from a mounted wheel. Every stage runs to completion: the notebooks contain no time-based truncation of partial results, only all-or-nothing safety fallbacks (§6).

**Training and data building (local).** Ubuntu 24.04.5, kernel 7.0.0, one NVIDIA GeForce RTX 5090 (32 GB, driver 580.178.04, CUDA 12.9), Intel Core Ultra 9 285K (8 P-cores + 16 E-cores), 64 GB RAM.

| Environment | Python | Key packages | Used for |
|---|---|---|---|
| `.venv` (repo) | 3.13.13 | torch 2.14.1+cu130, transformers 5.8.0, rdkit 2026.09.1 | data building, evaluation, inference-side scripts |
| `/home/ri/Dev/arc26/.venv` | 3.12.13 | torch 2.11.0+cu129, ms-swift 4.2.0 | all LLM fine-tuning (`ms2smiles/train.sh`), GLACIER / ICEBERG simulation |
| `.venv479` | 3.12.13 | — | local replay of the retrieval stack in its original environment |

Exact package sets are pinned in the requirement files shipped with the code. `/home/ri/Dev/arc26/.venv` is our machine's path of the training environment (`.venv-train` from `env/setup.sh train`); the scripts contain this and other machine paths, listed with a replacement command in the main [README](../../../README.md#setup) under "Hard-coded paths".

## 4. End-to-end flow

```
competition train.parquet + permitted external libraries + PubChem / COCONUT / LOTUS / NPAtlas
   │
   ├─ GLACIER fine-tuning (MAGMA fragment labels, merged-CE input, production step)   REPRODUCE_GLACIER
   │     └─ 29M simulated spectra for 6M structures (acquisition plan per structure)
   │
   ├─ FPNet training (contrastive + per-bit fingerprint + element counts, then a listwise
   │     ranking fine-tune)                                                           REPRODUCE_FPNET
   │
   └─ four spectrum → SMILES models (Qwen3.5-0.8B, two encoder families)
         ├─ main: DreaMS encoder, r1 → r2 → rw → r4 → r5l → r5lprod                  REPRODUCE_DREAMS
         ├─ mix4prod and mix5 (own peak encoder)                                      REPRODUCE_E2E_MIX
         └─ cont2prod                                                                 REPRODUCE_CONT2PROD
                      │
                      ▼
   inference per test molecule: formula votes → SMILES sampling → candidate expansion
   (fingerprint + FPNet) → scoring (log P of four models, GLACIER cosine, FPNet,
   sampling share, database and popularity priors) → top 25
                      │
            Pick 1 adds one rank term from the rebuilt retrieval stack
```

The scoring key, sample counts and weights are stated in the notebook header of each submission and in the write-up.

## 5. Artifacts and their generating code

See [FROZEN.md](FROZEN.md) §3 for the full table of 28 datasets with sizes, which submission uses them, and the document that explains each. Runtime `sha256` assertions in the notebooks pin the five model checkpoints and the frozen pipeline, so a reviewer can confirm that the mounted content is the content we submitted ([FROZEN.md](FROZEN.md) §2).

Models actually loaded for prediction:

| Role | Dataset | sha256 (first 16) |
|---|---|---|
| main sampling model (DreaMS encoder) | `casmi26-e2e-dreams08b-r5lprod` | `5d189d43bb6c16e7` |
| second model | `casmi26-e2e-mix4prod` | `a2dc0cb9323c00c5` |
| third model | `casmi26-e2e-mix5` | `22fc38747411aa32` |
| fourth model | `casmi26-e2e-cont2prod-08b` | `fe62305de304d598` |
| FPNet | `casmi26-fpnet-prodreal` | `f825a0db29982450` |

## 6. Determinism and failure behaviour

- Sampling uses a fixed seed (`infer_e2e.py --seed 0`); a rerun of the same notebook reproduced the same public score (0.536 twice, 12-09).
- Data building is seeded at every stage. Random SMILES spellings use RDKit's `doRandom` and are not seeded, so retraining is equal in distribution, not byte-identical.
- There is no partial-result path: if the e2e side fails or hits the single outer safety limit, the notebook submits a complete fallback instead (library-cosine search in Pick 2, the rebuilt retrieval list in Pick 1). Any degradation of the retrieval side in Pick 1 discards that side entirely.

## 7. Data and licences

- Competition data under the competition rules.
- Public spectral libraries: GNPS community libraries, MassBank, MassSpecGym. **No NIST library, NIST-trained model or NIST-derived table is among the inputs we added, intermediates included**: the one external library that contained NIST-derived rows (`GNPS-NIST14-MATCHES`, 117 rows) was rebuilt from public sources with those rows removed ([midx2_deps.md](../../../midx2_deps.md) row 2, [finalize_extlib.py](../finalize_extlib.py)). The competition's own `train.parquet` has no per-spectrum source below the library level (its `gnps` rows may include GNPS-NIST14-MATCHES records), so for those rows we rely on the hosts' curation. The full audit over every input, intermediate and pretrained weight is in [LICENCE_NIST_AUDIT.md](LICENCE_NIST_AUDIT.md) (12-15).
- DreaMS, three layers: the upstream checkpoint is MIT (Hugging Face) / CC-BY-4.0 (Zenodo 10997887); its pretraining data is GeMS, built from public MassIVE spectra; our fine-tuned weights (`r5lprod`) are published under CC BY-NC 4.0 because they are trained on the CC BY-NC competition data. Rule 2.5a exempts input data and pretrained models with incompatible licences from the open-source grant; we read discussion 750330 as permitting non-commercial open data.
- ms-pred (MIT) supplies the GLACIER / ICEBERG inference code and the public MassSpecGym-trained checkpoints we fine-tuned from, permitted in discussion 761105.
- Our own code is released under the MIT licence.

## 8. Mounted but not read

Three datasets are mounted by Pick 1 and one by Pick 2 without taking part in prediction: an older 12-layer model (only in a glob exclusion), the earlier `cont2` model (only its sha256 is asserted, which still makes it a hard runtime dependency), and `fpnet-rank` (referenced only in documentation text). Code line numbers are given in [FROZEN.md](FROZEN.md) §5.

## 9. Status of each rebuild

| Artifact | Status |
|---|---|
| cont2prod | retrained by us on 12-12/13 — this *is* the shipped checkpoint; fully documented |
| popularity prior | rebuilt on a fresh PubChem snapshot, compared array by array, end-to-end check passed |
| retrieval-side datasets of Pick 1 | rebuilt and verified item by item ([midx2_deps.md](../../../midx2_deps.md)) |
| e2e `mix2 → mix3 → mix4 / mix5 → mix4prod` | mix2 rebuilt from the surviving `v13g` checkpoint: paired MRR@25 vs the original mix2 (Kaggle copy) on fold-0 eval v3 (645 unseen molecules, 64 samples): −0.003, 95 % CI −0.022 to +0.016 (built with `COCO_SRC=v5final`); mix3 → mix4prod documented (recipes and builders), not retrained |
| GLACIER chain | documented with commands, configs and logs ([REPRODUCE_GLACIER.md](../../REPRODUCE_GLACIER.md)); not retrained |
| FPNet, DreaMS line | documented with commands, configs and training logs ([REPRODUCE_FPNET.md](../../REPRODUCE_FPNET.md), [REPRODUCE_DREAMS.md](../../REPRODUCE_DREAMS.md)); not re-run |
| formula counts, inference packages, caches | documented, deterministic given their inputs |

