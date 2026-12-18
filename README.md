# enveda-CASMI26-molecule-id-mass-spectra

CASMI 2026 (Enveda, *Molecule ID From Mass Spectra*) — **2nd place** solution of team *Ignis in Specu*: 0.486 private / 0.551 public MRR@25.

The approach generates candidates de novo with spectrum-conditioned language models, expands and re-scores them with a fingerprint model, a fragmentation simulator and structure-database priors, and then fuses the result with a rank term from our own rebuild of a public retrieval stack.

**Write-up:** [2nd place: an end-to-end spectrum-to-SMILES model](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/writeups/2nd-place-an-end-to-end-spectrum-to-smiles-model) (Kaggle, narrative overview of the method and of how the two final submissions were chosen). **Technical method description** (architecture, preprocessing, losses, training details, hyperparameters; Rules 2.5b): [METHODS.md](METHODS.md).

> **Reproducibility disclosure:** [REPRODUCIBILITY_DISCLOSURE.md](REPRODUCIBILITY_DISCLOSURE.md) lists what we re-ran and measured, what is covered by recovered recipes only (e.g. the CE-fill model), and which points the hosts have not confirmed.

## Navigating This Repo

**Submitted code:** the tag `final-submission` will mark the reviewed state of this repository and will be created after the final review (⏳). Once it exists:

```
git checkout final-submission
```

| Final submission | Kaggle kernel | Private | Public | Frozen notebook |
|---|---|---|---|---|
| **Pick 1 — fusion** (determines our rank) | `wuliaokaola/casmi26-fusion-midx2-ownnmr9` v2 | **0.486** | 0.551 | [ownnmr9_fusion/](ms2smiles/repro/final/ownnmr9_fusion/) |
| Pick 2 — e2e alone (strict subset of Pick 1) | `wuliaokaola/casmi26-e2e-r18r-r5m4pgfc-own2` v3 | 0.483 | 0.551 | [own2_e2e/](ms2smiles/repro/final/own2_e2e/) |

- **Reproducing Pick 2 only.** Pick 2 is the e2e pipeline alone and already scores above 3rd place (0.483 vs 0.473).
  - **No midx needed.** It runs none of the retrieval pipeline of Pick 1: neither the frozen midx cells nor the rank term.
  - **About the "midx2-" datasets.** Four of its 18 datasets carry a `midx2-` prefix only because we rebuilt them for Pick 1. In Pick 2 they serve as data and code sources for the e2e side:
    - `midx2-v4g`: structure database and the `casmi` package;
    - `midx2-massbankharmonized` and `midx2-extlib-gnps-full`: spectral libraries;
    - `midx2-glacier`: GLACIER inference package.
  - **On Kaggle, `third_party/` is not needed.** The notebook loads both external modules from its mounted datasets:
    - `casmi` from `wuliaokaola/casmi26-midx2-v4g` (`casmi26-v3-models/code/casmi/`, byte-identical to [third_party/…/v1fe_code_casmi/](third_party/ahmedberatozer_casmi26-training-code/v1fe_code_casmi/));
    - `fingerprint_index` from `wuliaokaola/casmi26-pubchem-popularity-prior`.
  - **The code still depends on `casmi`** (`from casmi import chem, fpnet`), so the copy in `third_party/` documents its source and licence (ahmedberatozer, MIT).
  - **Running outside Kaggle** needs that package on `PYTHONPATH`.
- **Entry points.**
  - The two notebooks above are the submissions, frozen cell by cell against Kaggle; verify them with `(cd ms2smiles/repro/final && sha256sum -c SHA256SUMS)` (the paths in the list are relative to that folder).
  - They embed the pipeline code in compressed form. `python ms2smiles/decode_nb.py <ipynb> <outdir>` writes it out as readable files; the driver is `e2e/run_e2e18.py`.
  - The standalone sources of the embedded modules are in `ms2smiles/`: [infer_e2e.py](ms2smiles/infer_e2e.py), [pcf_post.py](ms2smiles/pcf_post.py), [hf_prefix_score.py](ms2smiles/hf_prefix_score.py), [gl_cos_kaggle.py](ms2smiles/gl_cos_kaggle.py) and [fpnet_tt_kaggle.py](ms2smiles/fpnet_tt_kaggle.py).
- **Overview:** [ms2smiles/repro/final/DELIVERY_README.md](ms2smiles/repro/final/DELIVERY_README.md) covers the pipeline diagram, environment, model table, determinism and licences.
- **Dependencies:** [ms2smiles/repro/final/FROZEN.md](ms2smiles/repro/final/FROZEN.md) lists every mounted Kaggle dataset, its version, the runtime sha256 assertions, and which datasets are mounted but never read.
- **Training and data building, one document per component:**

| Component | Document | Training record |
|---|---|---|
| main SMILES model `r5lprod` (DreaMS encoder + Qwen3.5-0.8B) | [REPRODUCE_DREAMS.md](ms2smiles/REPRODUCE_DREAMS.md) | [logs/training/r5lprod/](logs/training/r5lprod/) |
| `mix4prod`, `mix5` (own peak encoder + Qwen3.5-0.8B) | [REPRODUCE_E2E_MIX.md](ms2smiles/REPRODUCE_E2E_MIX.md) | [mix4prod/](logs/training/mix4prod/), [mix5/](logs/training/mix5/) |
| `cont2prod` (fourth SMILES model) | [REPRODUCE_CONT2PROD.md](ms2smiles/REPRODUCE_CONT2PROD.md) | [logs/training/cont2prod/](logs/training/cont2prod/) |
| FPNet (spectrum → fingerprint) | [REPRODUCE_FPNET.md](ms2smiles/REPRODUCE_FPNET.md) | [logs/training/fpnet_production_real/](logs/training/fpnet_production_real/) |
| GLACIER simulator (training spectra + one scoring term) | [REPRODUCE_GLACIER.md](ms2smiles/REPRODUCE_GLACIER.md) | [logs/training/glacier_ft_C_prod/](logs/training/glacier_ft_C_prod/) |
| rules for every training / simulation set (A/B exclusion, peaks, CE lists, fingerprints) | [DATA_CONTRACT.md](ms2smiles/DATA_CONTRACT.md) | — |
| priors, inference packages, caches | [REPRODUCE_ASSETS.md](ms2smiles/REPRODUCE_ASSETS.md) | — |
| retrieval side of Pick 1 (rebuilt public stack) | [midx2_deps.md](midx2_deps.md), [midx2.md](midx2.md), rebuild scripts: [logs/MIDX2_REPRO.md](logs/MIDX2_REPRO.md) | — |

### Layout

| Path | Contents |
|---|---|
| `ms2smiles/repro/final/` | frozen notebooks, `SHA256SUMS`, `ds_versions.json`, private-score export, delivery and audit documents |
| `ms2smiles/repro/` | rebuild scripts: `build_mix*_data.sh`, `cont2prod/`, `fpnet/`, `glacier/`, `dreams/`; `recovered/` holds scripts and logs recovered from the original run directories |
| `ms2smiles/` | training, simulation, evaluation, inference and notebook-builder code cited by the documents, plus the local modules they import |
| `third_party/` | third-party source code with its own licences: the `casmi` package (ahmedberatozer, MIT), Engine 2 training code (prvsiyan, Apache-2.0) and Engine 2 inference code extracted from the frozen notebook; see [third_party/README.md](third_party/README.md) |
| `rust/` | Rust extensions `magma_fast` (MAGMA fragment labelling) and `eng2_ana` |
| `logs/training/` | per final model: training arguments (`args.json`), step-wise loss (`logging.jsonl`) and run logs |
| `logs/` (other) | the smaller run logs cited by the documents, at their original paths |
| `env/` | pinned package lists of the three Python environments |
| `nb_src/` | decoded driver of an earlier fusion version (ownNMR7), cited by the documents |

Some scripts import modules that are not in this repository:
- `casmi` comes from the public Kaggle dataset `ahmedberatozer/casmi26-training-code`. A copy is in [third_party/](third_party/ahmedberatozer_casmi26-training-code/); the version we used is `v1fe_code_casmi/`. Likewise, `casmi_engine` / `pv` / `pv_fp` are in [third_party/midx_engine2/](third_party/midx_engine2/).
- `fingerprint_index` ships inside the public dataset `wuliaokaola/casmi26-pubchem-popularity-prior`.

Both are put on `sys.path` at run time.

Paths and links mirror our working repository. Some documents also cite large local files under `data/`, `work/` or other `logs/` directories, which are not included. Scripts use absolute paths from our machine (`H=/media/ri/<disk>/casmi`, `B=$H/ms2smiles`); set them to your own locations (full list and a replacement command: [Setup → Hard-coded paths](#setup)).

## Key Ideas

- **De novo generation.** Qwen3.5-0.8B language models are conditioned on the spectrum (DreaMS encoder or our own peak encoder), the adduct, the collision energy and the instrument. Each model first predicts the formula and then samples SMILES.
- **Four generators.** The main model and two top-up models sample candidates; four models vote on the formula and contribute log P terms.
- **Training on simulated spectra.** We fine-tuned GLACIER, starting from the public MassSpecGym checkpoint, on MAGMA fragment labels. It simulated about 29M spectra for 6M PubChem / COCONUT / LOTUS natural-product-like structures, using per-structure adduct and CE plans that match the timsTOF test data.
- **Candidate scoring.** Candidates are expanded with fingerprint search and FPNet, then scored on a z-scored key: log P from four models, GLACIER cosine, FPNet, sampling share, and database / popularity priors.
- **Fusion (Pick 1).** One extra rank term, 0.5 · z(1/(rank+1)), comes from our reproducible rebuild of a public retrieval stack.
- **No time-based truncation.** Every stage runs to completion. The only safety net is an all-or-nothing fallback.

## Data Provenance

- **Spectra:** the competition `train.parquet` (11 source libraries) and permitted public libraries: GNPS community libraries, MassBank and MassSpecGym.
- **Competition data:** licensed CC BY-NC 4.0 for competition use and non-commercial research only; Rules 2.4b forbid redistributing it. This repository therefore ships no competition data or derivatives of it: no training rows and no structure lists. Every such file is regenerated from `train.parquet`.
- **Structures:** PubChem, COCONUT, LOTUS and NPAtlas.
- **NIST:** no NIST library, NIST-trained model or NIST-derived table is among the data, models and intermediates we added. The only external library containing NIST-derived rows (GNPS-NIST14-MATCHES, 117 rows) was rebuilt with those rows removed. The competition's own `train.parquet` has no per-spectrum source below the library level (its `gnps` rows may include GNPS-NIST14-MATCHES records), so for those rows we rely on the hosts' curation. The full audit is in [LICENCE_NIST_AUDIT.md](ms2smiles/repro/final/LICENCE_NIST_AUDIT.md).
- **Pretrained weights:**
  - Qwen3.5-0.8B (Apache-2.0).
  - DreaMS self-supervised encoder: upstream checkpoint MIT (Hugging Face `roman-bushuiev/DreaMS`) / CC-BY-4.0 (Zenodo 10997887), pretrained on GeMS (public MassIVE spectra). Our fine-tuned weights (`r5lprod`) are published under CC BY-NC 4.0 because they are trained on the CC BY-NC competition data.
  - ms-pred GLACIER / ICEBERG MassSpecGym checkpoints (MIT; permitted in discussion 761105).
- **No commercial vendor libraries.**

## Models and Data

- **Models:** every checkpoint loaded by the submissions is a Kaggle dataset under `wuliaokaola/`, pinned by sha256 inside the notebooks ([FROZEN.md](ms2smiles/repro/final/FROZEN.md) §2–3). The model datasets in the table below are **public** and licensed **CC BY-NC 4.0**.
- **Training data:** not uploaded; it is regenerated from scripts and fixed seeds.
  - *Real-spectrum rows* are derived from the competition `train.parquet`, which falls under the competition data terms. They are rebuilt by `ms2smiles/build_data.py` with the seeds given in each per-model document; for example, the `mix4prod` draws use seeds 71–74.
  - *Simulated spectra* (about 29M) are rebuilt with the fine-tuned GLACIER checkpoint, using the simulation plans and seeds in [REPRODUCE_GLACIER.md](ms2smiles/REPRODUCE_GLACIER.md).
  - The data builds also read three structure-key lists derived from `train.parquet`, defined in the data generation contract ([DATA_CONTRACT.md](ms2smiles/DATA_CONTRACT.md)). They are not shipped (competition-data derivatives, Rules 2.4b):
    - `exclude_ab_v1.json`: our local A/B evaluation molecules and their neighbours.
    - `ab_derived_v1.json`: structures that were selected only because A/B molecules served as seeds.
    - `struct_file_all.json`: every structure of the train set plus the 250 npex structures, i.e. train on all spectra.
    - Regenerate them as follows; verified on 2026-12-15 against the files we used:

      | List | Upstream steps | Script | Check against original |
      |---|---|---|---|
      | `struct_file_all.json` | `prep.py` (structs / meta tables) | [make_struct_file_all.py](ms2smiles/repro/make_struct_file_all.py) | byte-identical |
      | `exclude_ab_v1.json` | [make_holdout.py](ms2smiles/make_holdout.py) (eval v4 groups A/B/C) → [eval_v4_spec_nbr.py](ms2smiles/eval_v4_spec_nbr.py) + [pc_fp_nbr_scan.py](ms2smiles/pc_fp_nbr_scan.py) (neighbours) | [make_exclude_ab_v1.py](ms2smiles/repro/make_exclude_ab_v1.py) | byte-identical |
      | `ab_derived_v1.json` | [npex_range.py](ms2smiles/npex_range.py) → [ab_visible_count.py](ms2smiles/ab_visible_count.py), simulation plan v2 | [make_ab_derived_v1.py](ms2smiles/repro/make_ab_derived_v1.py) | 0 missing, 11 extra of 1,541,215 (see below) |

      The 11 extra keys arise because the original key file of the low tier was deleted, so the InChIKeys are recomputed from SMILES. The rebuilt list is a strict superset, which excludes 11 more structures.
  - Every sampling step is seeded. The one exception is RDKit's randomized SMILES spelling (`doRandom`), so a rebuild matches the original in distribution but not byte for byte.

| Model | Kaggle dataset | sha256 (first 16) |
|---|---|---|
| r5lprod | `casmi26-e2e-dreams08b-r5lprod` | `5d189d43bb6c16e7` |
| mix4prod | `casmi26-e2e-mix4prod` | `a2dc0cb9323c00c5` |
| mix5 | `casmi26-e2e-mix5` | `22fc38747411aa32` |
| cont2prod | `casmi26-e2e-cont2prod-08b` | `fe62305de304d598` |
| FPNet | `casmi26-fpnet-prodreal` | `f825a0db29982450` |

## Setup

**Inference:**
- Kaggle notebook, 2× T4, internet off, under the 9-hour limit.
- Attach the datasets listed in each notebook's `kernel-metadata.json` and run all cells.
- vLLM 0.20.1 is installed from the kernel source `wuliaokaola/casmi26-vllm-wheels`.

**Training and data building:**
- Hardware: Intel Core Ultra 9 285K (24 cores: 8 P + 16 E), 64 GB RAM, 1× NVIDIA RTX 5090 (32 GB), large data on a separate 1.6 TB HDD (simulation stores, training data and checkpoints use about 1.3 TB).
- OS: Ubuntu 24.04.5 LTS, NVIDIA driver 580, CUDA 12.9 (training env) / 13.0 (repo env).
- Needs [uv](https://docs.astral.sh/uv/) and a Rust toolchain; the training environment also needs nvcc and a C++ compiler (flash-attn, causal-conv1d).
- Each environment is pinned in `env/` (`uv pip freeze` of our machines). [env/setup.sh](env/setup.sh) installs them on a clean machine: it drops the machine-specific lock lines, installs the pins exactly (`--no-deps`), builds the Rust extension, makes `ms2smiles/` and the `casmi` package importable, and runs a self-check.

```
bash env/setup.sh repo            # .venv, Python 3.13: data building, evaluation, inference-side scripts
bash env/setup.sh train           # .venv-train, Python 3.12: LLM fine-tuning (ms-swift), GLACIER / ICEBERG simulation
CHECK=1 bash env/setup.sh all     # only resolve every pin against the package indexes
```

- Tested 2026-12-16 in a fresh clone: `repo` installed and passed the self-check; `train` was only resolution-checked.
- `env/requirements-venv479.lock.txt` is the original environment of the retrieval stack, used only for local replay; `setup.sh` does not install it. Its rdkit 2026.3.3 wheel comes from the Kaggle dataset `rdkit-2026-3-3-wheel`.

**Hard-coded paths.** The scripts were run on one machine and contain its absolute paths. To rerun them elsewhere, set your locations in [SETTINGS.json](SETTINGS.json) and run `python env/apply_settings.py` once (`--dry-run` lists the files first); it replaces these prefixes (training logs under `logs/` keep the original paths as a record and need no change):

| Path in the scripts | What it is | Replace with |
|---|---|---|
| `/home/ri/Dev/CASMI` | repository root; `data/` under it holds the competition files (`train.parquet`, `test.parquet`), `work/` local build outputs | your clone |
| `/home/ri/Dev/arc26/.venv` | the Python 3.12 training environment (directory name left over from an earlier competition) | `<clone>/.venv-train` from `bash env/setup.sh train` |
| `/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi` | the large data disk; the documents abbreviate `…/casmi/ms2smiles` as `$B` | a data directory of your own |
| `~/.cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots/2fc06364…` | base model Qwen3.5-0.8B | the same revision in your Hugging Face cache |

Sub-directories of the data disk that the scripts expect: `ms2smiles/` (GLACIER runs, simulation stores, e2e training data), `cont2prod_own/` (cont2prod rebuild), `team_yamada/cont2_prod_20261130/` (the cont2prod kit: the cont2 starting model = Kaggle dataset `casmi26-e2e-cont2-08b`, plus lists), `public_backup/datasets/<owner>__<slug>/` (downloaded public Kaggle datasets), `pubchem_np/`, `external/` (DreaMS SSL checkpoint, LOTUS), `iceberg/`, `midx2_repro/`, `local_eval/`, `kaggle_tt/` (built notebooks), `modelscope_cache/`. Each document says which step creates or downloads them.

The same replacement by hand, without SETTINGS.json:

```
cd <clone>
grep -rlI --exclude-dir=.git --exclude-dir=logs --exclude=README.md -e /home/ri/ -e /media/ri/ . | xargs sed -i \
  -e "s#/home/ri/Dev/arc26/.venv#$PWD/.venv-train#g" \
  -e "s#/home/ri/Dev/CASMI#$PWD#g" \
  -e "s#/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi#/path/to/data#g" \
  -e "s#/home/ri/.cache/huggingface#$HOME/.cache/huggingface#g"
```

**Side effects and assumptions.**
- The notebooks write only under `/kaggle/working`. If the e2e side fails, they still write a complete `submission.csv` from a fallback: library-cosine search in Pick 2, the rebuilt retrieval list in Pick 1 (see DELIVERY_README §6).
- `prep.py` writes to `work/` and creates it if missing. Nothing changes the competition files in `data/`.
- Data builders print their commands unless `GO=1` is set. They write to new output directories and refuse to overwrite the original run directories. Training runs write checkpoints into their own output directory.
- `env/apply_settings.py` edits files of the repository in place. Run it on a fresh clone.
- Training scripts assume one CUDA GPU; ours ran on one RTX 5090 (32 GB). Data building assumes enough disk on `DATA_DIR`. Some scripts pin CPU cores for the 285K layout (P-cores 0–7 for training, E-cores for labelling); change `taskset` on other CPUs.
- Sampling is seeded (`--seed 0`). Retraining is equal in distribution, not bit-identical (see REPRODUCIBILITY_DISCLOSURE.md).

**Kaggle guideline files.** At the top level: `requirements.txt` (exact versions of the main environment), `SETTINGS.json` (base paths), `entry_points.md` (commands for prediction, data preparation and training) and `directory_structure.txt` (`find . -type d`). The trained models are the Kaggle datasets in [FROZEN.md](ms2smiles/repro/final/FROZEN.md); their training arguments and loss curves are in `logs/training/`.

## License

- **Code:** MIT ([LICENSE](LICENSE)), the winner licence type of this competition (Rules 1.6 / 2.5a).
- **Model weights and derived assets (Kaggle datasets):** CC BY-NC 4.0. Every model was trained on the competition data, which is itself CC BY-NC 4.0, and Rules 2.5a exempts "input data or pretrained models with an incompatible license" from the open-source grant.
- **Exception:** the bundled RDKit wheel keeps RDKit's own BSD-3-Clause licence; it is marked "Other" on Kaggle, which offers no BSD option.

Third-party components (see [third_party/](third_party/README.md)) keep their own licences and attributions (in-file notices; summary in [LICENCE_NIST_AUDIT.md](ms2smiles/repro/final/LICENCE_NIST_AUDIT.md)).
