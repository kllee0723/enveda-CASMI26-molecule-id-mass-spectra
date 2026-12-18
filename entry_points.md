# Entry points

This is a Kaggle code competition. **Prediction** is done by two Kaggle notebooks, which load the trained models from Kaggle datasets. **Training** is a chain of local scripts, one chain per model, each described in a reproduction document.

Paths: local scripts contain our machine's paths; set yours in [SETTINGS.json](SETTINGS.json) and run `python env/apply_settings.py` once (README → Setup). Environments: `bash env/setup.sh repo|train` (README → Setup).

## 1. Prediction (no training needed)

The submissions are frozen in [ms2smiles/repro/final/](ms2smiles/repro/final/):

| Submission | Notebook | Kaggle kernel | Private / public |
|---|---|---|---|
| Pick 1, fusion | `ownnmr9_fusion/casmi26-fusion-midx2-ownnmr9.ipynb` | `wuliaokaola/casmi26-fusion-midx2-ownnmr9` v2 | 0.486 / 0.551 |
| Pick 2, e2e alone | `own2_e2e/casmi26-e2e-r18r-r5m4pgfc-own2.ipynb` | `wuliaokaola/casmi26-e2e-r18r-r5m4pgfc-own2` v3 | 0.483 / 0.551 |

1. On Kaggle, open the kernel (or upload the notebook with its `kernel-metadata.json`). The datasets listed in it are attached. Choose 2× T4 with internet off, and run all cells.
2. Input: the competition's `test.parquet` as mounted by Kaggle. Kaggle substitutes the private test set when the notebook is submitted.
3. Output: `/kaggle/working/submission.csv`, with 25 ranked candidate SMILES per test molecule. Run time is about 8.7 h for Pick 1 and 4.7 h for Pick 2.
4. Check that the notebooks are the submitted ones: `(cd ms2smiles/repro/final && sha256sum -c SHA256SUMS)`. At run time, each notebook also asserts the sha256 of the five model checkpoints and of the frozen pipeline.

To read the code the notebooks run, `python ms2smiles/decode_nb.py <ipynb> <outdir>` writes out the embedded modules. The driver is `e2e/run_e2e18.py`.

## 2. Data preparation

```
python prep.py        # data/train.parquet -> work/meta.parquet, work/peaks.npz, work/structs.parquet
```

Every builder that reads real spectra reads these files. The external libraries and structure databases are listed in [ms2smiles/repro/final/DELIVERY_README.md](ms2smiles/repro/final/DELIVERY_README.md) §7. Each document below names the inputs of its step.

## 3. Training, in dependency order

Each step names its scripts. The documents give the exact commands, inputs, hardware times, and gaps (the points where a rebuild cannot be byte-identical). The scripts default to new output directories and do not overwrite the originals. Data builders under `ms2smiles/repro/` print their commands as a dry run unless `GO=1` is set.

| # | Model | Document | Scripts | GPU time (RTX 5090) |
|---|---|---|---|---|
| 1 | GLACIER forward model `ft_C_prod.pt`, and the simulated-spectrum stores | [REPRODUCE_GLACIER.md](ms2smiles/REPRODUCE_GLACIER.md) | `ms2smiles/repro/glacier/00_env.sh` … `07_simulate_stores.sh`, run in order | ~47 h, plus ~16–20 h CPU for fragment labelling |
| 2 | FPNet `production_real` | [REPRODUCE_FPNET.md](ms2smiles/REPRODUCE_FPNET.md) | `STAGE=all bash ms2smiles/repro/fpnet/fpnet_prodreal_pipeline.sh` | see document |
| 3 | Main e2e model, DreaMS encoder (`dreams08b-r5lprod`) | [REPRODUCE_DREAMS.md](ms2smiles/REPRODUCE_DREAMS.md) §10 | `NEWB="$BUILD_ROOT/dreams" STAGES="r1 r2 prod rw r4 r4prod r5l r5lprod" bash ms2smiles/repro/dreams/rebuild_dreams08b_lineage.sh` | ~125 h |
| 4 | e2e `mix4prod`, `mix5` (and their parents `mix4`, `mix3`, `mix2`) | [REPRODUCE_E2E_MIX.md](ms2smiles/REPRODUCE_E2E_MIX.md) §7 | one builder per model, then its training run; ordered commands below the table | ~5 h (`mix4prod` from `mix4`) to ~25 h (whole chain from `mix2`) |
| 5 | e2e `cont2prod` | [REPRODUCE_CONT2PROD.md](ms2smiles/REPRODUCE_CONT2PROD.md) | `ms2smiles/repro/cont2prod/step31_real.sh` → `step32_ab.sh` → `step33_replay.sh` → `step34_35.sh` (`step35_train.sh` = training) | ~4.7 h |
| 6 | Other data assets (formula counts, popularity prior, GLACIER / ICEBERG packages, Engine 2 files, vLLM compile cache) | [REPRODUCE_ASSETS.md](ms2smiles/REPRODUCE_ASSETS.md) | named per asset | small |
| 7 | Retrieval side of Pick 1 (rebuilt public stack, midx2) | [midx2.md](midx2.md), [midx2_deps.md](midx2_deps.md) | per-dataset folders in `ms2smiles/repro/midx2_datasets/` | see document |

Row 4, in dependency order. Each model starts from its parent's checkpoint, and each builder prints the training parameters (the original `args.json`) at the end. Start at the first model whose parent checkpoint you have: the Kaggle copies of mix3 / mix4 can serve as parents.

```
BUILD_ROOT=/path/to/new/builds   # an empty directory of your own (set it before the commands of §3)
GO=1 OUT="$BUILD_ROOT/mix2" bash ms2smiles/repro/build_mix2_data.sh          # then ms2smiles/train.sh, 2 epochs from v13g checkpoint-100000, stop at step 129,000
GO=1 RESIM=1 OUT="$BUILD_ROOT/mix3" bash ms2smiles/repro/build_mix3_data.sh  # then ms2smiles/train.sh from mix2 checkpoint-129000
GO=1 OUT="$BUILD_ROOT/mix4" bash ms2smiles/repro/build_mix4_data.sh          # then ms2smiles/train.sh from mix3 checkpoint-78744
GO=1 OUT="$BUILD_ROOT/mix5" bash ms2smiles/repro/build_mix5_data.sh          # then the training command of logs/e2e_mix5/run.sh, from mix3 checkpoint-78744
bash ms2smiles/repro/recovered/mix4prod_data.sh                              # then logs/e2e_mix4prod/train.sh from mix4 checkpoint-78556
```

Model training uses `ms2smiles/train.sh` (ms-swift `sft`, model plugin `ms2smiles/model_spec.py`). Each final model's arguments (`args.json`) and step-wise loss (`logging.jsonl`) are in `logs/training/`.

## 4. From trained models to a submission

The trained weights go into Kaggle datasets with the same file layout as the shipped ones. For example, `ms2smiles/repro/dreams/stage_kaggle_dreams_dataset.sh` builds the layout of the DreaMS model. [FROZEN.md](ms2smiles/repro/final/FROZEN.md) lists every dataset and its version. Point the notebooks of §1 at those datasets. The runtime sha256 assertions will fail for retrained weights, because GPU training is not bit-deterministic, so remove or update them.
