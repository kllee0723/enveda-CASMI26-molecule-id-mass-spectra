# Direct mix2: streamlined recipe (2026-12-15)

Script: [direct_mix2.sh](direct_mix2.sh). By default it only does a dry run and prints the commands; set `GO=1` to actually execute.

## Why streamline

The original training chain of mix2 has 12 stages (v4 … v13g → mix2); some intermediate data and checkpoints have been deleted, and the chain also contains many historical detours:
- the first 5 stages trained with bf16 parameters, so weight updates were inefficient;
- stage 6 switched to the small vocabulary midway;
- only stage 7 switched to fp32.

A full replay takes 53 GPU hours, and the v4 ICEBERG PubChem-NP simulated spectra would first have to be regenerated.

**This is a "re-derivation", not an "exact replay".** Both are delivered in the reproduction materials:
- the scripts of every stage of the original chain, see [REPRODUCE_E2E_MIX.md](../REPRODUCE_E2E_MIX.md) §4–§7, which describe faithfully what was done at the time;
- this recipe, together with its measured difference from the original mix2, as evidence that "following this reproduces the result within a reasonable difference".

## Cumulative totals of the original chain up to mix2 (REPRODUCE_E2E_MIX.md §4 and training logs)

| Stage | Steps | BS | Rows | LR | Precision | GPU time |
|---|---|---|---|---|---|---|
| v4 | 139,730 | 12 | 1,676,760 | 3e-5 | bf16 | ≈ 5.9 h |
| v5 | 180,436 | 12 | 2,165,232 | 3e-5 | bf16 | 7.1 h |
| v5ff (using ckpt-60000) | 60,000 | 12 | 720,000 | 1e-5 | bf16 | 2.9 h |
| v6ff60 | 176,517 | 12 | 2,118,204 | 1e-5 | bf16 | 7.8 h |
| v7ff | 56,397 | 12 | 676,764 | 1e-5 | bf16 | 2.6 h |
| Small-vocabulary conversion | – | – | – | – | – | – |
| v7fp32 | 14,167 | 12 | 170,004 | 1e-5 | fp32 | 0.6 h |
| v9 | 88,259 | 24 | 2,118,216 | 1e-5 | fp32 | 5.9 h |
| v10b | 84,687 | 24 | 2,032,488 | 5e-6 | fp32 | 5.5 h |
| v11r | 10,979 | 24 | 263,496 | 5e-6 | fp32 | 0.7 h |
| v12f | 2,799 | 24 | 67,176 | 5e-6 | fp32 | 0.2 h |
| v13g (using ckpt-100000) | 100,000 | 24 | 2,400,000 | 5e-6 | fp32 | 6.4 h |
| mix2 (using ckpt-129000) | 129,000 | 24 | 3,096,000 | 1e-5 | fp32 | ≈ 7.5 h |
| **Total** | **1,042,971** | | **17,504,340** | | | **≈ 53 h** |

Of these, the bf16 stages account for 7.36 M rows (42%) and the fp32 stages for 10.15 M rows.

## Streamlined recipe

| Step | Content | Scale | Estimated time |
|---|---|---|---|
| 0 | Convert the base model Qwen3.5-0.8B (HF snapshot 2fc06364) to the small vocabulary with the existing small_vocab2 mapping (`small_vocab.py convert`). The tokenizer is byte-identical to that of all submitted models; check with `cmp`. | – | Minutes |
| A | **Historical stage**: merge the training files of the existing fp32-era stages, shuffle once (seed 2026), train for 1 pass only. Filter by the 2,091 evaluation structures of mix2; 0 rows are expected to be filtered out. fp32 + bf16 autocast, LR 3e-5, BS 24. | 8,156,466 rows ≈ 339,853 steps | ≈ 20 h |
| B | **mix2 stage**: exactly as original stage 13: build data with `build_mix2_data.sh`, LR 1e-5, BS 24, cosine schedule set for 2 epochs, stop at step 129,000, as originally. | ≈ 2.07 M rows/epoch | ≈ 7.5 h |
| E | Evaluate the end point of A, the directly trained mix2, and the original mix2 (Kaggle copy), all three with the same commands as chain3.sh (`eval_ff.py` plus `canon_mix.py eval`, instr_v3 fold-0 validation set). | – | ≈ 1 h |

The 5 files merged in stage A are train_v9_mix, train_v10_mix, train_v11r_mix, train_v12f_mix, train_v13g_mix. They are all already in the "formula first, half canonical and half random SMILES" format.

**About 28 GPU hours in total versus about 53 hours for the original chain; about 11.30 M training rows versus 17.50 M for the original chain.**

**What was removed and why it can be removed**:
- The removed part is the bf16-era v4 to v7ff. Their data sources all appear in the later v9, v10 and v13g: the same structures, with rows resampled or reformatted (ICEBERG sim2 / sim1raw, COCONUT, v2-series real spectra).
- So the v4 ICEBERG PubChem-NP simulated spectra no longer need to be regenerated.

**Known differences from the original chain**:
- The original chain was curriculum-like: old data first, the pure real-spectrum stages (v11r, v12f) late, and v13g last. Stage A instead shuffles everything once.
- The LR originally decreased in steps 3e-5 → 1e-5 → 5e-6; now it is a single cosine schedule.
- The COCONUT block of stage B: either re-simulated with the recovered 11-08 weight map (`build_mix2_data.sh`, `COCO_SRC=orig`) or replaced by C production-version simulated spectra (`COCO_SRC=v5final`), as in a replay of the original chain.

## Acceptance criteria

- Primary metric: paired comparison of MRR between the directly trained mix2 and the original mix2 on the same validation set.
  - If the lower bound of the 95% CI of the difference is ≥ −0.02, continue with training mix3 and mix4.
  - The fold-0 validation set has 500 molecules, and the MRR standard error of a single model is about 0.015, so a paired comparison is required.
- Secondary metric: eval v3 far subset. The original mix2 recorded 0.217 at the time (task_archive_2026-11-19.md).
- If the criteria are not met: train a 2nd pass of stage A (about +20 h), or restore part of the curriculum order, i.e. first train v9+v10, then v11r+v12f+v13g.

## Afterwards

Directly trained mix2 → mix3 (`build_mix3_data.sh`, RESIM=1 redoes the GLACIER prod_e6 simulations) → mix4 (`build_mix4_data.sh`) → mix5 / mix4prod.

Final acceptance: put the rebuilt mix4prod and mix5 into own2 for local evaluation and compare with the original models.
