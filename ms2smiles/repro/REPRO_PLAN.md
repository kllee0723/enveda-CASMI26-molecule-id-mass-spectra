# Reproduction plan (from 2026-12-15; goal: deliver all materials within 1–2 weeks)

The hosts' requirements are in [final/FROZEN.md §4](final/FROZEN.md). Key points:
- **What is delivered**: the code of the "winning Submission", i.e. ownnmr9 (private 0.486); own2 is a subset of it.
- **Content**: must include training code, inference code and a description of the compute environment.
- **Coverage**: every intermediate artifact actually used (checkpoints, feature tables, candidate tables, simulated spectra) needs generation code and compliant data. We read the hosts' forum replies as saying that results within a reasonable delta are enough and bit-exact reproduction is not required (our reading, not confirmed for this package).
- **NIST**: the ban also covers these intermediate artifacts.
- **Deadlines**: reply within 1 week of the winner email, return the files within 2 weeks, and fix issues within 1 week if the review finds any.

## 0. Principles

- **The bar is "reproducible", not "we have already re-run it"**:
  - Every artifact must be traceable to the code that produced it, its input data (or code that can regenerate that data), and run records.
  - For artifacts that meet this, we only do a **script smoke test** (a few hundred steps per stage), to confirm that reviewers following the steps will not get stuck.
- **Actual retraining only where there is a real gap**: where data or weights have been deleted and the recipe has to be rebuilt. The purpose of the actual run is to give the delta against the original artifact.
- **Verify module by module**: each artifact is reproduced from the inputs recorded at the time, e.g. e2e uses the original GLACIER weights and simulated spectra. We do not chain "retrain upstream → re-run everything downstream", to avoid stacking deltas.
- **Record truthfully**: every place that was rebuilt or re-derived, rather than replayed as-is, must be marked.
- **Reference for checking**: always the code actually embedded in the notebooks (the frozen copies in [final/](final/)), not the repository HEAD.

## 1. Scope and current state

| Artifact | Used in | State of records | Handling |
|---|---|---|---|
| e2e **before mix2** (v4 … v13g, stages 1–12) | upstream of the mix series | see §2.1 | documentation is enough, no retraining |
| e2e **mix2 → mix3 → mix4 / mix5 → mix4prod** | own2 / nmr9 | mix2 and mix3 data deleted; mix3 and original mix2 weights exist only as Kaggle copies | **actual rebuild** (§2.1) |
| e2e main model **r5lprod** (DreaMS line) | own2 / nmr9 | train.jsonl, checkpoint, original scripts, args.json and logs of every stage are present | documentation is enough + smoke (§2.4) |
| e2e **cont2prod** (retrained by us following the teammate's recipe, fe62305d) | own2 / nmr9 | training records exist but not written up | add documentation (§2.5) |
| **FPNet** production_real (f825a0db) | own2 / nmr9 | only 1 intermediate file missing (base continued-training starting point) | documentation is enough + smoke (§2.3) |
| **GLACIER** ft_C_prod (4f347c4e) | simulated spectra (mix4 and later, DreaMS, FPNet); GLACIER term at inference | weights of all 11 stages of the chain are present; a few manual steps and a wall-clock stop | **actual retraining** (§2.2) |
| **GLACIER** prod_e6 (e6 + npex A+B ×20) | simulated spectra for mix3 | weights present, documentation to be confirmed | add documentation, together with §2.2 |
| **GLACIER** 11-08 base2 + per-adduct specialist models | npex simulated spectra for mix2 (v13g_npex05, data still present) | to be confirmed | add documentation (§2.2) |
| ICEBERG / GLACIER public MassSpecGym weights | simulated spectra for early e2e | public; allowed by the hosts' post 761105 | only cite the source |
| Data artifacts: pubchem-formula-count, popularity-prior (rebuilt version), vllm-compile-cache, extlib-gnps-full, massbank, rdkit wheel, tt-assets, tt-glc, fp-libsearch | own2 / nmr9 | some lack documentation | add documentation (§2.6) |
| midx side (used only by nmr9): v4g, spectrum-model-v1, fold-safe-fpnet, np-knowledge-table, scorer-v2, ranktrain, midx2-iceberg, eng2-fast / rs | nmr9 | see midx2_deps.md; some lack documentation | add documentation (§2.6) |
| Mounted but not used for prediction: dreams12v10, cont2-08b (sha assertion only), fpnet-rank | nmr9 (fpnet-rank mounted by both) | – | an explanation in FROZEN.md §5 is enough |

## 2. Plan per module

### 2.1 e2e Qwen line

**Before mix2 (stages 1–12): documentation is enough.** Details in [REPRODUCE_E2E_MIX.md](../REPRODUCE_E2E_MIX.md) §4–§7.
- **Training data**:
  - The training files of v6ff60, v7ff, v7fp32, v9, v10b, v11r, v12f and v13g are all present.
  - The v2, v2b and COCONUT simulated spectra used by v4 were exactly recovered from train_v7_ff on 12-15 ([recover_v3set_from_v7ff.py](recover_v3set_from_v7ff.py), output in `$B/repro_e2e/stage1/`).
  - sim2_rows can be rebuilt from the surviving raw ICEBERG shards.
  - pubchem_np_sim can be re-simulated from the surviving structure lists with the public ICEBERG weights and sim_iceberg.py.
- **Checkpoints**: small_vocab2/q08b_v7ff_sv2 (after stage 6) and **v13g ckpt-100000** (the starting point of mix2) are both present.
- **Scripts and logs**: the scripts of stages 1–12 have all been recovered (`repro/recovered/`); the training logs are all present.
- **To do**: add how the stage 1–3 data are rebuilt (inverse formula-first, sim2_rows, ICEBERG re-simulation) to REPRODUCE_E2E_MIX.md §5 and §8.

**mix2 and later: actual rebuild, starting from the surviving v13g ckpt-100000, strictly following the original recipe.**

**Scope decision (12-15, the team lead): the actual rebuild stops at mix2, after its paired evaluation.** mix3 → mix4prod are covered by documentation ([REPRODUCE_E2E_MIX.md](../REPRODUCE_E2E_MIX.md)); steps 2–6 below stay as the recipe for anyone who continues the chain.
1. **mix2**:
   - `build_mix2_data.sh`, about 1 h CPU. The npex block uses the surviving v13g_npex05; the COCONUT block is re-simulated by default with the recovered 11-08 weight map (plan verified identical on 12-16; adds ~1.7M GLACIER spectra); `COCO_SRC=v5final` replaces it with C production simulated spectra (used by the 12-15 run).
   - Training: LR 1e-5, BS 24, cosine schedule set for 2 epochs, stop at step 129,000, about 7.5 h.
   - **Paired evaluation against the original mix2** (done 12-16): paired MRR@25 vs the original mix2 (Kaggle copy) on fold-0 eval v3 (645 unseen molecules, 64 samples): −0.003, 95 % CI −0.022 to +0.016 (built with `COCO_SRC=v5final`).
2. **mix3**:
   - **Simulated spectra are not re-simulated but restored from FPNet's packed data** (verified 12-15). `fpnet_sim2/work` was packed from sim2 on 11-11 05:28, before the Na / formate re-simulation at 12:26 and before mix3 training started at 06:30; it holds 6,764,323 spectra over 10 adducts, i.e. the original mix3 spectra.
   - Compared with it, `fpnet_sim3` matches spectrum by spectrum for 8 adducts, but [M+Na]+ and formate are new spectra, so fpnet_sim3 cannot be used.
   - Restoration method: take the square root of the intensities (GLACIER's maximum is 1), m/z to 4 decimals, written back into the cache format cache_rows.py can read.
   - The information loss does not affect training rows: the removed small peaks are below cache_rows' threshold of 0.1, and spectra with fewer than 3 peaks are dropped by cache_rows anyway.
   - Remaining differences: peaks more than 2 Da above the precursor are removed, the FPNet hold-out set has 17 more structures than the exclusion table, and m/z is float32.
   - Data source: `fpnet_sim2.tar.zst`, already extracted to `$B/repro_e2e/fpnet_sim2_x/`.
   - ✅ 12-15 restoration script written: [restore_sim2_from_fpnet.py](restore_sim2_from_fpnet.py) (sqrt intensity restoration, m/z to 4 decimals, writes `shard_0.jsonl` per adduct directory, and generates `plan_sorted.jsonl` / `structures.jsonl`).
     Count check passed (`--count_only`, a few minutes CPU): of the 1,214,154 structures in the npex plan, 1,208,299 matched (99.5%), 5,033,034 spectra; coconut 391,386 → 386,741, 1,731,289 spectra;
     **the two sum to 6,764,323 = the total number of simulated spectra in the package; the partition is complete with nothing left over**. Writing to disk (a dozen-odd GB) waits until mix2 training has finished, to avoid competing with training for the HDD.
   - Then about 1 h CPU to build rows → train starting from the rebuilt mix2, about 4.6 h → compare with the original mix3 on Kaggle.
   - Fallback: `build_mix3_data.sh RESIM=1`, re-run the GLACIER prod_e6 simulation, about 3.5 h.
3. **mix4**: `build_mix4_data.sh` (about 1 h CPU, uses the surviving sim3_v5final) → train starting from the rebuilt mix3, about 4.6 h → compare with the original mix4.
4. **mix5**: `build_mix5_data.sh` → train starting from the rebuilt mix3, about 7.8 h.
5. **mix4prod**: `mix4prod_data.sh`, all data present → train starting from the rebuilt mix4, about 5 h.
6. **Final acceptance**: swap the rebuilt mix4prod and mix5 into own2, run local evaluation (evalA / evalB), and compare with the original models.

**Evaluation method**: at every step, as in chain3.sh, use `eval_ff.py` plus `canon_mix.py eval` for a paired comparison on the instr_v3 fold-0 validation set. Continue if the lower bound of the 95% CI of the delta is ≥ −0.02.

**Subtotal about 34 GPU h** for the whole chain (about 8 h for mix2 alone).

**Fallback**: [DIRECT_MIX2.md](DIRECT_MIX2.md), training mix2 directly from the base model, about 28 h. Only used if the explanation of the original chain is not accepted, or if independent evidence "not depending on the v13g checkpoint" is needed.

### 2.2 GLACIER (actual retraining)

- Full chain in the "Rebuild order" of REPRODUCE_GLACIER.md:
  - MAGMA labelling: CPU, about 4–8 h at depth 3, about 12 h at depth 4;
  - base chain: about 20 h GPU;
  - e6: about 4 h;
  - mce to C production: about 8 h.
  - **Total about 32 GPU h, plus about 20 CPU h.**
- **Acceptance**: compare every stage on the original validation set (group A cosine); in addition, sample 10,000 structures and compare the cosine similarity of spectra simulated by the new and old weights.
- **Known gaps**: G1 is mce4 stopped by a wall-clock budget; G3 and G4 are several manual steps.
- **Documentation to add**:
  - the fine-tuning record of prod_e6 (used for mix3);
  - the training record of the 11-08 base2 plus per-adduct specialist models (used for mix2's npex simulation).
  - First check GLACIER.md and task_archive, then write up whatever is missing.
- The simulator itself is public (ms-pred, commit 708148c2a8eb); it only needs to be cited.
- **Scheduling**: MAGMA labelling runs on CPU first and can run in parallel with e2e training; the GPU part is scheduled after §2.1.

### 2.3 FPNet: documentation is enough + smoke

- Records: the commands, logs and artifacts of every stage are present ([REPRODUCE_FPNET.md](../REPRODUCE_FPNET.md)).
- The only gap: base's continued-training starting point oldab5h_s20000 has been deleted. The documentation already states the substitute: train from scratch for the full 245,823 steps, with the same data and step count.
- **Smoke**: run each stage of [fpnet_prodreal_pipeline.sh](fpnet/fpnet_prodreal_pipeline.sh) and make_prio_rows.py for a few hundred steps each, about 30 minutes GPU.
- **Note**: fpnet_clean and fpnet_sim3 are being compressed (compress_1215.sh); the parts used must be decompressed before the smoke test.
- **Work that can be handed to Yamada (teammate)**: an independent review reading only the documentation, without our verbal explanations, pointing out what is unclear or where steps are missing. This is closest to how the hosts will review, and needs no data transfer. FPNet's data dependencies are about 150–180 GB, not suitable for handing over for a re-run.

### 2.4 DreaMS line (r5lprod): documentation is enough + smoke

- Records: r1 → r2 → rw → r4 → r5l → r5lprod; for every stage the train.jsonl (original file or zstd-compressed), checkpoint, original script, args.json and logs are present, and the parent–child relations can be checked level by level ([REPRODUCE_DREAMS.md](../REPRODUCE_DREAMS.md) §4).
- **Smoke**: rebuild_dreams08b_lineage.sh has only had a syntax check. Run the r5lprod segment for a few hundred steps, about 15 minutes GPU.
- **Documentation to add**:
  - G3: the CE-fill model v4u that generated the 80 eV supplementary spectra has been deleted; its outputs are still present. Must state clearly that it can be regenerated by retraining with cefill_train.py plus train.parquet.
  - G7: the validation script for the DreaMS port is missing; add a short validation note.
- G10 (licence) is resolved: the hosts allow CC-BY-NC, see FROZEN.md §4.

### 2.5 cont2prod

- ✅ 12-15 documentation done: [REPRODUCE_CONT2PROD.md](../REPRODUCE_CONT2PROD.md) (starting point, 3-1…3-5 data construction, training parameters, validation, 5 gaps); the step scripts are collected in [cont2prod/](cont2prod/).
- **To do**: smoke (one seed of 3-1 for a few hundred rows + training for a few hundred steps).

### 2.6 Data artifacts and the midx side (R3, mainly documentation)

- ✅ 12-15: six items — pubchem-formula-count, popularity-prior, midx2-glacier / -iceberg, eng2-fast, eng2-rs, vllm-compile-cache — written into [REPRODUCE_ASSETS.md](../REPRODUCE_ASSETS.md); the "missing" entries in FROZEN.md §3 are cleared to zero.
- **midx side**: check the generation code item by item against midx2_deps.md, focusing on the rebuild of v4g, scorer-v2 (corresponding to the V80 training suite), midx2-iceberg and eng2-fast / rs.
- ✅ **NIST / licence audit (R6) done 12-15**: [final/LICENCE_NIST_AUDIT.md](final/LICENCE_NIST_AUDIT.md) (full census of ingest_lib in train.parquet, disk-wide search for `*nist*` files, explanation of each of the three "NIST" hits, licence table for structure libraries / simulated spectra / pretrained weights / software, remaining items). Conclusion: no stage of either submission contains NIST spectra, NIST-trained models or NIST-derived tables.

## 3. Deliverables (R4 / R8 / R9)

- One reproduction document per module: keep the existing REPRODUCE_*.md and add the deltas measured in this round and the smoke results.
- One overall README:
  - environment: GPU, CUDA, Python, package versions;
  - the complete flow from data to submission;
  - the sha256 of every artifact, and an explanation of what is mounted but not used for prediction.
- Code repository: MIT licence, untracked files cleaned up ([submission repository](../../README.md)); visibility at delivery is decided by the team lead.
- The two frozen notebooks and the list of dataset versions: [final/](final/).
- **Kaggle Solution Writeup (2nd place)**:
  - 1st place (MarvinTMB, published 12-15) used a short article: mainly methodology and trade-offs, with technical details in a public GitHub repository.
  - We prepare two layers:
    - **public writeup** (English): core ideas and trade-offs, with a public vs private comparison;
    - **technical description for the hosts** (Rules 2.5b): architecture, preprocessing, losses, training details, hyperparameters, plus a link to and explanation of the reproduction repository.
  - Publishing the writeup and the public repository is an external release and **needs the team lead's approval every time**. Since 12-15 all our Kaggle datasets, e2e models included, are public.
