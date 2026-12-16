# Reproducing FPNet (spectrum → fingerprint model) in the CASMI 2026 submissions

Written 2026-12-11 for the competition hosts' reproducibility requirement: reproducible from code plus permitted data, intermediates included, and no NIST. Every claim cites a source. **[V]** means verified present on disk or in a built notebook on 12-11. **[I]** means inferred, usually from code reading or notes, without re-running anything. Nothing was re-trained or re-hashed for this document, and large files were only checked with `ls`/`stat`.

**Updated 2026-12-15 to the frozen final submissions** (`ms2smiles/repro/final/FROZEN.md`): fusion `casmi26-fusion-midx2-ownnmr9` v2 (private 0.486) and e2e-alone `casmi26-e2e-r18r-r5m4pgfc-own2` v3 (private 0.483). The shipped FPNet checkpoint is unchanged (production_real, sha `f825a0db…`); §1 was re-checked in the decoded drivers of both notebooks (`ms2smiles/decode_nb.py`; "l." = decoded `run_e2e18.py` of ownnmr9, own2 embeds the same driver).

Path shorthand:
- `C` = `/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi` (HDD)
- `F` = `C/fpnet_oldsim_b` (the run directory of the shipped model)
- `PB` = `C/public_backup/datasets` (local byte copies of public Kaggle datasets)
- `KT` = `C/kaggle_tt` (built notebooks)
- The repo root is `/home/ri/Dev/CASMI`.

Related docs:
- [FPNET.md](FPNET.md): the design reference.
- [REPRODUCE_GLACIER.md](REPRODUCE_GLACIER.md): the GLACIER simulator that made the simulated training spectra.
- [REPRODUCE_E2E_MIX.md](REPRODUCE_E2E_MIX.md) and [REPRODUCE_DREAMS.md](REPRODUCE_DREAMS.md): the e2e generators.

Reconstructed scripts are in [repro/fpnet/](repro/fpnet/).

---

## 1. What ships

### 1.1 Our FPNet: one checkpoint, two uses

| Item | Value | Source |
|---|---|---|
| Kaggle dataset | `wuliaokaola/casmi26-fpnet-prodreal` (licence CC0-1.0 at upload; CC BY-NC 4.0 since 12-15, see FROZEN.md §4) | [V] `C/kaggle_fpnet_prodreal/dataset-metadata.json` |
| File | `fpnet_rank_prodreal.pt`, 198,791,720 bytes | [V] `ls -la C/kaggle_fpnet_prodreal/` |
| sha256 pin | `f825a0db299824509f9f15229a9010e1e8960beca6ca8b21a8ffe304628cddb2`, asserted at run time | [V] `KT/nb_e2e_r18r_r5m4p/run_e2e.py` l.180-183; fusion notebook `KT/nb_fusion_d24m3pi_m0531vlv_smoke/*.ipynb` cell 3; builders [make_nb_e2e_fpprod.py](make_nb_e2e_fpprod.py) l.9, [make_nb_fusion_fpprod.py](make_nb_fusion_fpprod.py) l.12, [make_nb_fusion_cont2.py](make_nb_fusion_cont2.py) l.14 |
| Origin | `F/production_real/fpnet_rank_final.pt` (same size, copied 11-24 23:35) | [V] `ls -la F/production_real/` and `F/production_real.out`. [I] byte identity: not re-hashed, by design |
| Same dataset, version 2 (11-26) | `lib_bits.npy` (227,961,414 B), `lib_keys.json` (178,234 keys), `lib_forms.json`: 10k-fingerprint cache of the timsTOF library structures | [V] `C/kaggle_fpnet_prodreal_v2_upload.log`; `ls`; key count read 12-11 |
| Architecture | Public FPNet code, `casmi.fpnet`: 8 layers, d 512, 49,686,780 parameters, output 10,226 logits, one per bit of the "10k fingerprint" | [V] `F/train_oldab2ep.log` ("parameters 49686780", "nbits 10226"); [FPNET.md](FPNET.md) §0 |

Where it is used, verified in the notebooks as built:

| Submission | Public LB | FPNet use | Source |
|---|---|---|---|
| **Final** fusion `casmi26-fusion-midx2-ownnmr9` v2 | public 0.551 / private 0.486 | The two uses described in the r18r-r5m4p row below (candidate arm + gated f·z term), inside the embedded e2e driver: sha assert l.248-251, `FP_W, FP_EPOCHS, FP_GATE = 1.0, 0, 0.3`, `FPA = None`, `PYTHONHASHSEED=0` | [V] decoded 12-15 |
| **Final** e2e-alone `casmi26-e2e-r18r-r5m4pgfc-own2` v3 | public 0.551 / private 0.483 | Same driver, same settings and sha assert | [V] decoded 12-15 |
| *Earlier (12-11 check, not selected):* e2e-alone `casmi26-e2e-r18r-r5m4p` (best e2e-alone, 12-11) | 0.544 | (1) `fp_query_z.py`: query z vector, then the PubChem candidate arm (top 300 by f·z within the top-3 formulas, unioned with the 10k-fingerprint top 100). (2) `fpnet_tt_kaggle.py --epochs 0`: f·z for every candidate, added to the final key as `1.0 · z(FPNet)`, only for molecules whose top-1 e2e share is ≤ 0.3 | [V] `KT/nb_e2e_r18r_r5m4p/run_e2e.py` l.197 (`FP_W, FP_EPOCHS, FP_GATE = 1.0, 0, 0.3`), l.224-226, l.405-410; LB from our internal work log (12-11) |
| *Earlier, not selected:* fusion `casmi26-fusion-d24m3pi-m0531vlv` | 0.569 | Same two uses inside the embedded e2e driver (lzma+base85 payload), with the same settings | [V] payload decoded 12-11: `FP_W, FP_EPOCHS, FP_GATE = 1.0, 0, 0.3`; same sha assert; also asserts the 3 `lib_*` files exist. LB 0.569 from our internal work log (12-11) |

**No test-time training ships.** `FP_EPOCHS = 0` in both notebooks [V], so the checkpoint above scores the candidates directly. Online fine-tuning was switched off on 11-23 because it brought no gain (internal LB log, 11-23: v6b-nott 0.472 vs v6b 0.470). The `lib_*` files therefore do not affect scores [I]. They are still needed because the fusion cell asserts they exist [V]. The fine-tune path (`--epochs > 0`, library neighbours, LR 3e-6) is described in [FPNET.md](FPNET.md) §4 and is not part of the final solution.

**What runs at inference** is the source embedded in the notebooks, not the repo files:
- `FPTT_SRC` is the embedded copy of `fpnet_tt_kaggle.py`. It differs from repo HEAD: HEAD has a `--neg` option and loads the library only when `--epochs > 0`. It also differs from commit `fa2bdb4`. [V] diff 12-11.
- `FPZ_SRC` is byte-identical to [fp_query_z.py](fp_query_z.py). [V]
- Both strings are identical (same sha256) in the e2e-alone and fusion notebooks. [V]
- To get them back verbatim, use [repro/fpnet/extract_shipped_fpnet_src.py](repro/fpnet/extract_shipped_fpnet_src.py).

Both subprocesses run with `PYTHONHASHSEED=0` [V] (`run_e2e.py` l.226 and l.410).

### 1.2 Attached but not read by any code path

| Dataset | Content | Status |
|---|---|---|
| `wuliaokaola/casmi26-fpnet-rank` | `fpnet_rank_sim3_final.pt`, the previous FPNet, plus the same `lib_*` cache | [V] Still in `dataset_sources` of both final notebooks (re-checked 12-15: 0 code references in own2 and ownnmr9). No path reference outside header text (grep of `run_e2e.py` and the decoded fusion payloads). Its lineage is in §6 |
| `wuliaokaola/casmi26-fp-libsearch` | "F2" fingerprint model and `fp_predict.py` | [V] `FPA = None  # (11-17) F2 off` (`run_e2e.py` l.70; same in the fusion payload), so the F2 step never runs. *12-15, final notebooks:* `FPA = None` in both, and the only consumer `fp_predict.py --assets FPA` sits under `if FPA:`. No glob in either decoded notebook (e2e driver and all frozen midx cells) matches this dataset's generic file names (`model.pt`, `config.json`, `spectra.py`, `features.py`, `infer.py`, `model.json`, `train_fp.py`) without a dataset-name filter → mounted but not read (open item closed) |

### 1.3 FPNet-like models in the submission that are not ours (out of scope, flagged)

- *12-11 state (m0531vlv):* the fusion's midx engine loaded `fpnet_fold0.pt` from `dmitriigluzdov/casmi26-fold-safe-fpnet` and several third-party "scorer" datasets (jnliang, ishankarnick, sanpier, bgunshui).
- **Final ownnmr9 (12-15):** every mounted dataset is ours (`wuliaokaola/`, FROZEN.md §3). The midx engine loads `fpnet_fold0.pt` from `wuliaokaola/casmi26-midx2-fold-safe-fpnet` (frozen cells f26 / f54), our retrain of the public fold-safe recipe: split rebuilt row by row (55,367 rows identical), `fp_bits` byte-identical, fold-0 retrain hold MRR 0.7875 vs original 0.7898. Provenance in [../midx2_deps.md](../midx2_deps.md) row 9 and [../midx2.md](../midx2.md). It is a different model from the FPNet of this document and is not used by the e2e side.
- The 12-11 forum check found that some public intermediates in the midx lineage have incomplete reproduction chains (internal work log, 12-11).

### 1.4 Listwise candidate head: does not ship

The JEV-style listwise head (DreaMS 0.8B, Dec 1) was evaluated and paused. Re-ranking in group A was ≤ 0 in every variant, and recall was far below FPNet's (0.116 vs 0.940 at @25). (Internal work log, 12-01.) No builder or notebook references it [V]: grep found `listwise` = 0 in both built notebooks. No other learned reranker of ours ships. GLACIER is covered in REPRODUCE_GLACIER.md.

---

## 2. Lineage of the shipped checkpoint (production_real)

All original stage scripts, logs and checkpoints are in `F/`, unless the Exists column says otherwise. "Exists" was checked with `ls` on 12-11.

| # | Stage | Data / exclusion | Loss and key hyperparameters | Script and exact command | Output | Exists |
|---|---|---|---|---|---|---|
| 1 | Data prep (11-22 21:43–22:06) | Real: `data/train.parquet`, 2,539,608 spectra. Sim: 11 old GLACIER ft_C_prod stores, 6,119,327 structures and 29,172,108 spectra (§3.2). Split: hold = eval v4 A+B (812 keys), drop = the rest of exclude_ab_v1 (12,739 keys). Pool: 710,701 public plus new structures = 6,351,261 | n/a | [fpnet_clean_prep.py](fpnet_clean_prep.py). Command verbatim in `F/run_ab.sh` step 1 (`PREP_WORKERS=23 STRUCT_CACHE_DIRS=…`). Log `F/prep_ab.log`, `F/run_ab.out` | `F/work/` (spec_*, pool_*, train_structs, split, sim_structs_cache*) | [V] all files |
| 2a | Base, 5 h run (11-22 22:06, stopped at about step 31k) | Same; `--holdout hold,drop`; real spectra > 50 ppm precursor error dropped (43,000) | Three terms: CE of f·z over truth + 63 mass-window (±10 ppm) pool negatives, plus per-bit BCE (w 1.0), plus element-count smooth-L1 (w 0.1). BS 256, AdamW LR 3e-4, wd 0.01, warmup 2,000, cosine to 2%, merge_p 0.3, seed 0, random init | [fpnet_sim_train2.py](fpnet_sim_train2.py) defaults l.19-31. Command in `F/run_ab.sh` step 2 (`--hours 5 … --tag oldab5h`) | `oldab5h_s20000.pt` (resume point) | **No: deleted.** Only `F/oldab5h_history.json` and `F/train_oldab5h.log` remain |
| 2b | Base, 2 epochs (11-22 22:46 → 11-23 03:30) | Same: 31,465,339 training spectra, 92.6% simulated | As 2a; resumed weights at step 20,000 with a fresh optimizer and LR re-warmed; 245,823 steps total | `F/base2ep.sh`: `fpnet_sim_train2.py --code C/fpnet_cmp/v3/code --run F --epochs 2 --resume F/oldab5h_s20000.pt --eval_every 20000 --eval_groups 3000 --workers 12 --holdout hold,drop --tag oldab2ep` | `F/oldab2ep_final.pt` | [V] |
| 3 | Hard-negative table (11-22 23:17 → 11-23 00:02) | `PROD=1`: for all 6.35M work-dir structures, the 32 nearest same-formula PubChem structures by 10k Tanimoto, from the popularity-prior FingerprintIndex (105.9M rows). Only the structure itself is excluded. Result: 171.9M entries over 33.4M PubChem rows; median T 0.780 (1st) / 0.423 (32nd) | n/a | [fpnet_hardneg_scan.py](fpnet_hardneg_scan.py). `F/hardneg_now.sh`: `FPW=F PROD=1 OUTDIR=… TILE=8192 … fpnet_hardneg_scan.py 32`. Log `F/hardneg.log`, `F/hardneg_now.out` | `work/ms2smiles/hardneg_oldab_prod/` (46 GB: bank.npy, bank_ik14.npy, negs.parquet, meta.json) | [V] (SSD) |
| 4 | Clean rerank (11-23 03:31–06:17) | Positives and negatives exclude hold and drop. Hard negatives: 16 of the nearest 32 | Ranking loss only: softmax CE over z-normalised f·z × 4 on lists of own structure + ≤ 200 same-formula pool structures (random top-up to 50), 16 of them replaced by hard negatives. BS 32, AdamW LR 1e-5, wd 0.01; 0.38 epoch = 374,150 steps | [fpnet_rank_sim.py](fpnet_rank_sim.py). `F/rank_prod.sh` step 1: `FPW=F HARDNEG=… NHARD=16 HARDNEG_MMAP=1 RANK_EPOCHS=0.38 fpnet_rank_sim.py F/rerank F/oldab2ep_final.pt 110000` | `F/rerank/fpnet_rank_final.pt` | [V] |
| 5 | Priority-row lists (11-22 / 11-23 / 11-24) | `prio_real_rows` = real spectra not in hold/drop (2,336,407 rows). `prio_ab_rows` = hold/drop rows (203,377). `prio_real_ab_rows` = union of both (2,539,784) | n/a | Inline heredocs in a Claude Code session transcript (`~/.claude/projects/-home-ri-Dev-CASMI/3a8a81a8-….jsonl`). Rebuilt as [repro/fpnet/make_prio_rows.py](repro/fpnet/make_prio_rows.py) | `F/work/prio_*_rows.npy` | [V] |
| 6 | rerank_real (11-24 16:13–18:31) | Clean: hold/drop removed, including from the hard-negative bank (5,510 rows). 16 of every 32 lists come from real spectra | As stage 4; 0.1 epoch = 98,461 steps | `F/rerank_real.sh`: `FPW=F HARDNEG=… NHARD=16 HARDNEG_MMAP=1 RANK_EPOCHS=0.1 PRIO_ROWS=F/work/prio_real_rows.npy PRIO_N=16 fpnet_rank_sim.py F/rerank_real F/rerank/fpnet_rank_final.pt` | `F/rerank_real/fpnet_rank_final.pt` | [V] |
| 7 | **production_real** (11-24 20:30–23:09) | `ALL=1`: nothing excluded; A/B and their neighbours come back as positives and negatives. 31,711,716 spectra (92.0% simulated). Priority rows = real ∪ A/B spectra, 16 of 32 per batch | As stage 4; 0.1 epoch = 99,100 steps; hard negatives read by pread | `F/production_real.sh`: `ALL=1 FPW=F HARDNEG=… NHARD=16 HARDNEG_MMAP=1 HARDNEG_PREAD=1 RANK_EPOCHS=0.1 PRIO_ROWS=F/work/prio_real_ab_rows.npy PRIO_N=16 fpnet_rank_sim.py F/production_real F/rerank_real/fpnet_rank_final.pt`. Log `F/production_real.log` | `F/production_real/fpnet_rank_final.pt` | [V] |
| 8 | Packaging (11-24; library cache added 11-26) | Library cache = 10k fingerprints of the timsTOF structures in `data/train.parquet` (178,234 keys), read from the FingerprintIndex | n/a | Manual copy, then `fpnet_tt_kaggle.py … --ckpt C/kaggle_fpnet_prodreal/fpnet_rank_prodreal.pt --lib_cache C/kaggle_fpnet_libcache_build --epochs 0` (from the transcript). The cache files are hard-linked into the dataset dir | `C/kaggle_fpnet_prodreal/` | [V] |

Further details:
- **Eval numbers:** clean stages, public-pool MRR@25 on eval v4 A / B:

  | Stage | A | B | npex A / B |
  |---|---|---|---|
  | base 2ep | 0.726 | 0.725 | – |
  | rerank | 0.750 | 0.732 | – |
  | rerank_real | 0.772 | 0.756 | 0.632 / 0.630 |

  Sources: `F/eval_pubpool_base.csv`, `F/eval_pubpool_rerank.csv`, `F/rerank_real.out`. production_real has seen A/B, so it has no clean local number.
- **LB:** swapping it into e2e-alone gave v24 0.474 → v27 0.491 (internal LB log, 11-25). In the fusion it measured 0.545 → 0.543, which is noise (same log, 11-25).
- **Code drift:** [fpnet_rank_sim.py](fpnet_rank_sim.py) was edited on 11-25 13:32, after stage 7. The edit added `HARDNEG_E2E`, which is off unless set [V] (l.83-90). The exact 11-24 file is in no commit: `fa2bdb4` (11-22) predates `PRIO_ROWS` and `HARDNEG_PREAD`, and `6ab7514` (12-03) postdates the run. [I] The HEAD code reproduces stages 4/6/7 as long as `HARDNEG_E2E` is unset. [fpnet_clean_prep.py](fpnet_clean_prep.py), [fpnet_sim_train2.py](fpnet_sim_train2.py) and [fpnet_hardneg_scan.py](fpnet_hardneg_scan.py) were last modified at or before their stage ran (mtimes 11-22 20:47 / 22:46 / 23:16) and are committed in `6ab7514` [V].
- **Environment:** `/home/ri/Dev/arc26/.venv` with Python 3.12.13, torch 2.11.0+cu129, numpy 2.4.3, pandas 3.0.2, RDKit 2026.09.1 [V] (versions read 12-11; [I] unchanged since November). Training used one local GPU.
- **Model / data-access code:** `C/fpnet_cmp/v3/code/casmi/` is **byte-identical** to the public `ahmedberatozer/casmi26-v3-models` `code/casmi/` as redistributed in `dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets` [V] (`diff -rq` 12-11). Our weights start from random initialisation: `fpnet_sim_train2.py` has no initial-weights option, only `--resume` from our own checkpoint [V]. No public FPNet weights are inherited.

---

## 3. Training-data provenance

### 3.1 Real spectra

The only real spectra are the competition's `data/train.parquet`, 2,539,608 rows (3,033,286,496 bytes, dated 09-15) [V].

`ingest_lib` counts, read 12-11 [V]:

| Library | Rows |
|---|---|
| enveda-180 | 1,153,785 |
| pluskal_ms2 | 527,581 |
| riken | 347,171 |
| gnps | 220,849 |
| massbank | 101,727 |
| mona | 92,416 |
| spectraverse | 50,933 |
| msdial | 40,765 |
| drug_plus | 2,545 |
| enveda-np-examples | 1,184 |
| masaryk | 652 |

Rules applied:
- Data contract: real spectra with precursor error > 50 ppm are dropped (`F/train_oldab2ep.log`: "dropped (> 50.0 ppm) 43000").
- The library cache in §2 stage 8 and the legacy rank stage in §6 use only the `instrument_type == 'timsTOF'` rows of the same file [V] (code: `FPTT_SRC`; [fpnet_rank_offline.py](fpnet_rank_offline.py) via `fpnet_tt_rank26b.py`).

### 3.2 Simulated spectra (GLACIER; see REPRODUCE_GLACIER.md)

All 11 stores were made with the old GLACIER production fine-tune `ft_C_prod` (plan v5). The new clean GLACIER was deliberately not used (internal note `eval-models-old-sims.md`; [FPNET.md](FPNET.md) §2.2).

| Store (under `C/ms2smiles/`) | Structures (`F/prep_ab.log`) | Present 12-11 |
|---|---|---|
| `sim3_v5final/npex` | 1,214,148 | [V] 64 `final_*.jsonl.gz` |
| `sim_ext2m/final` | 932,964 | [V] |
| `sim3_v5final/coconut` | 390,512 | [V] |
| `sim_coconut_nbr/final`, `…nbr07/final`, `…nbr50/final` | 332,412 / 261,530 / 658,952 | [V] |
| `sim_pcnp/final_s0..s3` | 415,666 / 415,665 / 415,662 / 415,665 | [V] |
| `sim_ext3m/final` | 871,222 | [V] |

The seed structures are npex neighbours drawn from PubChem, COCONUT and its neighbours, and PubChem natural products ([FPNET.md](FPNET.md) §2.2; internal note `sim-stores.md`). How those structures were selected and how ft_C_prod was trained belongs to REPRODUCE_GLACIER.md.

**Exclusion state of the shipped model:**
- Stages 2–6 were trained under the 11-21 rule, exclude_ab_v1: hold A/B, drop the A/B neighbours (spectrum cos > 0.7 or 10k T > 0.9), keep group C. Inputs: `work/ms2smiles/eval_v4/holdout.parquet` and `exclude_ab_v1.parquet` [V].
- Stage 7 uses everything (`ALL=1`).
- The stricter 11-27 "A/B invisible" rule (drop A/B-*derived* simulated structures, `ab_derived_v1.json`) came after this model. Its simulation stores therefore contain A/B-seeded neighbours (internal note `ab-derived-neighbours.md`, `data-generation-contract.md`). This affects how clean the **local A/B evaluation** of the stage 4/6 models is. It does not affect permissibility, because A/B are `train.parquet` molecules.

### 3.3 NIST / permissibility

Our reading of the host rules (forum discussions 749217, 750330 and 761105, read 12-11; our paraphrase, not a ruling on this package):
- Not allowed: NIST and anything trained on or derived from NIST, including intermediate feature tables, candidate tables and pretrained weights.
- Allowed: `train.parquet`; MassSpecGym-trained ICEBERG/GLACIER; GNPS-NIST14-MATCHES; PubChem; COCONUT.

For FPNet:
- **Real spectra:** competition `train.parquet` only. No external spectral library enters FPNet training [V] (prep reads only `data/train.parquet` plus the sim stores, `fpnet_clean_prep.py` l.106). Any GNPS-NIST14-MATCHES rows inside its `gnps` component are explicitly allowed. **No concern.**
- **Simulated spectra:** permissibility depends on GLACIER `ft_C_prod` and its base weights. Public GLACIER with MassSpecGym weights is allowed (forum 761105). → **Deferred to REPRODUCE_GLACIER.md.** If any GLACIER stage turned out to involve NIST data, all FPNet stages would be affected.
- **Hard negatives / pool / 10k fingerprints:**
  - PubChem structures, from the public `dmitriigluzdov/casmi26-pubchem-popularity-prior` FingerprintIndex.
  - The public `casmi26-v2-pool`: "the training molecules and COCONUT natural products" (`PB/dmitriigluzdov__casmi26-attributed-v4g-reproduction-assets/README.md` l.33).
  - No NIST content was found or indicated [I]: their READMEs and attribution files were grepped for "NIST" with no hit.
- **Code:** public `ahmedberatozer/casmi26-v3-models`, licence "other" (`…/ATTRIBUTION.md` l.8). Code only; no weights.
- **Residual risk (no evidence of NIST):**
  - The 10,226-bit selection `fp_bits.npy` was made by a third party, `ahmedberatozer/casmi26-v2-pool`. It is byte-identical to our `F/work/fp_bits.npy` [V] (`cmp`), and was chosen by the public script `scripts/04_make_split.py` of the same author: `structs.select_bits(train_fp_raw, lo=0.005, hi=0.995, sample=200000)`, i.e. the bits of the raw 16,551-bit fingerprint that are set in 0.5 %–99.5 % of a 200k sample of training structures ([third_party/ahmedberatozer_casmi26-training-code/scripts/04_make_split.py](../third_party/ahmedberatozer_casmi26-training-code/scripts/04_make_split.py) l.46-48). Our rerun of that script reproduced `fp_bits.npy` byte for byte ([midx2.md](../midx2.md) §4).
  - The midx-side `fpnet_fold0.pt` (§1.3) is third-party, and its training data is not documented here.

---

## 4. The 10k fingerprint and the candidate pools

- **10k fingerprint:**
  - 10,226 bits = `casmi.chem.raw_fingerprint(smiles)[fp_bits]` (raw 16,551 bits, [FPNET.md](FPNET.md) §2.4), using `fp_bits.npy` from `casmi26-v2-pool` [V].
  - The project convention is to **read** it from the cached FingerprintIndex, 'public' view, never to recompute it (internal note `fingerprint-default-10k.md`).
  - Only SMILES not in the index are computed (`FPTT_SRC` docstring, item 2).
- **FingerprintIndex:**
  - `fingerprint_index.py`, `INDEX.json` and `fingerprints-000..011.bin` (about 68 GB) in `dmitriigluzdov/casmi26-pubchem-popularity-prior`, local copy `PB/dmitriigluzdov__casmi26-pubchem-popularity-prior/` [V].
  - 105,875,489 PubChem rows (`COVERAGE_SOURCES.json`) [V].
  - It is a public third-party artifact derived from PubChem. We did not build it.
- **Training pool** (stage 1): `pool_fp.npy` / `pool_meta.parquet` = public `casmi26-v2-pool` (710,701 structures) plus every simulated structure = 6,351,261 (`F/prep_ab.log` "pool 710701 -> 6351261") [V].
  - Base negatives are drawn from it within ±10 ppm of the truth.
  - Rank-stage negatives are same-formula structures from it, plus the stage-3 hard negatives.
- **Inference candidates:**
  - e2e samples plus PubChem same-formula structures. The 10k top 100 is unioned with the FPNet f·z top 300 for the top-3 formulas ([FPNET.md](FPNET.md) §4).
  - The PubChem tier `pubchem_tier__pc_{mass,off,smiles}.npy` / `pc_ik14.npy` comes from `casmi26-attributed-v4g-reproduction-assets` (`run_e2e.py` l.214) [V].

---

## 5. Determinism

- **Inference:**
  - Python hash randomisation used to make `fpnet_tt_kaggle.py` scores differ between runs with identical inputs: about 8% of scores changed, max |Δ| 9.5, and the top-5 order changed for about 26/400 molecules.
  - With `PYTHONHASHSEED=0`, two runs are byte-identical (internal note `fpnet-hashseed-nondeterminism.md`, found 11-26).
  - Both shipped subprocesses set it [V]. Submissions from 11-27 on carry the fixed seed (internal LB log, 11-27 entries).
- **Training:**
  - Not bit-reproducible. Seed 0 is set (`fpnet_sim_train2.py --seed`), but sampling runs in 12 DataLoader workers.
  - The 5-hour base schedule depended on wall-clock time: `prog = max(step/max_steps, elapsed/budget)`, l.163. It was resumed from step 20,000 with a fresh optimizer.
  - The rank stages read a memory-mapped bank and use CUDA kernels.
  - Expect a statistically equivalent model, not the same sha256. Compare a rebuild by public-pool MRR on eval v4 A/B for the clean stages ([fpnet_pubpool_eval.py](fpnet_pubpool_eval.py)) and by e2e replay. Do not compare hashes.

---

## 6. FPNet models in earlier (non-final) submissions

| Model / dataset | Lineage | Where it was used | Status |
|---|---|---|---|
| `casmi26-fpnet-rank` / `fpnet_rank_sim3_final.pt` | sim3 base `C/fpnet_sim3/full5h_final.pt`. Base: real + 6.79M sims from `sim2/{npex,coconut}`, eval v4 A/B/C held out, 5 h; scripts `C/fpnet_sim3/prep.sh`, `train.sh`. Rank stage: + 1 epoch ranking loss on the timsTOF library (1,117,899 spectra / 177,186 structures, local eval molecules excluded, same-formula library negatives), 34,935 steps: `FPNET_BASE=…/full5h_final.pt fpnet_rank_offline.py C/fpnet_rank_sim3` (transcript; output `logs/fpnet_rank_sim3.out`) | e2e v16–v24 (11-21..11-24), fusions up to 11-25 | Checkpoints [V] `C/fpnet_rank_sim3/`, `C/kaggle_fpnet_rank/`. Inputs `C/ms2smiles/sim2/{npex,coconut}` **missing**. *12-15:* `C/fpnet_sim3/` (incl. `work`, `full5h_final.pt`, `prep.sh`) was compressed to `C/fpnet_sim3.tar.zst` (zstd -t and file count checked, original removed); unpack before use. Script: [repro/fpnet/fpnet_sim3_rank_legacy.sh](repro/fpnet/fpnet_sim3_rank_legacy.sh). Note: [FPNET.md](FPNET.md) §5 says "11 万步, rule 12"; the log shows the 34,935-step library rank stage above |
| `casmi26-fpnet-sim3` / `fpnet_sim3_full5h.pt` | sim3 base | standalone 0.371; combo notebooks (`make_nb_e2e_combo*.py`) | [V] |
| `casmi26-fpnet-sim4`, `fpnet_prod` (+npex ft), oldab `production` | see [FPNET.md](FPNET.md) §5 | standalone or probe submissions only (0.379 / 0.358 / 0.354) | not in final solutions |

---

## 7. Gaps and the best approximate rebuild

Rebuild script: [repro/fpnet/fpnet_prodreal_pipeline.sh](repro/fpnet/fpnet_prodreal_pipeline.sh) (`STAGE=1..8|all`).
- It writes to a new run dir by default and never overwrites `F`.
- Every intermediate of the original run still exists except one (gap 1).
- A rebuild from stage 4 on can start from the original `F/oldab2ep_final.pt`.

| # | Gap | Impact | Best approximate rebuild |
|---|---|---|---|
| 1 | `oldab5h_s20000.pt` (resume point of the base) is deleted | Stage 2b cannot be replayed exactly. The first 20k base steps ran on a wall-clock LR schedule | Run `fpnet_sim_train2.py --epochs 2` from scratch: same total of 245,823 steps and same data. Or simply reuse the existing `F/oldab2ep_final.pt` [V] |
| 2 | The `fpnet_rank_sim.py` used on 11-23/11-24 is not committed (HEAD = 11-25 edit) | Small: the only later addition is `HARDNEG_E2E`, off by default [I] | Use HEAD without `HARDNEG_E2E` |
| 3 | The clean rerank (stage 4) ran with the bank-key decode bug: A/B structures were not removed from its hard negatives ("0 bank rows", `F/rerank.log`) | Only makes the local A/B evaluation of stages 4/6 less clean. HEAD code fixes it, so a rebuild differs slightly. Production stage 7 uses `ALL=1` anyway | Accept HEAD behaviour; documented as a deviation in the script |
| 4 | Priority-row lists and the library-cache build were ad-hoc commands (session transcript only) | Low: the logic is trivial and the outputs exist | [repro/fpnet/make_prio_rows.py](repro/fpnet/make_prio_rows.py); stage 8 of the pipeline (needs the shipped `FPTT_SRC`, extracted by [repro/fpnet/extract_shipped_fpnet_src.py](repro/fpnet/extract_shipped_fpnet_src.py)) |
| 5 | The shipped inference sources differ from repo files | Rebuilding notebooks from repo HEAD would not reproduce the shipped scoring code byte for byte | The notebooks are the source of truth. Extract with the helper above. `FPZ_SRC` = [fp_query_z.py](fp_query_z.py) exactly |
| 6 | Upstream provenance outside this doc: GLACIER ft_C_prod sims (REPRODUCE_GLACIER.md); selection of npex / ext / COCONUT-neighbour / PubChem-NP seed structures; third-party `fp_bits.npy`, `casmi26-v2-pool`, FingerprintIndex | Permissibility and full from-scratch rebuild depend on them | The 11 stores and the public datasets exist locally [V]. A rebuild of stage 1 can take them as given intermediates |
| 7 | Training is non-deterministic on GPU (§5) | A rebuild will not match sha `f825a0db…` | Validate by metrics. Clean stages: public-pool A/B ≈ 0.772 / 0.756 for rerank_real. Production: e2e replay / LB |
| 8 | Legacy sim3 inputs `C/ms2smiles/sim2/{npex,coconut}` are gone | Only the legacy, no-longer-read `casmi26-fpnet-rank` is affected | Keep `C/fpnet_sim3/work` as the frozen intermediate (*12-15:* inside `C/fpnet_sim3.tar.zst`; the same spectra minus the Na / formate re-simulation are also in `C/fpnet_sim2.tar.zst`) |
| 9 | The 11-27 "A/B invisible" rule was not applied (§3.2) | Clean-evaluation optimism of stages 4/6 only | For a stricter clean model, rebuild stage 1 with the `ab_derived_v1.json` provenance drop (see GLACIER.md data contract) |
| 10 | Hard-negative scan output is 46 GB and needs about 45 min of GPU | Resources only | Original bank at `work/ms2smiles/hardneg_oldab_prod/` [V]; reuse it |

Scripts in [repro/fpnet/](repro/fpnet/) were only syntax-checked (`bash -n`, `python -m py_compile`) on 12-11. None of them was run.
