# Reproducing the DreaMS-encoder side of the CASMI 2026 pipeline

Written 2026-12-11. **Updated 2026-12-15 to the frozen final submissions** (`ms2smiles/repro/final/FROZEN.md`): fusion `casmi26-fusion-midx2-ownnmr9` v2 (private 0.486) and e2e-alone `casmi26-e2e-r18r-r5m4pgfc-own2` v3 (private 0.483). Both load **r5lprod** as the main model; r4prod and the 12-layer model are not used by either (§1). Line numbers "l." refer to the decoded e2e driver `run_e2e18.py` of ownnmr9 (`ms2smiles/decode_nb.py`); own2 embeds the same driver. Scope:

1. the DreaMS spectrum encoder itself;
2. the DreaMS-encoder Qwen3.5-0.8B spectrum-to-SMILES models that ship in submissions. In the notebooks this line is called "dreams08b", "dreams24" or the "MODEL12 slot".
3. Legacy and unused DreaMS models, which get only a short note.

The Qwen-encoder e2e models (mix4, mix5, mix4prod) are documented in [REPRODUCE_E2E_MIX.md](REPRODUCE_E2E_MIX.md). The GLACIER simulator that produced every simulated training spectrum is documented in [REPRODUCE_GLACIER.md](REPRODUCE_GLACIER.md). Neither is repeated here.

**Evidence tags used below.**
- **[V] verified present**: the file or value was checked on disk on 2026-12-11, using `ls`/`stat`, `args.json`, `logging.jsonl`, the notebook JSON, or safetensors headers.
- **[I] inferred**: the claim comes from our internal work notes (not published), or from reading code, and was not re-checked on the data.

Each claim names its source in parentheses.

Abbreviations:
- `$B` = `/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles`, the HDD working root.
- `$H` = `/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi`.
- **A/B** = the local evaluation groups (400 + 400 molecules, eval v4 holdout, drawn from `train.parquet`).
- **"clean"** = A/B-invisible data, under the 11-27 box of [DATA_CONTRACT.md](DATA_CONTRACT.md): A/B are never seeds, never used as filters, and A/B molecules plus A/B-derived structures are removed.
- **"production"** = data that deliberately includes A/B.

---

## 1. What ships

| Kaggle dataset (private, owner `wuliaokaola`) | model.safetensors sha256 | Checkpoint on HDD | Used as | Submissions that use it |
|---|---|---|---|---|
| `casmi26-e2e-dreams08b-r5lprod` | `5d189d43bb6c16e7f5d52c969faa61deff53f25a6e777156599fbd36c76d0e17` | `$B/e2e_dreams08b_r5lprod/out/v0-20261210-033606/checkpoint-126863` [V] (hardlink, same inode 40391907 as `$H/kaggle_e2e_dreams08b_r5lprod/model.safetensors`, `stat`) | main sampling model + votes 1.0 + HF joint log P 1.5 | **Both final submissions:** own2 v3 and ownnmr9 v2 (sha asserted, l.202-209; `MODEL12` slot, `D24_MAIN = True`, l.238). Earlier: r18r-r5m4p (LB 0.544, ref 59673506) and r18r-r5m4pgfc (0.545). Builder: `ms2smiles/make_nb_e2e_r18r_r5m4p.py` (sha pin `SHA5`). |
| `casmi26-e2e-dreams08b-r4prod` | `6b5dee93a01e69ea745df6e585e3a98d7748ed0dab5c819847024969d7dbcd28` | `$B/e2e_dreams08b_r4prod/out/v0-20261203-015805/checkpoint-153043` [V] (hardlink, inode 40256053) | same role | **Not in the final submissions** (replaced by r5lprod on 12-11). Was in the best public-LB fusion m0531vlv (0.569). Its e2e driver pins `6b5dee93` and loads `casmi26-e2e-dreams08b-r4prod` [V]: decoded `run_e2e18.py` from `$H/kaggle_tt/nb_fusion_d24m3pi_m0531vlv_smoke`. That is the local smoke build; under SUBMISSION.md rule 3 the submitted version is the smoke version [I]. Also d24m3polint / r18r, e2e-alone **LB 0.536**, and the r4prod-alone run, LB 0.333 (`submission-history.md`). |

Both datasets differ only in `model.safetensors`. They share config, code, tokenizer and `formula_prior.json` byte for byte. Sources: `make_nb_e2e_r18r_r5m4p.py` docstring ("checked 12-11"), plus an inode check [V] that the 7 `.py` files and `formula_prior.json` are the same inodes in the r4clean, r4prod and r5lprod staging dirs. Both checkpoints contain 386 tensors: 66 `model.visual.*` and 320 language-model tensors. The configuration is Qwen3.5-0.8B with **24 layers**, hidden size 1024, vocabulary 871 (small vocabulary), dtype float32 [V] (safetensors header + `config.json`).

**Mounted but not used (ownnmr9 only; own2 mounts neither):**
- `casmi26-e2e-dreams12v10` (12-layer DreaMS model): appears only in the glob exclusion `'dreams12' not in p` (l.139) and is never read. The slot still named "12-layer" in the code (`MODEL12`, l.202) loads r5lprod since 12-11 [V].
- `casmi26-e2e-cont2-08b` (old cont2): only its sha256 is asserted (`6271d5a9…`) in a notebook cell; it does not take part in prediction. The fourth e2e model is cont2prod (l.228-235). The assert makes the dataset a run-time dependency (FROZEN.md §5) [V].
- The 12-layer model therefore does **not** ship in the final submissions. See §9.

**Other models in the same notebooks, not covered here:**
- mix4 / mix4prod / mix5: see `REPRODUCE_E2E_MIX.md`.
- **cont2prod** (`wuliaokaola/casmi26-e2e-cont2prod-08b`, sha `fe62305d…`): a Qwen-encoder 0.8B (top-up sampling 0.5×, vote 0.7, log P 1.5). The final submissions use **our retrain** of the teammate's recipe, documented in [REPRODUCE_CONT2PROD.md](REPRODUCE_CONT2PROD.md) (gap G9 closed 12-15). The teammate-account dataset `beaachcities/casmi26-e2e-cont2prod-08b` is not mounted by either final notebook.
- GLACIER and FPNet: see their own docs.

---

## 2. The DreaMS encoder

### 2.1 Pretrained weights
- **File:** `$H/external/dreams/ssl_model.ckpt`, 1,392,710,212 bytes, sha256 `4b73da583a4b4e4abef4bb3ab496dc12f716ed484ea0e4066ad45d6952856fef` [V] (`ssl_model.ckpt.sha256`, `ls -l`). Downloaded 11-13 with curl; the log does not record the URL (`download.log` [V]).
- **Source and licence:** Hugging Face `roman-bushuiev/DreaMS` (MIT) and Zenodo 10997887 (CC-BY-4.0). The weights were pretrained self-supervised on GeMS / MassIVE spectra only. The paper is Bushuiev et al., Nat Biotechnol 2025. Sources: header and footer of `ms2smiles/dreams_model.py`, and our internal work log, 11-19 ("HF roman-bushuiev/DreaMS, 1.39 GB, sha 4b73da58, 95.5M params, 0 missing"). Note: `dreams_model.py` says derived weights "must carry an MIT or CC-BY attribution (not CC0)".
- **Permissibility:** the host listed "DreaMS weights" as allowed (discussion 748270, in our internal note `casmi-competition-facts.md`) [I]. GeMS is built from MassIVE public data, not NIST [I] (DreaMS paper, as cited in `dreams_model.py`).

### 2.2 Code and modifications (no change to the pretrained architecture)
- **`ms2smiles/dreams_model.py`:** a self-contained PyTorch port of the DreaMS backbone. It reads the Lightning checkpoint with a stub unpickler and needs neither `dreams` nor `pytorch_lightning`.
  - Kept as in the original: 7 pre-norm layers, d = 1024, Fourier `lin_float_int` features, Graphormer bias, and the original padding semantics.
  - Only change: the Graphormer bias is computed as a per-key bias instead of the materialised (B, n, n, 980) tensor, which the docstring calls mathematically equivalent.
  - The docstring says the port was "verified faithful by dreams_ft/verify_port.py" (original sha `36a7f345…`). That verification script is **not** in the repository any more (`work/analysis/dreams_ft/` is missing [V]); see gap G7.
  - The repo copy and the copy embedded in the notebooks are identical after stripping CR (sha256 `36ccfa147786…` [V]).
- **`ms2smiles/spec_encoder.py`, `DreamsEncoder`** (switched on by `CASMI_ENCODER=dreams`):
  - Each spectrum becomes 1 precursor row followed by at most 64 peak rows. m/z travels as 3 bytes (×1e4) and intensity as 1 byte.
  - DreaMS input: (precursor m/z, 1.1), then (m/z, I / I_max). With `CASMI_DREAMS_SQUARE=1`, the prompt intensities, which are √I, are squared back first.
  - Every spectrum is padded to a fixed length of 65 so that its output does not depend on its batch neighbours.
  - Negative mode gets no m/z shift.
  - Output: one 1024-d token per row, followed by a new `Linear(1024 → hidden)` projection.
  - The DreaMS SSL heads are not used.
  - `dreams_fp32()` keeps the encoder in fp32 inside fp16 models, because fp16 overflows in the Fourier layer.
  - Source: code, read [V].
- **`ms2smiles/model_spec.py`, `_restore_encoder`** (ms-swift plugin): if the checkpoint has no `visual.encoder.backbone.*` tensors, it loads the SSL weights and starts the projection from scratch (round 1). Otherwise it restores the fine-tuned encoder from the checkpoint [V].
- **The encoder is fine-tuned end to end.** `args.json` shows `freeze_vit: true` and `freeze_aligner: true` [V]. The ms-swift flag evidently does not reach the replaced `model.visual` module: backbone and projection tensors change between rounds [V]. Max |Δ| against round-1 checkpoint-300000:

  | Tensor | r4 | r5lprod |
  |---|---|---|
  | `proj.weight` | 0.021 | 0.027 |
  | `ff_fourier.ff.0.weight` | 0.050 | 0.074 |
- **`ms2smiles/casmi_vllm/`** (vLLM model and processor, DreaMS run in fp32), embedded byte-identical in the notebooks [V].

### 2.3 Code the shipped notebooks actually run
The notebooks embed their own copies (zlib + base64), and the repo files have since drifted. Hashes are sha256 of the CR-stripped text, taken from the decoded `run_e2e.py` of `$H/kaggle_tt/nb_e2e_r18r_r5m4p` [V]:

| Location in the notebook | File | sha256 | Repo equivalent |
|---|---|---|---|
| E2E12 (sampling) | `spec_encoder.py` | `f7d28166e513` | `ms2smiles/dreams_mods/e12_spec_encoder.py` (no `dreams_fp32`; vLLM path) |
| E2E12 | `dreams_model.py` | `36ccfa147786` | `ms2smiles/dreams_model.py` |
| E2E12 | `casmi_vllm/*` | identical to repo | `ms2smiles/casmi_vllm/` |
| main | `infer_e2e.py` | `229eefb77137` | `ms2smiles/infer_e2e.py` (repo is `173a8baa`: later comments plus new opt-in switches `E2E_FORMULA_VOTE_RESCUE`, `E2E_VIEW2`, formula log P, all off by default) |
| E2E12H (HF log P) | `infer_e2e.py` | `595e08789e43` | none (snapshot) |
| E2E12H | `spec_encoder.py` | `5d54d70e0f3e` | `ms2smiles/spec_encoder.py` (differs in comments only) |
| E2E12H | `hf_prefix_score.py` | `8f388532d5b2` | `ms2smiles/hf_prefix_score.py` (differs in comments only) |

To list these hashes for any shipped notebook, run `ms2smiles/repro/dreams/extract_nb_dreams_modules.py`, the reconstructed helper (§10).

---

## 3. Model, prompt and training recipe (common to all dreams08b rounds)

- **Base model:** `$B/e2e_clean_v1/base_sv2` [V], which is Qwen3.5-0.8B (Apache-2.0, `README.md`/`LICENSE` in that dir [V]).
  - HF snapshot `2fc06364715b967f1860aea9cf38778875588b17` [V].
  - Converted to the 871-id small vocabulary by `SMALL_VOCAB_OUT=$B/small_vocab2 SMALL_VOCAB_TOK=<Qwen snapshot> python ms2smiles/small_vocab.py convert --ckpt <snapshot> --out $B/e2e_clean_v1/base_sv2` (`logs/e2e_clean/train.sh` line 23 [V]).
  - The tokenizer and `new2old.json` are in `$B/small_vocab2/` [V]. The census inputs that defined the vocabulary are listed in `$B/small_vocab2/run.sh` [V]; see gap G8.
- **Trainer:** `ms2smiles/train.sh`, which wraps `swift sft` with plugin `ms2smiles/model_spec.py`, `--model_type casmi/Qwen3.5-0.8B`, `--template casmi_spec`.
  - Full fine-tune, padding-free, flash-attention-2, lazy tokenisation, `dataset_shuffle` with seed 42, `save_total_limit 2` [V] (script + `args.json`).
- **Environment:** `/home/ri/Dev/arc26/.venv` with ms-swift 4.2.0, transformers 5.8.0, torch 2.11.0+cu129, flash-attn 2.8.3, flash-linear-attention 0.5.0, vLLM 0.20.1 [V] (dist-info). Hardware: one RTX 5090 [V] (`nvidia-smi`).
- **Hyper-parameters from every `args.json`** [V]:
  - `per_device_train_batch_size 24`, GA 1, `warmup_ratio 0.03`, cosine schedule, `weight_decay 0.1`.
  - `max_length 2048`, `torch_dtype float32` + `bf16 true`, gradient checkpointing on.
  - `num_train_epochs 1`, `max_steps -1`.
  - LR: 3e-5 in round 1, 1e-5 in every later round.
  - Environment variables `CASMI_ENCODER=dreams CASMI_DREAMS_SQUARE=1`.
- **Row format, same in every round:**
  - Spectra: 64 peaks; intensity floor 0.0316 for simulated and 0.001 for real spectra; √ intensities (`peak_trial_sqrt.py`); peaks above precursor + 2 Da removed (rule 13).
  - Prompt and answer: instrument line (`add_instr.py`; simulated spectra labelled GLACIER, then `noisify_rows.py --timstof`); formula-first answers (`formula_first_rows.py`); 50:50 canonical/random SMILES (`canon_mix.py`).
  - Real spectra only: CE lists (`PT_CE_LIST`), the 10 test adducts only (`PT_TEST_ADDUCTS`), and 80 eV CE-fill blocks (`mix5_ce80.py`).
  - Sources: header of `logs/e2e_clean/dreams08b.sh` and the chain scripts [V].
- **Validation:** `$B/e2e_dreams08b_v1/val_a400_dreams.jsonl`, the 400 group-A molecules in DreaMS format [V] (file present). It was built interactively and no script was found (gap G4). For production rounds this is in-sample and serves only as a convergence monitor.

---

## 4. Lineage of the shipped weights

All checkpoints below exist [V] (`ls`). Row counts, steps and val loss come from the chain logs under `logs/e2e_clean/*.out` and from `logging.jsonl` [V]. "Script" = the original script that ran, kept verbatim in `logs/e2e_clean/`. The command is `bash <script>` with the environment variables shown. Each script `cd`s to the repo and writes `$B/<out>`.

| # | Stage | Init checkpoint | Training data (rows) | A/B rule | LR / epochs / BS | Steps (stop) | Final val loss | Original script and command | Output (exists?) | Train data on disk? |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | r1 "dreams08b" | `base_sv2` + DreaMS SSL (projection random) | `e2e_dreams08b_v1/train.jsonl`, **7,524,708** rows = sims 6,552,162 + real 972,546 (3 draws, seeds 0.8M/0.9M/1.0M); ≥ 500 Da 35.9 % | clean (`ab_only` out, A/B-derived keep check 0; `check_exclusion --ab_only` OK, A/B 0) | 3e-5 / 1 / 24 | 313,530 planned, **stopped after checkpoint-300000** by hand (`stop_at_300k.sh`) | 0.3890 | `dreams08b_data.sh` (data; `GT500=0.40` via `dreams08b_keep.py`), then `START=1 bash logs/e2e_clean/dreams08b.sh` (via `dreams08b_go.sh`) | `e2e_dreams08b_v1/out/v0-20261127-193500/checkpoint-300000` ✔ | `train.jsonl.zst` ✔ (3.7 GB) |
| 2 | r2 "c30/c35" | r1 ckpt-300000 | `e2e_dreams08b_c30/train.jsonl`, **3,314,984** = new sims 1,171,217 (c35 pool: T_vis ≥ 0.35, NP ≥ 0) + 3 real draws 972,550 (seeds 2.1–2.3M) + equal replay of r1 rows 1,171,217 | clean (A/B 0) | 1e-5 / 1 / 24 | 138,125 | 0.3620 | `c35_real.sh`, then `SEL_T=0.35 SEL_NP=0 DATA=1 TRAIN=1 LR2=1e-5 bash logs/e2e_clean/c30_chain.sh` (via `c35_round2.sh`) | `e2e_dreams08b_c30/out/v0-20261129-031250/checkpoint-138125` ✔ | `train.jsonl.zst` ✔ |
| 3 | prod | r2 ckpt-138125 | `e2e_dreams08b_prod/train.jsonl`, **3,673,022** = A/B-derived sims 1,520,511 + real **incl. A/B** 652,511 (2 draws, seeds 3.1/3.2M, no struct file) + 1.5M r2 replay (`shuf --random-source=<(yes 662)`) | **production** (787 A/B molecules, by design) | 1e-5 / 1 / 24 | 153,043 planned, **stopped at 150,000** (user, internal work log) | 0.3167 | `bash logs/e2e_clean/dreams_prod.sh` | `e2e_dreams08b_prod/.../checkpoint-150000` ✔ (not shipped any more; LB alone 0.258) | **deleted 12-03** (internal work log). An identical multiset exists as `e2e_dreams08b_r4prod/train.jsonl.zst` (re-shuffle), see #6. |
| 4 | r3 "rw" | r2 ckpt-138125 | `e2e_dreams08b_rw/train.jsonl`, **3,072,551** = 2.1M sims re-weighted toward npex-C NP × mass (`rw_select.py`, from r1 + r2 rows) + 3 real draws (seeds 4.1–4.3M) | clean (A/B 0) | 1e-5 / 1 / 24 | 128,023 planned, **checkpoint-120000 used** (crash at about 23:24 on 11-30, then stopped by the user, `rw_chain.out`) | 0.3505 | `bash logs/e2e_clean/rw_chain.sh` | `e2e_dreams08b_rw/out/v0-20261130-105419/checkpoint-120000` ✔ | `train.jsonl.zst` ✔ |
| 5 | r4 (clean) | rw ckpt-120000 | `e2e_dreams08b_r4/train.jsonl`, **3,488,529** = other sims 2.1M (`RW_SEED=662`, COCONUT excluded) + all COCONUT 415,973 (`sim3_v5final/coconut` + `sim_coconut_gap`) + 3 real draws 972,556 (seeds 4.4–4.6M) | clean (`--ab_invisible`: A/B 0, A/B-derived without independent source 0) | 1e-5 / 1 / 24 | 145,356 | 0.3415 | `r4_chain.sh` (data), then `r4_train.sh` | `e2e_dreams08b_r4/out/v0-20261202-031824/checkpoint-145356` ✔ (also Kaggle `casmi26-e2e-dreams08b-r4clean`, not shipped) | `train.jsonl.zst` ✔ |
| 6 | **r4prod** (SHIPPED, sha 6b5dee93) | r4 ckpt-145356 | `e2e_dreams08b_r4prod/train.jsonl` = prod data (#3) **re-shuffled** with `random.Random(20261203)`, **3,673,022** rows | production | 1e-5 / 1 / 24 | 153,043 | 0.3018 | `bash logs/e2e_clean/r4prod_train.sh` | `e2e_dreams08b_r4prod/out/v0-20261203-015805/checkpoint-153043` ✔ | `train.jsonl.zst` ✔ (2.0 GB) |
| 7 | r5l (clean, LOTUS) | r4 ckpt-145356 | `e2e_dreams08b_r5l/train.jsonl`, **1,705,347** = replay 450,000 (`RW_SEED=772`, LOTUS + neighbours excluded, heavy share back-computed to 18 %) + LOTUS 871,686 (self 2 draws + neighbours 593,642, +H peak removed by `r5l_post.py hpeak`) + real 383,661 (1 full draw seed 4.7M + 2 LOTUS-only draws seeds 4.8/4.9M) | clean (`--ab_invisible` OK after allow-listing `sim_lotus07/full`, internal work log and 671) | 1e-5 / 1 / 24 | 71,057 | 0.3406 | `bash logs/e2e_clean/r5l_chain.sh` (data + training) | `e2e_dreams08b_r5l/out/v0-20261209-150036/checkpoint-71057` ✔ | `train.jsonl` ✔ (3.5 GB) |
| 8 | **r5lprod** (SHIPPED, sha 5d189d43) | r5l ckpt-71057 | `e2e_dreams08b_r5lprod/train.jsonl`, **3,044,708** = r4prod rows minus the 1.5M r2 replay (exact multiset subtraction, 2,173,022 = A/B-derived sims 1,520,511 + real incl. A/B 652,511) + LOTUS redraw with new seeds (871,686; 0 rows identical to r5l; `NOISE_SEED=5`) | production (787 A/B molecules) | 1e-5 / 1 / 24 | 126,863 | 0.3003 | `r5lprod_data.sh`, then `r5lprod_train.sh` | `e2e_dreams08b_r5lprod/out/v0-20261210-033606/checkpoint-126863` ✔ | `train.jsonl` ✔ (6.1 GB) |

**Lineage of the shipped weights:**
- r4prod = r1 → r2 → rw → r4 → r4prod.
- r5lprod = r1 → r2 → rw → r4 → r5l → r5lprod.
- r5lprod reuses the A/B-derived sims and A/B real rows of the prod build (#3), but not its replay.

The `args.json` of every run records `model` = the previous checkpoint and `dataset` = the `train.jsonl` above [V]; this chain is confirmed.

**Branches that are not shipped:**
- r5 (`r5_chain.sh` / `r5_train.sh`): from r4 at LR 5e-6, val 0.3420 against a starting 0.3415, i.e. flat. Unused (internal work log).
- The weight average of r4 and r5l (internal work log). Unused.
- 2B models: see §9.

**Local and LB results for the lineage (context, not evidence of reproducibility):**
- Alone LB, same notebook family: r1 300k **0.205**, r2 **0.215**, prod 150k **0.258**, rw 120k **0.249**, r4prod **0.333** (internal work log).
- Clean local full pipeline: r4 A 0.6932 / B 0.6654; r5l A 0.6849 (−0.008, n.s.) (internal work log).

---

## 5. Training-data provenance

### 5.1 Real spectra
- **Source:** the competition `data/train.parquet` only (3,033,286,496 bytes [V]), preprocessed into `work/meta.parquet`, `work/peaks.npz` and `work/structs.parquet` [V].
  - Rows come from `ms2smiles/peak_trial_data.py`, which reads only these files plus `collision_energy_ev` from `train.parquet` [V] (code).
  - Libraries in `meta.ingest_lib` [V]: enveda-180 1,153,785; pluskal_ms2 527,581; riken 347,171; gnps 220,849; massbank 101,727; mona 92,416; spectraverse 50,933; msdial 40,765; drug_plus 2,545; enveda-np-examples 1,184; masaryk 652.
- **Structure selection:**
  - Clean rounds: `PT_STRUCT_FILE=$B/e2e_abinv_v1/real_struct_file.json` [V], which holds every structure except A/B, with group C kept. Rows whose InChIKey-14 is in `work/ms2smiles/eval_v4/ab_only.json` [V] are also dropped after the build.
  - prod: no struct file, so all structures including A/B (`dreams_prod.sh`).
  - r5l: 2 extra draws restricted to LOTUS structures (`r5l_chain.sh`).
- **80 eV CE-fill blocks.** `mix5_ce80.py` adds one predicted 80 eV spectrum to enveda-180 rows that have fewer than 4 blocks and no 80 eV block. The predictions sit in `$B/magma_smoke/ce80_cefill/work/{meta.parquet,peaks.npz}` [V]. They were generated by the CE-fill model v4u (`ms2smiles/cefill_train.py`, `ce80_glacier.py gen`, `magma_smoke/ce80_cefill/run.sh` [V]). That model is a frozen DreaMS SSL backbone plus a small transformer trained on `train.parquet` timsTOF multi-energy groups (`gen.log` [V]).
  - **The CE-fill model checkpoint `$B/cefill/v4u/model.pt` is gone** (the `$B/cefill` dir is missing [V]). The generated spectra survive as an intermediate (gap G3).

### 5.2 Simulated spectra
All simulated rows are drawn by `ms2smiles/sim3_rows.py` from assembled GLACIER stores. Every store on the DreaMS line that we checked was simulated with **`$B/magma_smoke/mce4/prod/ft_C_prod.pt`**, the GLACIER "C production" model [V]: `--weights` in `logs/e2e_clean/c40_sim.sh`, `sim_coconut_gap.sh`, `c30_chain.sh`, `logs/sim_lotus07.sh`, `sim_lotus07d.sh` and `sim_lotus07r.sh`. The older stores (`sim3_v5final`, `sim_ext2m`, `sim_ext3m`, `sim_alt`, `sim_coconut_nbr*`, `sim_pcnp`) are GLACIER C-production too [I]. The v5 plan was re-simulated entirely with the C version, per the user's 11-12 instruction "全部用 C 版重新模拟" (task_archive_2026-11-19.md, mix4 entry). The remaining stores are not re-checked here. Their provenance, and the model's training data, are in **[REPRODUCE_GLACIER.md](REPRODUCE_GLACIER.md)**.

Stores present [V] (`$B/...`):
- `sim3_v5final/{npex,coconut}`
- `sim_ext2m/final`, `sim_ext3m/final`
- `sim_alt/{ext2m,coconut,nbr,nbr07}/final`
- `sim_c40/final`, `sim_c30/final`
- `sim_coconut_nbr{,07,50}/final`
- `sim_pcnp/final_s0..s3`
- `sim_coconut_gap/final`
- `sim_lotus07/{final,extra/final}`, `sim_lotus07r/final`

Where the structures come from:
- **COCONUT:** `casmi/coconut_filtered`, the 445,833 filtered structures (internal note `coconut-filtered.md`) [I]. The neighbour batches `nbr`/`nbr07`/`nbr50` are seeded by COCONUT.
- **PubChem tiers:** the npex, ext2m, ext3m, c40 and c30 pools are PubChem structures selected by Tanimoto similarity to npex seeds.
  - Clean rounds keep only the A/B-invisible lists `$B/ab_invisible_v1/*.jsonl` [V] and the C-seed pools (`c40_pool.py`).
  - Production rounds add `work/ms2smiles/eval_v4/ab_derived_v1.json` (1,419,066 keys [I], internal note `ab-derived-neighbours.md`).
- **PubChem-NP (`sim_pcnp`)** and **LOTUS:** `lotus_sim_prep.py` flags LOTUS structures with bit `np & 2` of the public Kaggle dataset `dmitriigluzdov/casmi26-pubchem-popularity-prior` [V] (code). Neighbours come from `coco_nbr_select.py` with `NBR_SEEDS` (`logs/sim_lotus07*.sh` [V]).
- **Leak note:** `ft_C_prod` was trained on all npex real spectra, including A/B (internal note `glacier-base-production.md`) [I]. So even the "clean" DreaMS rounds saw sims from a simulator that had seen A/B spectra. This matters for local A/B numbers, not for permissibility.

### 5.3 Formula prior shipped with the model
`formula_prior.json` (2,004,573 bytes [V]) holds formula counts over `train.parquet` structures plus COCONUT SMILES (`ms2smiles/formula.py:load_prior` [V], code). It is shared by inode with the r4clean and r4prod staging [V].

---

## 6. NIST / permissibility evidence

- **DreaMS SSL weights:** MassIVE/GeMS only, and explicitly allowed by the host [I] (§2.1).
- **Qwen3.5-0.8B:** a general-purpose LLM, Apache-2.0 [V] (README in `base_sv2`). It is not trained on spectra.
- **Real spectra:** come only from the host-provided `train.parquet` [V]. "train.parquet and anything trained on it" is allowed (internal note `casmi-competition-facts.md`, discussion 748270) [I].
  - The file has no sub-library column, so it cannot be checked for NIST-derived rows. Responsibility for its contents is the host's.
  - The host confirmed GNPS-NIST14-MATCHES is allowed (internal work log) [I].
- **Simulated spectra:** come from our own GLACIER fine-tune. The base and its data are in REPRODUCE_GLACIER.md. The host allows ICEBERG/GLACIER with MassSpecGym weights (discussion 761105, internal work log) [I]. **The DreaMS e2e permissibility therefore inherits the GLACIER verdict.**
- **CE-fill 80 eV blocks:** produced by DreaMS SSL plus a model trained on `train.parquet` [V]. No NIST input.
- **Structure lists:** PubChem, COCONUT, LOTUS (via the dmitriigluzdov public dataset) and the train structures; all are public databases [I].
- **No NIST file, NIST-trained model or NIST-derived table is referenced** by any DreaMS-line data or training script read for this document. That means the scripts in `logs/e2e_clean/` listed in §4, `peak_trial_data.py`, `sim3_rows.py` and `mix5_ce80.py`. This was checked by reading the scripts, not by a grep of every intermediate [I].
- **Not DreaMS-specific, historical:** the non-selected r18r-r5m4p (LB 0.544) mounted `takumuhata/casmi26-extlib` for the library overlay. That library contains 117 GNPS-NIST14-MATCHES rows (internal work log–795). The host says these are allowed. The `gfc` variant swaps in `taeyangg4/casmi26-extlib-gnps-full` with those rows dropped, out of caution. **The final submissions mount neither**: they use our own rebuild `wuliaokaola/casmi26-midx2-extlib-gnps-full` (GNPS-NIST14-MATCHES removed); see `ms2smiles/repro/final/LICENCE_NIST_AUDIT.md`.
- **Licence label:** both Kaggle datasets are labelled **CC-BY-NC-4.0** [V] (`dataset-metadata.json`). The upstream terms are Qwen Apache-2.0 and DreaMS MIT / CC-BY-4.0, which allow redistribution with attribution. Whether a non-commercial label meets the competition's winner-licence terms was not checked (gap G10). *12-15:* checked in `ms2smiles/repro/final/LICENCE_NIST_AUDIT.md` (Rules 2.5a: incompatible-licence input data / pretrained models need not be relicensed; our code is MIT).

---

## 7. Inference settings (as shipped in own2 v3 and ownnmr9 v2; re-checked 12-15 in the decoded drivers)

The settings below were first read from r18r-r5m4p (12-11). On 12-15 they were re-checked in both frozen notebooks: `E2E_SPEC_SELECT=polint`, `CASMI_DREAMS_SQUARE=1`, `E2E_INSTRUMENT=timsTOF`, `--split 160,64,32`, `LP12_W, XV_W = 1.5, 0.7`, `FP_W, FP_EPOCHS, FP_GATE = 1.0, 0, 0.3`, `PYTHONHASHSEED=0` are present in both. The ownnmr9 copies of `infer_e2e.py` / `hf_prefix_score.py` differ from own2 only by the `--claim` option (dynamic molecule assignment between the two GPUs of the fusion; scores unchanged); `dreams_model.py` and `spec_encoder.py` are byte-identical.

All settings were taken from the decoded notebook driver [V].

- **Model copy and checks:**
  - The dataset is copied to `/tmp/e2e_model12` with `*.py`/`*.whl` ignored.
  - The sha256 of `model.safetensors` is asserted.
  - The driver asserts that `spectra.py`, `features.py` and `formula.py` exist in the dataset, because they are used via `PYTHONPATH`.
  - The embedded E2E12 modules come first on `PYTHONPATH`.
- **Environment:**
  - `CASMI_ENCODER=dreams CASMI_DREAMS_SQUARE=1`
  - `E2E_INSTRUMENT=timsTOF`
  - `E2E_SPEC_SELECT=polint`: per polarity, the spectrum with the highest base peak goes first, the rest follow by base-peak intensity, and at most 4 spectra are used.
  - `E2E_FLA_TUNED` is set to the shipped `fla_autotune_t4.json`.
- **Main sampling** (per GPU shard, vLLM 0.20.1 from kernel source `wuliaokaola/casmi26-vllm-wheels`, 2× T4):
  `infer_e2e.py --model_dir /tmp/e2e_model12 --prior formula_prior.json --dtype float16 --workers 2 --engine vllm --split 160,64,32 --vote 32 --dual --ce_list --seed 0 --prefix_cache --max_peaks 64 --floor 0.001 --sqrt_int` (+ shard, dump and FP arguments).
  - The DreaMS encoder runs in fp32 inside the fp16 vLLM model (`casmi_vllm`).
  - `--seed 0` follows SUBMISSION.md rule 1. The run reproduced exactly: r18r = 0.536 = d24m3polint (internal note `submission-history.md`).
- **HF joint log P** over the PubChem/pcf candidate union:
  `hf_prefix_score.py --mode prefix --dtype float16 --bs 64 --joint`, on prompts rebuilt with `infer_e2e.py --prompts_from <main prompts> --max_peaks 64 --floor 0.001 --sqrt_int`.
  - Weight `LP12_W = 1.5`, vote weight of this model 1.0.
  - The other weights (share 12.5, DB 2, popularity 0.25, mix4/mix5 0.75, cont2 1.5, GLACIER 1.5, FPNet 1.0) are in [headers/e2e_r18r_r5m4p.md](headers/e2e_r18r_r5m4p.md) ("Scoring formula").
- **Builder chain of the shipped notebook:**
  - `make_nb_e2e_d24m*.py`, then `make_nb_e2e_d24m3polint_r18.py` (rule 18 shell), then `patch_nb_e2e18_retry.py` / `patch_nb_e2e18_fix.py` (r18r).
  - Then `make_nb_e2e_r18r_r5m4p.py`, which swaps r4prod for r5lprod and calls `patch_nb_mix4prod.py`.
  - Local build directory: `$H/kaggle_tt/nb_e2e_r18r_r5m4p` [V].

---

## 8. Kaggle dataset staging

- `$H/kaggle_e2e_dreams08b_{r4prod,r5lprod}` [V] contain 17 files each:
  - the 8 HF checkpoint files, hard-linked;
  - 7 legacy code files from 10-28 (`build_data.py`, `features.py`, `formula.py`, `infer_e2e.py`, `spec_encoder.py`, `spectra.py`, `train_fp.py`) plus `formula_prior.json`;
  - `dataset-metadata.json`.
- The 7 code files were added after the v31y smoke failed with `ModuleNotFoundError: spectra` (internal work log).
- The original staging was done by hand. A reconstructed equivalent is `ms2smiles/repro/dreams/stage_kaggle_dreams_dataset.sh`.
- Upload: `kaggle datasets create -p <dir>` (`logs/e2e_clean/r5lprod_upload_smoke.sh` [V]).

---

## 9. Legacy and unused DreaMS models

- **12-layer DreaMS e2e (`casmi26-e2e-dreams12v10`, sha `81cf0a07`)** — the old "12-layer" or "d12" model.
  - Architecture: Qwen3.5-0.8B sliced to 12 layers (`slice_layers.py`), with the same DreaMS encoder.
  - It shipped as the second e2e model from e2e v6 (11-22, LB 0.464) through v31x (0.511), and in the earlier best fusions sx / CODEX1 v2 (0.556) (`make_nb_e2e_d24m4.py` docstring; internal note `twelve-layer-keep.md`) [I].
  - It was replaced by r4prod in v31y on 12-04 and is **not** in the current best e2e-alone or fusion builds (§1) [V].
  - Lineage: … → `cont12_v6` → `cont12_v7` checkpoint-128954 [V] → v10, which was LR 5e-6, 1 epoch on `sft_e2e/v10/train_all.jsonl` (v9 rows + 711,616 npex-neighbour sims). The final checkpoint is `sft_e2e/v10/out/v2-20261120-154753/checkpoint-228125` [V] (`logs/cont12_v10/run.sh`, `build.sh`, `resume.sh` [V]).
  - **It is not A/B-clean:** it used the eval v4 split and npex-seeded (A/B-derived) neighbours (internal note `twelve-layer-eval-split.md`).
  - `v10/train_all.jsonl` was deleted on 11-28, and the `cont12` / `cont12_v6` directories are gone [V]. Only relevant if a CODEX1-v2-era notebook is chosen as a final submission (gap G11).
- **d24m line:** this is not a separate model. "dreams24" / "d24m" are notebook names for the 24-layer r4prod (later r5lprod) used as the main model; see the `make_nb_e2e_d24m*.py` docstrings [V].
- **DreaMS 2B, r5:** Qwen3.5-2B (`base2b_sv2`), 1 epoch on round-5 data, LR 3e-5, `e2e_dreams2b_r5/.../checkpoint-145356`, val 0.3955. Local A/B was −0.066 against r4. **Not used** (internal note `dreams2b-r5.md`; internal work log and 579–583: the continued run r1c ended at A 0.6619 / B 0.6241, also below r4).

---

## 10. How to rebuild (reconstructed scripts in `ms2smiles/repro/dreams/`)

Each of these three scripts carries a "RECONSTRUCTED, not the original command" header. They have only been syntax-checked (`bash -n` / `ast.parse`) and have never been run.

1. **`rebuild_dreams08b_lineage.sh`**: re-runs stages r1 → r2 → prod → rw → r4 → r4prod → r5l → r5lprod.
   - It calls the **original** `logs/e2e_clean/*.sh` scripts on copies whose `B=` output root is rewritten to a fresh `NEWB`, and whose timestamped run directories are replaced by the rebuilt ones.
   - It symlinks the preserved inputs (§5) into `NEWB`.
   - It reproduces the three manual stops (300k, 150k, 120k) without `MAX_STEPS`, so the cosine schedule matches.
   - It recreates the `.zst` files that later stages read.
   - Usage: `NEWB=/fresh/dir STAGES="r1 r2 prod rw r4 r4prod r5l r5lprod" bash ms2smiles/repro/dreams/rebuild_dreams08b_lineage.sh`.
   - Expect about 125 GPU-hours on an RTX 5090, and weights that are close but not bit-identical.
2. **`stage_kaggle_dreams_dataset.sh CKPT SLUG OUT`**: rebuilds the 17-file dataset layout of §8 with hard links. It does not upload.
3. **`extract_nb_dreams_modules.py NOTEBOOK --out DIR`**: decodes the embedded DreaMS modules and the sha pins of a shipped notebook, for an audit against §2.3.

**Shortcut that the preserved intermediates allow:**
- Every `train.jsonl` for #1, #2 and #4–#8 is still on the HDD, as plain or `.zst` files [V].
- The prod data (#3) equals the r4prod file as a row multiset.
- So each training stage can be re-run directly from its `train.jsonl` and its parent checkpoint with the command in the "script" column: the stage's train step only, skipping the data step.

---

## 11. Gaps and best approximate rebuild

| # | Gap | Impact | Best approximation |
|---|---|---|---|
| G1 | GPU training is not bit-reproducible: bf16 autocast, flash-attn, ms-swift lazy-tokenisation worker order. In the original run, rw crashed once and resumed (`rw_chain.out`); checkpoint-120000 predates the crash. | Rebuilt weights differ numerically; LB within noise is expected but unproven. | Same scripts, seeds and checkpoints (§10). Keep the shipped weights (sha-pinned Kaggle datasets plus HDD checkpoints) as the reference artefacts. |
| G2 | Three stages were stopped by hand at 300k, 150k and 120k. The stop only exists as a log and `stop_at_300k.sh`. | Schedule ambiguity if someone uses `MAX_STEPS`. | `run_stop_at` in `rebuild_dreams08b_lineage.sh` (full-epoch schedule, stop after checkpoint-N). |
| G3 | The CE-fill v4u model checkpoint (`$B/cefill/v4u/model.pt`) and its training log are deleted. Only its 80 eV output store survives (`magma_smoke/ce80_cefill/work`, about 124 MB) [V]. | The 80 eV blocks in real rows cannot be regenerated from code alone. | Ship `ce80_cefill/work/{meta.parquet,peaks.npz}` as an intermediate. Alternatively retrain with `cefill_train.py` (v4u settings unknown beyond the code defaults) and re-run `ce80_glacier.py gen`. *12-16:* the training commands of the chain v1 → v3 → v4u were recovered from the session records: [repro/cefill/rebuild_cefill_v4u.sh](repro/cefill/rebuild_cefill_v4u.sh) (code unchanged, `torch.manual_seed(0)`). |
| G4 | `val_a400_dreams.jsonl` (the A-group val set) has no build script. | Val loss only; does not affect weights except checkpoint choice, which was always the final or a fixed step. | Ship the file (1.25 MB) [V]. *12-16:* build commands recovered: [repro/build_val_a400.sh](repro/build_val_a400.sh). The file itself is not shipped (competition spectra of the A molecules). |
| G5 | GLACIER simulation stores (about 60 GB in total) and the pool and keep-list builders (`c40_pool.py`, `dreams08b_keep.py`, `rw_select.py`, `lotus_sim_prep.py`, `coco_nbr_select.py`) depend on the GLACIER `ft_C_prod.pt` side and on public DBs. | The largest compute and the largest provenance surface. | Treat the stores as intermediates (all present [V]). Rebuild per REPRODUCE_GLACIER.md. The simulation scripts are `logs/e2e_clean/c40_sim.sh`, `c30_chain.sh SIM=1`, `sim_coconut_gap.sh` and `logs/sim_lotus07*.sh`. |
| G6 | The prod `train.jsonl` (#3) was deleted, and the r1/r2/rw/r4/r4prod data are zstd-compressed. Bash associative-array iteration order sets the per-store `sim3_rows` seeds in `dreams08b*.sh` and `r5l*`. | Byte-exact data rebuild depends on the same bash version. | Use the preserved `train.jsonl(.zst)` files. r4prod = prod rows re-shuffled. |
| G7 | The DreaMS port verification script `dreams_ft/verify_port.py` is missing. Fidelity is recorded only in the `dreams_model.py` docstring and task_archive 11-13 ("0 missing"). | Auditors cannot re-verify the port against the official `dreams` package. | Re-verify with the official pluskal-lab/DreaMS code: compare backbone outputs on a few spectra. Its `graphormer='direct'` mode exists for this. |
| G8 | The `small_vocab2` census inputs (older training files listed in `small_vocab2/run.sh`) are partly gone. | Only the vocabulary choice; the tokenizer itself is preserved. | Ship `small_vocab2/tokenizer` and `new2old.json` [V], and keep `base_sv2` (Apache-2.0) as an intermediate. |
| G9 | ~~cont2prod not covered~~ **closed 12-15**: the final submissions use our retrain `wuliaokaola/casmi26-e2e-cont2prod-08b` (sha `fe62305d…`), documented in REPRODUCE_CONT2PROD.md. | – | – |
| G10 | Licence label CC-BY-NC-4.0 on both DreaMS Kaggle datasets. | *12-15:* checked, no conflict found (Rules 2.5a exemption; LICENCE_NIST_AUDIT.md). Relabel only if the hosts ask. | Relabel to CC-BY-4.0 or Apache-2.0-compatible with DreaMS attribution, if the rules require it. Needs a user decision. |
| G11 | *(n/a for the final submissions: no CODEX1-v2-era notebook was selected, and dreams12v10 is mounted but never read in ownnmr9.)* The 12-layer `dreams12v10` lineage (cont12 → v6 → v7 → v10) is incomplete: v10 data deleted, pre-v7 checkpoints gone. It is not A/B-clean. | Only if a CODEX1-v2-era notebook (0.556) is selected. | Ship the v7 and v10 checkpoints [V] as intermediates; `logs/cont12_v10/{build,run,resume}.sh` hold the commands. |
| G12 | The repo modules have drifted from the copies embedded in the notebooks (§2.3). | A reviewer running repo code could get slightly different behaviour (opt-in switches only, by our reading). | Use the notebook as the source of truth; extract it with `extract_nb_dreams_modules.py`. |
| G13 | The URL of the SSL weight download is not logged. | Minor. | Re-download from HF `roman-bushuiev/DreaMS` and check sha256 `4b73da58…`. |
| G14 | *(resolved 12-16)* The training record of **cont2** (sha `6271d5a9…`), the starting checkpoint of cont2prod. It was first listed as the teammate's run, but cont2 was trained by us on 11-26 (clean 0.8B run 2 → cont2). | Closed. | Lineage, data builds and logs: [REPRODUCE_CONT2PROD.md](REPRODUCE_CONT2PROD.md) §2 and `logs/training/{clean08b_run1,clean08b_run2,cont2}/`. |
