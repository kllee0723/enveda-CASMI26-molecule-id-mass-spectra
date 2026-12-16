# FPNet notes (base / rerank / production)

Updated: 2026-11-22. Related documents: for data rules see [DATA_CONTRACT.md](DATA_CONTRACT.md) (current exclusion policy box); for the submission process see [SUBMISSION.md](SUBMISSION.md).

## 0. What FPNet is

- **Input / output**: the input is the MS/MS spectra of one molecule (several spectra of the same structure and the same ion mode can be merged, up to 8); the output is a 10,226-dimensional vector z, one value per bit of the 10k fingerprint (10,226 bits).
- **Scoring**: the score of a candidate structure c = f(c)·z, where f(c) is the 10k fingerprint of c (0/1, read from the cache, [DATA_CONTRACT.md](DATA_CONTRACT.md) rule 14).
- **Model**: the architecture follows the public FPNet (`casmi/fpnet.py`): 8 layers, d 512, about 49.7 million parameters.
- **Code**:
  - model and data access: `fpnet_cmp/v3/code/casmi/`;
  - training: [fpnet_sim_train2.py](fpnet_sim_train2.py) (base), [fpnet_rank_sim.py](fpnet_rank_sim.py) (rerank / production);
  - data building: [fpnet_clean_prep.py](fpnet_clean_prep.py).

An FPNet goes through two training stages; it is a usable model only after both stages are trained:

1. **base**: trained from scratch, learns the overall spectrum → fingerprint mapping.
2. **rerank**: continued training on top of base, specifically to separate isomers with the same molecular formula.

**production is not a third stage**; it is a retrain of the same two stages on all data, used as the submission version.

## 1. The three phases at a glance

| | base | rerank (ranking stage) | production (production version) |
|---|---|---|---|
| Purpose | Learn the spectrum → fingerprint mapping from scratch; mainly separates structures of similar mass | Specifically separates isomers with the same formula (the hardest class to separate once the truth ranks near the top) | For submission: retrain the recipe already validated on the clean version, using all data |
| Starting point | Random initialisation | The base checkpoint | base (all data) → rerank (all data) |
| Script | fpnet_sim_train2.py | fpnet_rank_sim.py | The same two scripts, see the switches in section 3 |
| Data | Real spectra in the work directory (`work/`) + old GLACIER simulated spectra, with held-out / excluded structures removed according to the exclusion rule | Same work directory | Same data, no structure excluded |
| Negatives | 63 per spectrum, sampled at random from candidate-pool structures within a ±10 ppm window of the true mass | Per spectrum: itself + up to 200 same-formula candidate-pool structures, padded with random structures if fewer than 50; optional HARDNEG: 16 of them replaced by same-formula structures whose PubChem fingerprints are most similar (taken from the nearest 32) | Same as left |
| Loss | ① cross-entropy of f·z over (truth + 63 negatives) ② per-bit fingerprint BCE ③ element-count smooth-L1; the three terms are summed | Ranking loss only: f·z z-standardised within the same list, ×4, then cross-entropy (no BCE, no element term) | Same as left |
| Sampling | Half uniform over spectra, half uniform over structures; merging spectra of the same group as augmentation | Same as left, merge probability 0.3, no other augmentation | Same as left |
| Hyperparameters | Batch 256, LR 3e-4 (warm-up, then cosine down to 2%). The old practice trained for a fixed time of 5 h (about 230k–250k steps), so more data meant fewer epochs: sim3 6.4, clean about 4, oldab5h about 2.0. **From 11-22, length is set by epochs with `--epochs`** | Batch 32, LR 1e-5, AdamW wd 0.01, gradient clipping 1.0; previously a fixed 110k steps (= 3.52 M lists, which is 0.38 epoch on the sim3 data and only 0.11 epoch on the oldab data). **From 11-22, length is set by epochs with `RANK_EPOCHS`** | Same as left |
| Evaluation | Every 20k steps during training: MRR@25 on real spectra of A / B (split into np / npex / tims), within the ±10 ppm window of the candidate pool | After training, with [fpnet_clean_eval.py](fpnet_clean_eval.py) (clean candidate pool) and [fpnet_pubpool_eval.py](fpnet_pubpool_eval.py) (the same public pool as the LB) | No local evaluation (the data contains A/B); rely on the result of the corresponding clean version, with the LB as final confirmation |
| Where it is used | Standalone submission (sim3 base = LB 0.371); starting point of rerank | **The only FPNet used in the e2e submission** (see section 4) | Replaces the rerank model in the submission |

**Why two stages**
- rerank carries up to 200 candidates per spectrum, so the batch can only be 32, and it is much slower than base. Training from scratch with the ranking loss alone for the same time, the model sees far fewer spectra.
- rerank has no per-bit BCE and no element term, so training it from scratch lacks a dense learning signal. Therefore the mapping is first learned with cheap random negatives and the three-term loss, and then the ranking is fine-tuned with expensive isomer negatives at a low learning rate of 1e-5.
- "One-stage training" (the base three-term loss + some same-formula negatives, batch 256) has not been tried; it can serve as a control experiment later.

## 2. Training data

### 2.1 Real spectra
- Source: all real spectra of `data/train.parquet`, about 2.54 M.
- Spectra with a precursor error > 50 ppm are removed (data generation contract).

### 2.2 Simulated spectra: only simulations from the old GLACIER production version (ft_C_prod, plan v5)
The team lead decided on 11-22: the new GLACIER (clean_v1 / prodC) is used only for local validation, not for production, and nothing is re-simulated with it; its simulated spectra have been deleted. Both the clean version and the production version use the following 11 stores:

| Store | Contents | Structures |
|---|---|---|
| `ms2smiles/sim3_v5final/npex` | npex neighbourhood, T ≥ 0.5 | 1.21 M |
| `ms2smiles/sim_ext2m/final` | npex neighbourhood, 0.466 ≤ T < 0.5 | 0.93 M |
| `ms2smiles/sim3_v5final/coconut` | COCONUT | 0.39 M |
| `ms2smiles/sim_coconut_nbr/final`, `nbr07/final`, `nbr50/final` | Three tiers of COCONUT neighbours | 0.33 + 0.26 + 0.66 M |
| `ms2smiles/sim_pcnp/final_s0` … `final_s3` | PubChem natural products | 4 × 0.416 M |
| `ms2smiles/sim_ext3m/final` | ext3m | 0.87 M |

- In total 6.12 M structures (6.07 M keys after deduplication), about 29.17 M simulated spectra.
- Stores not used: sim3_v5delta / v5rest (intermediate results of v5final); mceA4, spec3e6, pubchem_glacier, sft_*, simC_ft (earlier GLACIER generations); sim_clean (new GLACIER, deleted).

### 2.3 Exclusion rule (only this one)
- **Clean version (for local evaluation)**:
  - eval v4 A + B are held out, labelled `hold`, and used as the evaluation set;
  - the other structures in exclude_ab_v1 are labelled `drop`, i.e. the neighbours of A/B (spectral similarity > 0.7, or 10k fingerprint T > 0.9); they are neither trained on nor evaluated, 13,547 keys in total;
  - **C and the neighbours of C stay in training**;
  - training uses `--holdout hold,drop`; the positives and negatives of rerank also exclude hold / drop.
- **Production version**:
  - set `NO_EXCLUDE=1` when building data, nothing is excluded;
  - base training uses `--holdout none`; rerank sets `ALL=1`.
- **Obsolete**: old rule 12 (exclude T ≥ 0.6 against all old evaluation sets), eval v3. The rerank default has been switched to the new rule; the old behaviour is enabled only with `LEGACY_RULE12=1`. On 11-22 the old rule was used by mistake, and positives were 43% fewer.
- **Hold out B only** (`HOLD_GROUPS=B`): used only when needed, not normally.

### 2.4 Data building (fpnet_clean_prep.py)
- **Input**: the work directory, the code directory, the directory of each simulation store.
- **Output** (`work/`):
  - `spec_*`: spectra, loaded into memory as a whole block at the start of training, about 9–11 GB;
  - `pool_*`: candidate pool, the 710k public pool + new structures, fingerprints placed on the GPU as a whole block, about 9 GB;
  - `train_structs`, `split`.
- **Switches**:
  - `NO_EXCLUDE=1`: production version, no exclusion;
  - `HOLD_GROUPS=AB|B`: held-out groups of the clean version;
  - `PREP_WORKERS`: number of RDKit processes; 23 when the machine is idle;
  - `STRUCT_CACHE_DIRS`: reuse structure keys, formulas and fingerprints computed by earlier data builds.
- **Structure cache**: RDKit results are written to `work/sim_structs_cache*`, covering all structures before exclusion. When the same set of simulation stores is rebuilt they are reused directly and RDKit is not run again (RDKit on 6.12 M structures takes about 1.6 h; reading the cache about 1 min).
- **Memory**: the raw fingerprints (16,551 bits) must be expanded in chunks (200k structures per chunk). On 11-22 all 6.07 M structures were expanded at once, which needed about 100 GB, and swap filled up.
- When one key has several SMILES spellings (tautomers / stereo), the fingerprint is taken from the first spelling; about 0.3% of keys therefore differ by a few hundred bits from another spelling. This is inherent to deduplicating by key and is not counted as an error.

## 3. How to run each version

```bash
AP=/home/ri/Dev/arc26/.venv/bin/python; C=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi
# build data (clean version A+B); for the production version use NO_EXCLUDE=1
PREP_WORKERS=23 STRUCT_CACHE_DIRS=... $AP ms2smiles/fpnet_clean_prep.py RUN_DIR $C/fpnet_cmp/v3/code SIM_DIR_1 ... SIM_DIR_11
# base: clean version --holdout hold,drop; production version --holdout none
$AP ms2smiles/fpnet_sim_train2.py --code $C/fpnet_cmp/v3/code --run RUN_DIR --hours 5 --eval_every 20000 --eval_groups 3000 --workers 12 --holdout hold,drop --tag TAG
# rerank: clean version excludes hold/drop by default; production version adds ALL=1; optional HARDNEG=dir NHARD=16
FPW=RUN_DIR $AP ms2smiles/fpnet_rank_sim.py OUT_DIR RUN_DIR/TAG_final.pt 110000
```

- **CPU pinning**: training uses P-cores 0–13; other jobs must not compete with training for the same cores (on 11-22 core contention made training 4 times slower).
- **npex fine-tune** (`NPEX_FT=npex_rows.npy`, half of each batch comes from npex real spectra, about ×20): **not done by default**, see section 5.

## 4. How it is used in the submission

> **Superseded for the final submissions (12-15):** both final picks ship `fpnet_rank_prodreal.pt` (sha `f825a0db…`) and do no test-time training (`FP_EPOCHS = 0`); see [REPRODUCE_FPNET.md](REPRODUCE_FPNET.md) §1. The text below describes the 11-22 state.

**There is only one FPNet in the submission**: the rerank version `fpnet_rank_sim3_final.pt`. It is `fpnet_rank_sim3/fpnet_rank_final.pt` (md5 ce8615f5…), stored in the Kaggle dataset `wuliaokaola/casmi26-fpnet-rank`, which also holds the spectral-library fingerprint cache. e2e v18 / v6 / v6b and the e2e side of the fusion all use it, in two places:

1. **Adding PubChem candidates**: for the top 3 formulas, take the top 300 PubChem same-formula structures by FPNet f·z (`fp_query_z.py`, offline), and take the union with the top 100 by 10k fingerprint.
2. **Online fine-tune + scoring**: starting from it, fine-tune for 3 rounds (LR 3e-6, ranking loss) jointly on the candidates of all test molecules and the timsTOF neighbours from the spectral library, then give each candidate an f·z score. The final ranking adds 1.0·z(FPNet), applied only to molecules whose e2e rank-1 vote share is ≤ 0.3.
   - **All candidates must be scored**: scoring only the top 25 and filling the rest with the minimum halves the gain.

midx uses the FPNet that comes with the public pipeline, not one we trained.

**Standalone submission** (FPNet only, 710k public pool, f·z) is used to compare different models: notebook `casmi26-fpnet-sim3-only`, just swap the model.

## 5. Model list and results

| Model | Data / method | Local A / B MRR@25 (clean candidate pool) | LB | Status |
|---|---|---|---|---|
| Public full1 | Public FPNet | – | 0.318 (standalone) | Reference |
| sim3 base (`fpnet_sim3/full5h_final.pt`) | Real spectra + 6.79 M old simulated spectra (first tier of the npex neighbourhood, 1.02 M structures + COCONUT), 1,200 eval v4 molecules held out, 5 h | 0.676 / 0.683 (has seen neighbours of A/B, optimistic) | **0.371** (standalone) | Starting point of rerank |
| sim3 rerank (`fpnet_rank_sim3`) | sim3 base + ranking stage 110k steps, excluded by old rule 12, no hard negatives | 0.697 / 0.704 | In e2e (from v16) | **Used in the submission** |
| prod (`fpnet_prod/rank` → `npexft`) | All sim3 data without exclusion, ranking stage + HARDNEG 16 → npex fine-tune 1,480 steps | Not evaluable (has seen A/B) | 0.358 (standalone, npexft version) | Abandoned: npex fine-tune is harmful |
| clean base / rank2 (`fpnet_clean`) | New GLACIER simulations + old COCONUT simulations, A+B held out | 0.659 / 0.661 → 0.684 / 0.669 | – | Obsolete (new simulations abandoned) |
| **oldab line** (`fpnet_oldsim_b`: base 2ep → clean rerank → production) | All old simulations + real spectra, base 2 epochs; production includes A/B | Clean rerank, public pool A/B 0.750 / 0.732, npex 0.601 / 0.610, tims 0.834 / 0.790 | **0.354** (standalone, production) | Not swapped into e2e: standalone LB follows tims; e2e replay ties with sim3 rerank |
| ~~oldab5h~~ (`fpnet_oldsim_b`, training started 11-22 22:09) | All old simulations of section 2 (6.07 M structures, 29.17 M spectra) + real spectra, A+B held out, A/B neighbours excluded, C kept, 5 h | Training | – | Clean version: after training, continue with rerank and compare with sim3 rerank under the same rule |

**Lessons**
- **Effect of the ranking stage**: it improves results both on the clean candidate pool and on the same public pool as the LB. The two key points are same-formula negatives and the standardisation of f·z.
- **The original FPNet already has a ranking loss**, but it uses mass-window negatives and unstandardised f·z, so the effect is different.
- **Temperature ×8, using only the hardest negatives, all-instrument data, a 2nd round**: none was better.
- **npex fine-tune**: on the public pool, npex rose from 0.731 to 0.899, but np dropped 0.016–0.017; LB 0.358, below 0.371. The npex fine-tune mainly memorised npex itself and does not generalise. **Not done by default.**
- **(11-23) The LB of a standalone FPNet submission follows the local tims subgroup** (sim3 base high on tims → 0.371; oldab high on npex, low on tims → 0.354): judge standalone effect by tims, and judge the effect inside e2e by an npex A+B pipeline replay.
- **Judging FPNet changes**: use npex as the reference (npex subgroup of A/B, public-pool evaluation). Gains only on tims do not carry over to the LB (11-21 timsTOF spectral-library fine-tune: local +0.040, LB −0.003).
- **Candidate pools**: the clean candidate pool contains simulated PubChem neighbours and many isomers, so it is harder than the public pool. Both must be looked at.

## 6. Evaluation focus (11-24 team lead: "If training continues, the evaluation focus should be the recall of candidate expansion, not only ranking metrics. Record this.")

FPNet's main contribution in the e2e pipeline is **candidate expansion**: PubChem extra candidates = 10k-fingerprint top 100 ∪ FPNet f·z top 300 (adding it in v18 gave +0.029 LB, v18b 100→300 +0.007). The ranking term (1.0 × z, gate 0.3) has a moderate weight, and its increment shrinks as the model gets stronger (removing it locally: 80k steps A −0.039 / B −0.010, 220k steps A −0.022 / B ≈0). So when continuing training / swapping models:

- **Primary metric = recall**: for A/B held-out molecules, among "PubChem structures with their own formula" ranked by f·z, the fraction whose truth is in the top 100 / top 300 (mainly the npex subgroup).
- Ranking metrics (MRR@25, rank 1) are secondary.

## 7. rerank + real spectra (11-24)

Continued training of the clean rerank for 0.1 epoch (98,461 steps), with 16 of the 32 lists in each batch coming from real spectra (prio_real_rows), hard negatives 16/32. Public-pool evaluation: A 0.772 / B 0.756 (npex 0.632 / 0.630); clean rerank 0.750 / 0.732 (npex 0.601 / 0.610); sim3 rerank 0.761 / 0.755 (npex 0.556 / 0.585). The share of real spectra is FPNet's main weakness. Process memory during training: data about 24 GB of anonymous memory, constant; the file pages of the mmap'd hard-negative table can reach 30+ GB (reclaimable) and push out swap; this is not a leak. production should be run on its own, and the hard-negative table should be read per row.
