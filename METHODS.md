# CASMI 2026: method description (team *Ignis in Specu*, 2nd place)

The narrative overview of our solution is the published Kaggle write-up, [2nd place: an end-to-end spectrum-to-SMILES model](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/writeups/2nd-place-an-end-to-end-spectrum-to-smiles-model). This document complements it with the detailed technical description that Rules 2.5b asks for: architecture, preprocessing, losses, training details and hyperparameters. It also points to the reproduction steps. Every number below comes from the documents or code of this repository. Each section ends with a **Sources** line. "Not documented" means the repository does not record that fact.

Terms used throughout:
- **npex**: `enveda-np-examples`, the competition library closest to the test set; 250 molecules.
- **A/B/C**: our three held-out evaluation groups of 400 molecules each (§8).
- **Production model**: a model retrained on all data, A/B included. These are the models that ship.
- **10k fingerprint**: the 10,226-bit fingerprint, read from the PubChem FingerprintIndex.

---

## 1. Overview

| | Kernel | Public | Private |
|---|---|---|---|
| **Pick 1: fusion** (determines our rank) | `wuliaokaola/casmi26-fusion-midx2-ownnmr9` v2 | 0.551 | **0.486** |
| Pick 2: e2e alone | `wuliaokaola/casmi26-e2e-r18r-r5m4pgfc-own2` v3 | 0.551 | 0.483 |

**Pick 2** is our own end-to-end (e2e) pipeline:
- spectrum-conditioned language models predict the molecular formula, then sample SMILES;
- candidates are expanded with PubChem same-formula structures;
- candidates are re-scored with four model log-likelihoods, a fine-tuned GLACIER forward model, our FPNet fingerprint model and database priors.

**Pick 1** runs the same e2e pipeline with one extra scoring term, `0.5·z(1/rank)`. The rank comes from **midx2**, our rebuild of a public retrieval stack. Every model and dataset of Pick 2 is also used by Pick 1.

**What is ours.** All five checkpoints loaded for prediction are trained by us:
- four spectrum-to-SMILES models: r5lprod, mix4prod, mix5 and cont2prod;
- FPNet;
- the fine-tuned GLACIER `ft_C_prod`, which simulated all our synthetic training spectra.

**What is public.**
- Pretrained bases: Qwen3.5-0.8B, the DreaMS SSL encoder, and the ms-pred GLACIER/ICEBERG MassSpecGym checkpoints.
- Structure databases: PubChem, COCONUT, LOTUS and NPAtlas.
- In Pick 1, the code and recipes of the public retrieval notebooks. We rebuilt their datasets as our own (§7).

All 28 mounted datasets are owned by `wuliaokaola/` and public. No NIST library, NIST-trained model or NIST-derived table is among the data and models we added; the competition's own `train.parquet` cannot be traced below the library level, so for its rows we rely on the hosts' curation ([LICENCE_NIST_AUDIT.md](ms2smiles/repro/final/LICENCE_NIST_AUDIT.md)).

Sources: [README.md](README.md), [DELIVERY_README.md](ms2smiles/repro/final/DELIVERY_README.md) §1, §7, [FROZEN.md](ms2smiles/repro/final/FROZEN.md) §0–3, [LICENCE_NIST_AUDIT.md](ms2smiles/repro/final/LICENCE_NIST_AUDIT.md).

## 2. Data and preprocessing

**Competition data.**
- The only real spectra are those of `train.parquet`: 2,539,608 MS/MS spectra of 275,810 structures from 11 libraries. The largest are enveda-180 (1,153,785), pluskal_ms2 (527,581) and riken (347,171).
- [prep.py](prep.py) converts the file to meta / peak / structure tables.
- Real training rows are drawn by [build_data.py](ms2smiles/build_data.py). Each row holds one (structure, library) group with up to 4 spectra of that structure.

**Data-generation contract.** These rules apply to every training set:
1. Drop spectra whose precursor m/z is more than 50 ppm from the theoretical value.
2. Keep spectra at 20–50 ppm, but write the theoretical neutral mass into the prompt.
3. e2e rows keep only the 10 test adducts (`--test_adducts`).
4. Keep precursor m/z ≤ 1200 (GLACIER pool).
5. Remove peaks above precursor + 2 Da (rule 13, which mirrors the hidden-test cleaning).
6. Treat collision energy as a list:
   - a spectrum with more than one CE value counts as merged;
   - the key for planning and statistics is (adduct, CE list);
   - prompts write `20,40,60 eV (merged)` for merged spectra and `40 eV` for single energies.

**Prompt format of the e2e models.**
- The prompt holds:
  - neutral mass and polarity;
  - in half of the rows, the formula with per-element counts;
  - an `Instrument:` line (the source instrument for real rows; simulated rows are written as timsTOF since 11-25);
  - up to 4 spectra with adduct and CE text.
- Rows without a formula in the prompt answer `<formula>\n<SMILES>` ("formula-first").
- The target is canonical SMILES in half of the rows and RDKit random SMILES in the other half ([canon_mix.py](ms2smiles/canon_mix.py)).
- Peak encoding differs between the two encoder families:

  | | Own peak encoder (mix4prod, mix5, cont2prod) | DreaMS encoder (r5lprod) |
  |---|---|---|
  | Peaks per spectrum | ≤ 32 | 64 |
  | Intensity filter | ≥ 1 % of the base peak | floor 0.001 (real) / 0.0316 (simulated) |
  | Intensity scale | linear | √I |

- At inference, `E2E_SPEC_SELECT=polint` chooses up to 4 spectra:
  - first, per polarity, the spectrum with the highest base peak;
  - then the rest, ordered by base-peak intensity.

**Small vocabulary.** The Qwen tokenizer is reduced to the 871 ids the data uses ([small_vocab.py](ms2smiles/small_vocab.py)). The embeddings are sliced to match.

**External data.**
- Structures only, used for simulation and candidates: PubChem (tier of 105.9 M rows, rebuilt by us with [build_pubchem_tier.py](ms2smiles/repro/build_pubchem_tier.py)), filtered COCONUT (445,833 structures), LOTUS and NPAtlas.
- Spectral libraries used only at inference for the library check (§6): our rebuild of GNPS-full (with the 117 GNPS-NIST14-MATCHES rows removed) and harmonised MassBank.
- No external spectrum enters training of any of our models.

**Held-out exclusion for development models.** Production models use all data.
- `exclude_ab_v1` (11-21 rule): the A/B molecules plus their neighbours, defined as spectral entropy similarity > 0.7 or 10k Tanimoto > 0.9; 13,547 keys.
- "A/B invisible" (11-27 rule): additionally drop `ab_derived_v1`, the 1,541,215 simulated structures that were selected only because an A/B molecule was a seed.
- [check_exclusion.py](ms2smiles/check_exclusion.py) must report 0 A/B hits before any training run starts.
- The three key lists are not shipped, because they are derived from competition data. They are regenerated by [make_exclude_ab_v1.py](ms2smiles/repro/make_exclude_ab_v1.py), [make_ab_derived_v1.py](ms2smiles/repro/make_ab_derived_v1.py) and [make_struct_file_all.py](ms2smiles/repro/make_struct_file_all.py).

Sources: [DATA_CONTRACT.md](ms2smiles/DATA_CONTRACT.md), [REPRODUCE_E2E_MIX.md](ms2smiles/REPRODUCE_E2E_MIX.md) §2–3, §5, [REPRODUCE_DREAMS.md](ms2smiles/REPRODUCE_DREAMS.md) §3, §5.1, §7, [REPRODUCE_ASSETS.md](ms2smiles/REPRODUCE_ASSETS.md) §1–2, [midx2_deps.md](midx2_deps.md) rows 1–2, [README.md](README.md) "Data Provenance".

## 3. Forward model: GLACIER fine-tune and simulation

**Model and base.**
- ms-pred `glacier.JointModel`, 15.1 M parameters.
- Initialised from the public MassSpecGym checkpoint, which the hosts permitted in discussion 761105.
- We added a depth-4 fragment class (+257 parameters) and a merged-CE set module ("mode C", [glacier_mce.py](ms2smiles/glacier_mce.py)).

**Labels.** MAGMA fragment annotation of `train.parquet` spectra, run through a Rust core ([rust/magma_fast](rust/magma_fast)):
- depth 3 at 10 ppm, later depth 4 at 10 or 50 ppm depending on the library;
- two-layer filtering:
  - layer 1: a source-level decision per library;
  - layer 2, per spectrum: explained intensity ≥ 0.6 with ≥ 3 peaks at 10 ppm (or ≥ 0.7 with ≥ 4 at 50 ppm), and ≥ 50 % intensity left after an m/z < 60 cut;
- the resulting pool5 holds 1,438,288 spectra of 252,156 molecules.

**Training.**
- 12 chained trainings with [glacier_ft.py](ms2smiles/glacier_ft.py) (stages 1–8) and [glacier_ft_mce.py](ms2smiles/glacier_ft_mce.py) (stages 9–11).
- Optimiser: AdamW, weight decay 0, 100 warm-up steps, then cosine to 0, with gradient clipping.
- Loss: cosine loss on √(I/max) intensities; the fragment loss weight is kept as in the public checkpoint.
- Key stages:

| Stage | Data | Steps | LR | BS |
|---|---|---|---|---|
| 1 ft_full | 778,385 enveda-180 spectra (depth 3, 7 adducts) + npex C ×80 | 51,000 | 3e-5 | 16 |
| 2–7 base2 … e5 | adds missing [M+H]+ molecules, non-enveda libraries, [M−H]−, water losses; up to 1,404,477 rows | 27,770–87,779 | 1e-5 … 5e-5 | 16 / 32 |
| 8 e6 | pool5 draws, 2,537,558 rows, depth 4 | 79,298 | 5e-5 | 32 |
| 9–10 C base | e6 pool with CE lists + synthetic merged-CE rows (320,520) | 193,017 (5.5 h wall-clock budget) | 2.5e-5 | 16 |
| 11 **ft_C_prod** | npex A+B+C (1,173 spectra) ×20 + 23,460 replay rows | 2,932 | 1e-5 | 16 |

- The shipped weights carry sha256 `4f347c4e…`.
- Excluded from training: the A and npex-B molecules up to stage 10. Stage 11 deliberately sees all npex spectra, because it is the production step.

**Simulation** ([tt_sim_pipe2.py](ms2smiles/tt_sim_pipe2.py), fp32, about 2,300 spectra/s on one RTX 5090):
1. Structure lists:
   - PubChem npex-range tiers by maximum 10k Tanimoto to the 250 npex molecules (T ≥ 0.5; 0.466–0.5; 0.445–0.466);
   - filtered COCONUT and three tiers of its PubChem neighbours;
   - PubChem natural products (NP-likeness ≥ 1);
   - later, LOTUS and its neighbours.
2. Acquisition plan v5 ([acq_plan5.py](ms2smiles/acq_plan5.py)):
   - each structure copies the (adduct, CE-list) set of one of its 10 nearest npex molecules with the same nitrogen status;
   - pattern weights are fitted so that the shares of spectra containing 35 / 50 / 80 eV match the LB probes (0.21 / 0.14 / 0.14), and the adduct shares match npex.
3. Every needed (adduct, single energy) pair is simulated.
4. Merged conditions are assembled as √(Σ wᵢIᵢ²), keeping the top 100 peaks ([sim3_v5_assemble.py](ms2smiles/sim3_v5_assemble.py)).
5. The 11 main stores total **29.17 M spectra for 6.12 M structures**. The LOTUS stores used by r5l / mix4prod come on top.
6. A known artefact, a peak at precursor + 1.00783 Da, is removed from simulated rows by `r5l_post.py hpeak` in r5lprod / mix4prod.

**Use.**
- Simulated rows are training data for the e2e models and FPNet. Before use they are downsampled above 500 Da to 18 % or 30 %, and noise is added (`noisify_rows.py --timstof`).
- At inference, `ft_C_prod` predicts each candidate's spectrum under every query condition. Its cosine to the query (√ query intensities) gives a scoring term (§6).

Sources: [REPRODUCE_GLACIER.md](ms2smiles/REPRODUCE_GLACIER.md) (a)–(d), [GLACIER.md](ms2smiles/GLACIER.md), [FPNET.md](ms2smiles/FPNET.md) §2.2.

## 4. Spectrum-to-SMILES models

**Architecture.**
- Base model: Qwen3.5-0.8B (HF snapshot `2fc06364…`). The vision tower is replaced by a spectrum encoder (ms-swift plugin [model_spec.py](ms2smiles/model_spec.py), [spec_encoder.py](ms2smiles/spec_encoder.py)). Spectra enter as one token per peak.
- Encoder families:
  - **Own peak encoder** (`PeakEncoder`), trained from scratch:
    - inputs: Fourier features of the peak's m/z and of its neutral loss to the precursor (32 wavelengths, log-spaced 0.002–2000 Da), plus 5 intensity features;
    - MLP of width 512 to the hidden size.
  - **DreaMS encoder**, main model only:
    - our PyTorch port of the pretrained DreaMS backbone ([dreams_model.py](ms2smiles/dreams_model.py)): 7 layers, d = 1024, about 95.5 M parameters;
    - input: 1 precursor row plus ≤ 64 peaks, padded to 65;
    - followed by `Linear(1024 → hidden)`; kept in fp32 inside fp16 inference.
- The language model has 24 layers, hidden size 1024 and the 871-id vocabulary.
- The encoder is fine-tuned end to end (ms-swift's `freeze_vit` flag does not reach the replaced module).
- The total parameter count after vocabulary reduction is not documented.

**Objective.** Supervised fine-tuning with token cross-entropy on the answer (formula line and/or SMILES), through `swift sft` in [train.sh](ms2smiles/train.sh). Further settings:
- full fine-tune, padding-free, flash-attention 2;
- AdamW with weight decay 0.1 (β2 0.95 and gradient clip 1.0 are recorded for the mix line);
- cosine schedule, seed 42;
- fp32 weights with bf16 autocast (pure bf16 weights were found to drop low-LR updates);
- one RTX 5090.

**Shipped models.** All are production models; their own data includes A/B.

| Model | Encoder | Lineage | Last stage: data, steps × BS, LR | Inference role |
|---|---|---|---|---|
| **r5lprod** (sha `5d189d43`) | DreaMS | r1 (7.52 M rows, LR 3e-5, stopped at step 300k) → r2 → rw → r4 → r5l (LOTUS) → r5lprod; every round 1 epoch, BS 24, LR 1e-5 after r1, max length 2048 | 3,044,708 rows (A/B-derived sims, real rows incl. A/B, LOTUS redraw); 126,863 × 24; 1e-5 | main sampler; vote weight 1.0; log P weight 1.5 |
| **mix4prod** (`a2dc0cb9`) | own | v4 … v13g (12 stages; ICEBERG, then public-GLACIER sims) → mix2 → mix3 → mix4 → mix4prod | 1,998,717 rows (real draws over all structures, A/B-derived npex sims, LOTUS block, COCONUT replay); 83,280 × 24; 1e-5 | top-up sampler ×0.5; vote 0.9; log P 0.75 |
| **mix5** (`22fc3874`) | own | … mix3 → mix5 | 3,181,414 rows (sim3 npex / COCONUT / ext2m / ext3m, heavy share 0.30; real rows + 80 eV CE-fill blocks); 132,559 × 24; 1e-5 | vote 0.9; log P 0.75 (its samples do not enter the pool) |
| **cont2prod** (`fe62305d`) | own | base → clean run 1 (LR 3e-5) → run 2 (2.7e-5) → cont2 (1e-5) → cont2prod | 1,398,890 rows (3 real draws 968,836; A/B + neighbour sims 3 × 13,485; replay 389,599); 58,288 × 24; 1e-5; warm-up 0.01; max length 768 | top-up sampler ×0.5; vote 0.7; log P 1.5 |

- Each stage is one epoch unless the cited document notes a manual stop.
- Every stage's `args.json` and loss log is under [logs/training/](logs/training/).
- CE-fill blocks: a DreaMS-based model, trained on `train.parquet`, predicts an 80 eV spectrum that is added to some real rows. Its checkpoint was deleted; its outputs survive.

Sources: [REPRODUCE_DREAMS.md](ms2smiles/REPRODUCE_DREAMS.md) §1–5, [REPRODUCE_E2E_MIX.md](ms2smiles/REPRODUCE_E2E_MIX.md) §1–5, [REPRODUCE_CONT2PROD.md](ms2smiles/REPRODUCE_CONT2PROD.md) §2–4, [spec_encoder.py](ms2smiles/spec_encoder.py) l.50–93.

## 5. FPNet (spectrum → fingerprint)

**Model.**
- The public FPNet architecture (`casmi.fpnet`): 8 layers, d 512, 49,686,780 parameters, randomly initialised.
- Input: up to 8 spectra of one molecule.
- Output: z ∈ ℝ^10226, one logit per bit of the 10k fingerprint.
- The score of a candidate c is f(c)·z, where f(c) is the candidate's 0/1 fingerprint.

**Data.**
- 2,539,608 real spectra (those > 50 ppm dropped) plus the 11 `ft_C_prod` stores: 31.5 M training spectra, 92.6 % simulated.
- Candidate pool: the 710,701-structure public pool plus all simulated structures, 6,351,261 in total.

**Training stages** (shipped file `fpnet_rank_prodreal.pt`, sha `f825a0db…`):

| Stage | Loss | Hyperparameters |
|---|---|---|
| Base (clean; A/B hold, neighbours dropped) | CE of f·z over the truth + 63 pool negatives within ±10 ppm, plus per-bit BCE (w 1.0), plus element-count smooth-L1 (w 0.1) | BS 256, AdamW LR 3e-4, wd 0.01, warm-up 2,000, cosine to 2 %, merge prob. 0.3; 2 epochs = 245,823 steps (resumed from step 20k) |
| Rerank | listwise softmax CE over z-standardised f·z × 4; list = truth + ≤ 200 same-formula pool structures (padded to 50), 16 replaced by hard negatives (nearest same-formula PubChem structures by 10k Tanimoto) | BS 32, LR 1e-5, wd 0.01; 0.38 epoch (374,150 steps) |
| rerank_real | same; 16 of 32 lists from real spectra | 0.1 epoch (98,461 steps) |
| **production_real** | same; `ALL=1` (nothing excluded), priority rows = real ∪ A/B spectra | 0.1 epoch (99,100 steps) |

**Two uses at inference.** No test-time training is done (`FP_EPOCHS = 0`).
1. Candidate arm: the top 300 PubChem same-formula structures by f·z for the top 3 formulas ([fp_query_z.py](ms2smiles/fp_query_z.py)).
2. Scoring term: `1.0·z(f·z)`, applied only when the e2e rank-1 sample share is ≤ 0.3. Both FPNet subprocesses run with `PYTHONHASHSEED=0`.

Sources: [REPRODUCE_FPNET.md](ms2smiles/REPRODUCE_FPNET.md) §1–4, [FPNET.md](ms2smiles/FPNET.md) §0–2.

## 6. Inference pipeline (both picks)

The pipeline runs on Kaggle with 2× T4, internet off, under the 9 h limit. It uses vLLM 0.20.1 (cu129, `TRITON_ATTN`) with a precompiled cache. The driver is `run_e2e18.py`, embedded in the notebooks; decode it with [decode_nb.py](ms2smiles/decode_nb.py). Steps per test molecule:

1. **Formula.**
   - Votes: 32 no-formula samples each from r5lprod (weight 1.0), mix4prod (0.9), mix5 (0.9) and cont2prod (0.7).
   - Candidates are scored as: formula enumeration (`explained`) + 0.01·ln(1 + PubChem count) + 0.05·ln(1 + Kaggle prior count) + 1.0·vote share.
   - The top 3 formulas are kept. Formulas that violate the adduct element rules are dropped:
     - water-loss adducts need ≥ 1 O;
     - [M−H]− needs O, N or S.
2. **Sampling** (r5lprod):
   - 160 / 64 / 32 SMILES for formula ranks 1–3, or 160 for rank 1 alone if its vote share is ≥ 0.5;
   - dual mode: half the samples under the plain prompt, half under the canonical one;
   - temperature 0.8, top-p 0.95, `--seed 0`.
   - mix4prod and cont2prod then sample 0.5× the same plan (80 / 32 / 16).
3. **Candidate expansion.** PubChem same-formula structures for the top 3 formulas: the 10k-fingerprint top 100 nearest to the 5 best samples, united with the FPNet f·z top 300.
4. **Scoring.** Every candidate gets:

   `key = 12.5·share′ + 2·[in DB] + 0.25·pop + 1.5·z(lp_r5lprod) + 0.75·z(lp_mix4prod) + 0.75·z(lp_mix5) + 1.5·z(lp_cont2prod) + 1.5·z(GLACIER cos) + 1.0·z(FPNet)[gate 0.3]`

   - share′: the candidate's share of the samples. Among database candidates the share is raised to the power 0.5 and rescaled to the original total.
   - pop: PubChem popularity prior.
   - lp: joint log P(formula + SMILES | prompt without formula), scored with HF prefix sharing.
   - z: standardised within the molecule; missing values take the molecule's minimum.
   - Order: by (tier, −key), where tier is the mass/formula match. Candidates are deduplicated by InChIKey-14.
   - Candidates with net charge, radicals, multiple components or adduct violations are removed.
5. **Library check** (bonus mode, rank 1 not locked; [lib_overlay.py](ms2smiles/lib_overlay.py)):
   - the check applies when a competition-library structure has entropy similarity ≥ 0.85, or an external hit has √-cosine ≥ 0.85;
   - the candidates are then the base top 25 plus those library structures;
   - each is scored 1/(3 + rank) + 0.05·[similarity ≥ 0.85], with rank counted from 0 and taken as 0 for structures not in the base list, and the top 25 are kept;
   - an external hit requires precursor within 10 ppm, same ion mode, √-cosine ≥ 0.80 and ≥ 4 peaks.
6. **Failure behaviour.**
   - Stage deadlines are off (`E2E18_STAGE_DL=0`). Every stage runs to completion.
   - Any failed step is retried once, then the whole e2e result is discarded.
   - Pick 2 first writes a library-cosine fallback ([lib_cosine_fallback.py](ms2smiles/lib_cosine_fallback.py)): same ion mode, 10 ppm, maximum √-cosine. The e2e result replaces it only if e2e finishes within 8.5 h.

Sources: [headers/e2e_r18r_r5m4p.md](ms2smiles/headers/e2e_r18r_r5m4p.md), header cells of the frozen notebooks ([own2](ms2smiles/repro/final/own2_e2e/casmi26-e2e-r18r-r5m4pgfc-own2.ipynb), [ownnmr9](ms2smiles/repro/final/ownnmr9_fusion/casmi26-fusion-midx2-ownnmr9.ipynb)), [infer_e2e.py](ms2smiles/infer_e2e.py) (`--formula_source fused`, `--adaptive_vote`, `--temperature`), [pcf_post.py](ms2smiles/pcf_post.py), [REPRODUCE_DREAMS.md](ms2smiles/REPRODUCE_DREAMS.md) §7, [DELIVERY_README.md](ms2smiles/repro/final/DELIVERY_README.md) §3, §6.

## 7. Retrieval side (Pick 1 only): midx2 and the fusion

**midx2.** The public "midx" notebook stack (V66AG frozen pipeline + neural scorers + consensus), with every component that lacks training or generation code removed:
- E: the Engine-2 "ours" ranker;
- A: the analog ranker;
- J: five third-party scorers;
- F: FR3-25 re-ranking;
- all public-LB overlays (VT, e160 and others).

The Engine-2 ranker training table was rebuilt (T). Every remaining third-party dataset was rebuilt or re-verified and re-published under `wuliaokaola/casmi26-midx2-*`; [midx2_deps.md](midx2_deps.md) records the evidence item by item.

Inside midx2:
- the ICE / GLACIER / N1 stages have no time budget;
- any midx cell exception or degradation marker discards the whole midx output (all-or-nothing);
- a watchdog declares midx failed if it has not finished 6.5 h after notebook start.

**Fusion.** When midx2 succeeds, its base list adds one scoring term to the e2e key:

`+ 0.5·z(m)`, with m = 1/(midx rank) for e2e candidates in the midx top 25 (rank 1 → 1), else 0.

- The submission is the e2e list.
- If midx fails, the term is dropped and the plain e2e list is submitted.
- If e2e fails, the midx base list is submitted. If both fail, every row is `C`.
- The e2e side keeps a single 8.80 h check.

Sources: [midx2.md](midx2.md) §1–4, [midx2_deps.md](midx2_deps.md), [logs/MIDX2_REPRO.md](logs/MIDX2_REPRO.md), [midx.md](midx.md), ownnmr9 header and `run_e2e18.py` midx-term block (§6 sources).

## 8. Evaluation protocol for decisions

- **Groups.** Eval v4 has three disjoint groups A/B/C of 400 molecules each ([make_holdout.py](ms2smiles/make_holdout.py)):
  - each group holds 240 timsTOF, 77 other-NP and 83 npex molecules, split by identity group;
  - 64 per group simulate class 1 (only the query library's spectra leave training);
  - the rest are class 2 (all spectra of the identity group leave);
  - for class 3, the group is masked from every database at evaluation time.
- **Use.** Choices were made on A. B was looked at once, at the end. C and its neighbours stay in training.
- **Metric.** MRR@25 on InChIKey-14, reported per subset with npex first, because npex is closest to the test set.
- **Statistics.** Changes were compared per molecule with paired bootstrap 95 % CIs; examples are the GLACIER evaluation and the midx2 local comparisons. Rebuilt checkpoints are accepted with the same procedure: 10,000 resamples of molecules, accepted if the CI lower bound is ≥ −0.02 ([paired_mrr.py](ms2smiles/repro/paired_mrr.py)).
- **Clean versus production models.** Development models are trained on A/B-clean data. Production models have seen A/B, so they have no clean local score; they were judged only by the public LB.

Sources: [make_holdout.py](ms2smiles/make_holdout.py) docstring, [DATA_CONTRACT.md](ms2smiles/DATA_CONTRACT.md) 11-27 box item 6, [GLACIER.md](ms2smiles/GLACIER.md) "Four experiments with high-energy QTOF spectra" (paired bootstrap by collision energy), [midx2.md](midx2.md) §4b, [REPRODUCE_E2E_MIX.md](ms2smiles/REPRODUCE_E2E_MIX.md) §9, [REPRODUCE_FPNET.md](ms2smiles/REPRODUCE_FPNET.md) §2.

## 9. Reproduction steps

| Component | Document | Main code |
|---|---|---|
| Frozen submissions, datasets, sha pins, environment | [FROZEN.md](ms2smiles/repro/final/FROZEN.md), [DELIVERY_README.md](ms2smiles/repro/final/DELIVERY_README.md), [env/](env/) | [decode_nb.py](ms2smiles/decode_nb.py) |
| Main model r5lprod (DreaMS) | [REPRODUCE_DREAMS.md](ms2smiles/REPRODUCE_DREAMS.md) §10 | [repro/dreams/](ms2smiles/repro/dreams/), [train.sh](ms2smiles/train.sh) |
| mix4prod, mix5 | [REPRODUCE_E2E_MIX.md](ms2smiles/REPRODUCE_E2E_MIX.md) §7 | [build_mix4_data.sh](ms2smiles/repro/build_mix4_data.sh), [build_mix5_data.sh](ms2smiles/repro/build_mix5_data.sh), [build_data.py](ms2smiles/build_data.py) |
| cont2prod | [REPRODUCE_CONT2PROD.md](ms2smiles/REPRODUCE_CONT2PROD.md) | [repro/cont2prod/](ms2smiles/repro/cont2prod/) |
| FPNet | [REPRODUCE_FPNET.md](ms2smiles/REPRODUCE_FPNET.md) §7, [FPNET.md](ms2smiles/FPNET.md) | [repro/fpnet/](ms2smiles/repro/fpnet/), [fpnet_sim_train2.py](ms2smiles/fpnet_sim_train2.py), [fpnet_rank_sim.py](ms2smiles/fpnet_rank_sim.py) |
| GLACIER fine-tune and simulation | [REPRODUCE_GLACIER.md](ms2smiles/REPRODUCE_GLACIER.md), [GLACIER.md](ms2smiles/GLACIER.md) | [repro/glacier/](ms2smiles/repro/glacier/), [tt_sim_pipe2.py](ms2smiles/tt_sim_pipe2.py) |
| Training-data rules (all models) | [DATA_CONTRACT.md](ms2smiles/DATA_CONTRACT.md) | [check_exclusion.py](ms2smiles/check_exclusion.py) |
| Priors, inference packages, caches | [REPRODUCE_ASSETS.md](ms2smiles/REPRODUCE_ASSETS.md) | [pc_formula_count.py](ms2smiles/pc_formula_count.py) |
| Retrieval side (Pick 1) | [midx2.md](midx2.md), [midx2_deps.md](midx2_deps.md), [logs/MIDX2_REPRO.md](logs/MIDX2_REPRO.md) | [build_v4g_own.py](ms2smiles/repro/build_v4g_own.py) |
| Licences / NIST audit | [LICENCE_NIST_AUDIT.md](ms2smiles/repro/final/LICENCE_NIST_AUDIT.md), [third_party/README.md](third_party/README.md) | — |

**Known limits.**
- GPU training is not bit-deterministic.
- RDKit random-SMILES spellings are not seeded, so rebuilt data matches the original in distribution, not byte for byte.
- Unrecorded random seeds (GLACIER fine-tune, `canon_mix` of mix2 / mix4) prevent byte-identical rebuilds; the recipes are complete. We read the hosts' forum replies as not requiring bit-exact reproduction, but this is not confirmed for our package ([REPRODUCIBILITY_DISCLOSURE.md](REPRODUCIBILITY_DISCLOSURE.md) §4).
- Deleted intermediates are rebuildable from recovered commands: the CE-fill model ([rebuild_cefill_v4u.sh](ms2smiles/repro/cefill/rebuild_cefill_v4u.sh)) and the group-A validation files ([build_val_a400.sh](ms2smiles/repro/build_val_a400.sh)). The ms-pred tree used for MAGMA is shipped in [third_party/ms-pred_src_used/](third_party/ms-pred_src_used/).
- Each document lists its remaining gaps, for example GLACIER's wall-clock-stopped C base. [REPRODUCIBILITY_DISCLOSURE.md](REPRODUCIBILITY_DISCLOSURE.md) summarises what was re-run and what is recipe only.
