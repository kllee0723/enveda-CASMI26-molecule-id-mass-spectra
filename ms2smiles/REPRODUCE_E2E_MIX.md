# Reproducing the spectrum-to-SMILES models mix4prod, mix5 and mix4 (Qwen3.5-0.8B fine-tunes)

Written 2026-12-11 for the CASMI 2026 reproducibility requirement (Kaggle Discussions 764288 / 762314). It lists, for every
training stage from the public base model to the three submitted checkpoints:

- the parent checkpoint, the training data and its recipe, and the build and training commands;
- the hyper-parameters and the checkpoint hash where one exists;
- what still exists on disk, what was deleted, and how each missing piece can be regenerated.

Everything in this file was checked against the run logs, `args.json` files and scripts on disk on 2026-12-11. Where a fact comes
only from our dated work notes (`task_archive_2026-11-19.md`, `task.md`; internal, not published), the note is cited.

**Updated 2026-12-15 to the frozen final submissions** (`ms2smiles/repro/final/FROZEN.md`): fusion `casmi26-fusion-midx2-ownnmr9`
v2 (private 0.486) and e2e-alone `casmi26-e2e-r18r-r5m4pgfc-own2` v3 (private 0.483). The model roles in §1 were re-read from the
embedded driver of both frozen notebooks (decoded with `ms2smiles/decode_nb.py`; line numbers below refer to the decoded
`run_e2e18.py` of ownnmr9, own2 embeds the same driver). §6, §8 and §9 carry the 12-15 status.

Path conventions: `B=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles` (data HDD). `work/` is the repository-local
work directory (git-ignored). Repository paths are relative to the repository root.

## 1. The submitted models

| model | checkpoint (local) | sha256 of `model.safetensors` | parent | role in the final submissions (own2 v3 and ownnmr9 v2) |
|---|---|---|---|---|
| **mix4prod** | `$B/v13g_mix4prod/out/v0-20261211-020022/checkpoint-83280` | `a2dc0cb9323c00c50f6ca8f5ad3b47fe0c1f48f4330639812e7a762812ab7673` | mix4 ckpt-78556 | Kaggle dataset `casmi26-e2e-mix4prod`. Copied over the mix4 files into `/tmp/e2e_model` (l.168-183, sha asserted). Uses: **candidate top-up sampling** at 0.5 × the main model's per-formula budget (80/32/16, `_TOPUPS`, lines 129-195 of the code string exec'd at l.255), **formula vote** weight 0.9 (`XV4_W`), **HF joint log P** weight 0.75 (`LP4_W`, passed as `lp2`, l.591) |
| **mix5** | `$B/v13g_mix5/out/v1-20261117-232812/checkpoint-132559` | `22fc38747411aa322cbddc7eebaf074e8ee9d89799008d0ce33ce89c84222012` | mix3 ckpt-78744 | Kaggle dataset `casmi26-e2e-mix5` (sha asserted, l.216-223). `MIX5_VOTE, MIX5_LP = True, True` (l.224). Uses: **formula vote** (32 samples per molecule, weight 0.9, `votes5.jsonl` passed via `--extra_votes_w`), **HF log P** weight 0.75 (`LP5_W`, passed as `lps`, l.591). Its samples do **not** enter the candidate pool. A failed mix5 stage stops the e2e run (`_e2e18_fail`, all-or-nothing rule) |
| **mix4** | `$B/v13g_mix4/out/v0-20261113-033303/checkpoint-78556` | `26c63d37643f87884e2b0f85c60082f16a687732b8d149e4f9c12f92ecc39b44` | mix3 ckpt-78744 | Kaggle dataset `casmi26-e2e-mix4` is still mounted but its **weights are not used**: it supplies the tokenizer, `config` template, code files and `formula_prior.json` of the `/tmp/e2e_model` slot (l.135, l.170), and `model.safetensors` / `config.json` are then overwritten by mix4prod (l.173-174). mix4 matters as the parent of mix4prod |

All three hashes were recomputed on 2026-12-11 and match the values pinned in the notebooks.

**mix2 and mix3 are not loaded by either final submission**; they matter only as ancestors (mix2 → mix3 → mix4 / mix5 → mix4prod).

The other e2e models of the final submissions are documented elsewhere: the main model dreams08b **r5lprod** (sha `5d189d43…`,
main sampling + vote 1.0 + log P 1.5) in [REPRODUCE_DREAMS.md](REPRODUCE_DREAMS.md), and **cont2prod** (sha `fe62305d…`, top-up
sampling 0.5× + vote 0.7 + log P 1.5) in [REPRODUCE_CONT2PROD.md](REPRODUCE_CONT2PROD.md). In total: candidates are sampled by 3
models (r5lprod, mix4prod, cont2prod), the formula vote uses 4 (+ mix5), and the final key has 4 log P terms (r5lprod 1.5, mix4prod
0.75, mix5 0.75, cont2prod 1.5).

Further hashes:

| checkpoint | sha256 |
|---|---|
| mix4 checkpoint-60000 (not used) | `834d93af…` |
| mix5 checkpoint-120000 (not used) | `3d7921ca…` |
| v13g checkpoint-100000, `$B/eval_ckpts/q08b_v13g_100000` (parent of mix2) | `02b46fe9bd2a524315df255527bfb8cc0122209a8d1f2bad61cb557d2f7214aa` |
| v7ff converted to the small vocabulary, `$B/small_vocab2/q08b_v7ff_sv2` | `35ad45653e3bc72a2613f22b15344c7087df21d9e012500b64b3ea51f37e44de` |
| mix3 checkpoint-78744 (Kaggle pin; local file deleted) | `eeea6053c7b2211b2e06c9f630fab4ea94f470c610d722edd9d57efc3feeb4dd` |

## 2. Software, hardware, model

- **Base model:** `Qwen/Qwen3.5-0.8B` from the Hugging Face Hub, snapshot `2fc06364715b967f1860aea9cf38778875588b17`.
  The vision tower is replaced by a spectrum encoder (`SpectrumVisual` / `PeakEncoder`), defined in the ms-swift plugin
  `ms2smiles/model_spec.py` and `ms2smiles/spec_encoder.py`:
  - one token per peak; m/z and precursor m/z are sent as bytes;
  - Fourier features of m/z and neutral loss, then an MLP projection;
  - the encoder is trained from scratch at stage v4.

  Full fine-tuning throughout. `args.json` reports `freeze_vit=True`, but the encoder weights do change between checkpoints
  (checked on 12-11 for v7ff_sv2 → v13g → mix4).
- **Training:**
  - ms-swift 4.2.0 `swift sft` through `ms2smiles/train.sh`;
  - transformers 5.8.0, torch 2.11.0+cu129, flash-attn 2.8.3, datasets 4.8.4, accelerate 1.13.0;
  - "arc26" venv at `/home/ri/Dev/arc26/.venv`;
  - one RTX 5090 (32 GB).
- **Data building:**
  - repository venv `.venv`: RDKit 2026.09.1, numpy 2.5.4, pandas 3.1.0;
  - CPU only, pinned to cores 8-23.
- **Row format:**
  - prompt: neutral mass and polarity; the molecular formula with per-element counts in half of the rows; from mix2 on an
    `Instrument:` line; up to 4 spectra as `<spec>{"p":…,"pk":[[mz,I],…]}</spec>` blocks; at most 32 peaks, intensity ≥ 1 % of
    the base peak, linear intensity;
  - target: a random SMILES, or (from v7fp32 on) in half of the rows the canonical SMILES under the prompt
    "Canonical SMILES of the molecule:" (`canon_mix.py`);
  - rows without a formula answer `<formula>\n<SMILES>` ("formula-first", `formula_first_rows.py`, from v5ff on);
  - from mix4 on, merged-CE spectra are written `20,40,60 eV (merged)` (`--ce_list`).
- **Small vocabulary:** from v7fp32 on, the tokenizer is reduced to 871 ids (`ms2smiles/small_vocab.py`, outputs in
  `$B/small_vocab2/`). The script is in recovered/small_vocab2_run.sh.

## 3. Upstream data and NIST statement

| source | what was used | where it enters |
|---|---|---|
| Competition training data `data/train.parquet` (host-provided) | 2,539,608 MS/MS spectra of 275,810 structures from 11 libraries (`ingest_lib`): enveda-180 1,153,785; pluskal_ms2 527,581; riken 347,171; gnps 220,849; massbank 101,727; mona 92,416; spectraverse 50,933; msdial 40,765; drug_plus 2,545; enveda-np-examples 1,184; masaryk 652 | **the only source of real spectra** for all stages (`prep.py` → `work/meta.parquet`, `peaks.npz`, `structs.parquet`; `ms2smiles/build_data.py`); also the fine-tuning data of our GLACIER weights and of the CE-fill model |
| PubChem (structures only) | `data/external/pubchem/CID-SMILES.gz`, `CID-Mass.gz`; NP-like subset `casmi/pubchem_np/pubchem_np.parquet`; PubChem tier / fingerprint arrays from the public Kaggle datasets `dmitriigluzdov/casmi26-pubchem-popularity-prior` and `dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets` | structures to simulate (PubChem-NP for v4–v13g; nearest neighbours of the npex molecules for mix2–mix5: `ext2m_list.py`, `ext3m_list.py`) |
| COCONUT (structures only) | `data/external/coconut/coconut_csv_lite-10-2026.csv` | structure-only aux rows (v2–v7: `build_aux.py` → `work/ms2smiles/aux_coconut.jsonl`); structures to simulate (all stages from v3) |
| LOTUS (structures only) | LOTUS flag of the PubChem tier (`lotus_sim_prep.py`, `casmi/external/lotus/`) | mix4prod only (LOTUS structures and their PubChem neighbours, simulated) |
| ICEBERG, MassSpecGym `msg_all` weights | Kaggle package `ahmedberatozer/casmi26-iceberg` (`ms2smiles/sim_iceberg.py`) | simulated spectra of v3–v13g (PubChem-NP, COCONUT) |
| GLACIER (ms-pred JointModel) | base = public ms-pred MassSpecGym `best.ckpt`. v13g used the public weights unchanged (`sim_glacier.py`). mix2–mix4prod used our fine-tunes on `train.parquet`: 11-08 per-adduct weights (mix2); `magma_smoke/prod_e6/ft_prod.pt` (mix3); `magma_smoke/mce4/prod/ft_C_prod.pt` (mix4, mix5, mix4prod). | simulated spectra; fine-tuning documented in `ms2smiles/GLACIER.md` |
| CE-fill v4u (our model, trained on enveda-180 spectra from `train.parquet`) | predicted 80 eV spectra (`$B/magma_smoke/ce80_cefill`) | mix5 only: one extra 80 eV block in 41k + 41k + 8k + 8k real rows (`mix5_ce80.py`) |

**NIST exposure.**

- **Real spectra.** No real spectrum from outside `train.parquet` entered any of these models. A scan of every string column of
  `train.parquet` (12-11) finds no NIST provenance text. The 74 matches of "NIST" are random letters inside InChIKeys. The file
  has no per-spectrum source column below the library level, so we rely on the host's curation for that level.
- **Simulators.** Both start from MassSpecGym weights (ICEBERG `msg_all`; ms-pred GLACIER `best.ckpt`), which the host listed as
  permitted. Our GLACIER fine-tunes used only `train.parquet`.
- **External libraries.** The external reference library used at inference time (fusion notebooks, `ms2smiles/lib_overlay.py`)
  drops NIST-derived rows (e.g. GNPS-NIST14-MATCHES; rule 750330). It is not training data of these models.
- **Structure databases.** PubChem, COCONUT and LOTUS supply structures only, no spectra.

## 4. Lineage overview

LR = peak learning rate (cosine schedule, 3 % warm-up), BS = rows per step (gradient accumulation 1), seq ≤ 768 tokens,
AdamW (β2 0.95, weight decay 0.1), grad-norm clip 1.0, seed 42, padding-free. Precision: "bf16" = bf16 parameters;
"fp32" = fp32 parameters with bf16 autocast.

| # | stage | parent | training data (rows) | steps × BS, epochs | LR | prec. | data file status | build / train script status |
|---|---|---|---|---|---|---|---|---|
| 1 | v4 | Qwen3.5-0.8B | v2 + v2b real, ICEBERG COCONUT, ICEBERG PubChem-NP (1,676,754) | 139,730 × 12, 1 | 3e-5 | bf16 | **deleted** (raw structure lists present) | `ms2smiles/v4_pipeline.sh` (git) |
| 2 | v5 | v4 final | v2 + v2b + ICEBERG COCONUT + ICEBERG `sim2_rows` (2,165,227) | 180,436 × 12, 1 | 3e-5 | bf16 | **deleted** (`pubchem_np/sim2` raw shards present) | `ms2smiles/v5_pipeline.sh` (git) |
| 3 | v5ff | v5 final | formula-first of v4 + v5 sources (3,165,220) | stopped at 64,960 of 263,769; **ckpt-60000** | 1e-5 | bf16 | **deleted** | recovered: `repro/recovered/v5ff_ff_pipeline.sh` (+ row log) |
| 4 | v6ff60 | v5ff 60k | `$B/train_v6_ff.jsonl` (2,118,201) | 176,517 × 12, 1 | 1e-5 | bf16 | **present** | recovered `v6ff60_ff6_pipeline.sh`; data build not recorded (formula-first of present inputs, see §5) |
| 5 | v7ff | v6ff60 final | `$B/train_v7_ff.jsonl` (676,761) | 56,397 × 12, 1 | 1e-5 | bf16 | **present** | recovered `v7ff_ff7_pipeline.sh` |
| 6 | small vocab | v7ff final | none (conversion) | – | – | – | – | recovered `small_vocab2_run.sh`; output **present** |
| 7 | v7fp32 | `small_vocab2/q08b_v7ff_sv2` | `$B/train_v7_canonmix.jsonl` (170,000) | 14,167 × 12, 1 | 1e-5 | fp32 | **present** | recovered `v7fp32_pipeline.sh`, `v7canon_pipeline.sh` |
| 8 | v9 | v7fp32 ckpt-14167 | `$B/train_v9_mix.jsonl` (2,118,201) | 88,259 × 24, 1 | 1e-5 | fp32 | **present** | recovered `v9_data_build.sh` (+ log) |
| 9 | v10b | v9 ckpt-88259 | `$B/train_v10_mix.jsonl` (2,032,467) | 84,687 × 24, 1 | 5e-6 | fp32 | **present** | recovered `v10_pipeline.sh`, `v10b_train.sh` |
| 10 | v11r | v10b ckpt-84687 | `$B/train_v11r_mix.jsonl` (263,473, real only) | 10,979 × 24, 1 | 5e-6 | fp32 | **present** | recovered `v11r_train.sh` |
| 11 | v12f | v11r ckpt-10979 | `$B/train_v12f_mix.jsonl` (67,162, real) | 2,799 × 24, 1 | 5e-6 | fp32 | **present** | recovered `v12f_train.sh` |
| 12 | v13g | v12f ckpt-2799 | `$B/train_v13g_mix.jsonl` (3,675,163) | 153,132 planned, **ckpt-100000** used | 5e-6 | fp32 | **present**; ckpt-100000 **present** | recovered `v13g_train.sh`, `v13g_train2.sh` |
| 13 | mix2 | v13g ckpt-100000 | ~2,071,776 rows × 2 epochs planned | 172,648 planned, **ckpt-129000** used | 1e-5 | fp32 | **deleted** (npex block and 2 of 4 real draws present) | **lost** → `repro/build_mix2_data.sh` |
| 14 | mix3 | mix2 ckpt-129000 | 1,889,848 | 78,744 × 24, 1 | 1e-5 | fp32 | **deleted** (real draws present; simulation deleted) | chain2/3 **survive** (rows2.sh, real_rows.sh, heavy_cut.py lost) → `repro/build_mix3_data.sh` |
| 15 | **mix4** | mix3 ckpt-78744 | 1,885,337 | 78,556 × 24, 1 | 1e-5 | fp32 | **deleted** (all inputs present) | **lost** → `repro/build_mix4_data.sh` |
| 16 | **mix5** | mix3 ckpt-78744 | 3,181,414 (`train30.jsonl`) | 132,559 × 24, 1 | 1e-5 | fp32 | **deleted** (all inputs present or rebuildable) | **survive** (`logs/e2e_mix5/`; copies in `repro/recovered/mix5_*`) → `repro/build_mix5_data.sh` |
| 17 | **mix4prod** | mix4 ckpt-78556 | `$B/v13g_mix4prod/train.jsonl` (1,998,717) | 83,280 × 24, 1 | 1e-5 | fp32 | **present** (with all intermediates) | **survive** (`logs/e2e_mix4prod/`; copies in `repro/recovered/mix4prod_*`) |

Validation sets: stages 1–7 `work/ms2smiles/val_fold0_v2.jsonl#500`; 8–12 `val_fold0_v3_500.jsonl`; mix2/mix3
`work/ms2smiles/instr_v3/val_fold0_v3_500.jsonl`; mix4/mix5 `work/ms2smiles/instr_v3ce/val_fold0_v3_500.jsonl`; mix4prod
`work/ms2smiles/val_ab/val_a400_instr.jsonl`. All are present. Validation loss is only monitored; checkpoint choice is
recorded per stage.

Training logs (swift `run sh:` line with the full command line, dataset sizes, loss curve):

- stages 1–12: `$B/train_q08b_<stage>_fold0.log` (v4 first part: `work/ms2smiles/train_q08b_v4_fold0.log`);
- mix4 / mix5 / mix4prod: `$B/v13g_mix{4,5,4prod}/train.log` and the `args.json` and `logging.jsonl` of each output directory;
- mix2 / mix3: logs deleted; their parameters come from the surviving `chain2.sh` / `chain3.sh` and the notes.

## 5. Stage details

Real-spectrum draws are `build_data.py --fold 0 --atom_counts --train_only --seed S --tag T`, with extra flags noted per stage.

- Each draw gives one row per (structure, library) group, with up to 4 random spectra of that structure.
- A plain draw holds out the scaffold-fold-0 structures (20 %) and the enveda-np-examples spectra.
- `--struct_file $B/v12f_structs.json` instead draws exactly the fold-0 structures outside eval v3 (a "top-up" draw, ~67k rows).
- Files are written to `work/ms2smiles/train_fold0_<tag>.jsonl`.

### Stages 1–3: v4, v5, v5ff (all data deleted)

- **v2 / v2b real draws** (`work/ms2smiles/train_fold0_v2.jsonl` 263,474 rows, `_v2b` 263,469): deleted; **restored exactly on 12-15** (§6).
  - Seeds were not logged. The usual pattern was default seed 0 for `v2` and seed 1 for `v2b`.
  - Regenerate with `build_data.py --fold 0 --atom_counts --tag v2 [--seed 0]` and `--tag v2b --seed 1`, plus `--no_mass_filter`
    (they predate the 11-11 precursor-mass rule).
- **ICEBERG COCONUT** (`$B/sim_coconut/aux_coconut_sim.jsonl`, 149,818 rows): deleted; **restored exactly on 12-15** (§6).
  - Recipe: `sim_iceberg.py` on `work/ms2smiles/aux_coconut.jsonl` (present), [M+H]+ at 20/40/60 eV, top 32 peaks, +0.5 mDa.
- **ICEBERG PubChem-NP** (`casmi/pubchem_np/sim/pubchem_np_sim.jsonl`, 999,993 rows): deleted.
  - Structure list `pubchem_np/pubchem_np_sim_src.jsonl` is present; `sim_iceberg.py` (non-raw mode) regenerates it.
- **`pubchem_np/sim2_rows.jsonl`** (1,488,466 rows): deleted.
  - Rebuild: `build_sim_rows.py --src_dir pubchem_np/sim2 --workers 16` from the present raw ICEBERG shards (`pubchem_np/sim2/run.sh`).
- **Stage data:**
  - v4 = v2 + v2b + aux_coconut_sim + pubchem_np_sim;
  - v5 = v2 + v2b + aux_coconut_sim + sim2_rows;
  - v5ff = `formula_first_rows.py` over all five files (3,165,220 rows; `repro/recovered/v5ff_train_v5_ff_rows.log`).
- **Training:** commands are in `ms2smiles/v4_pipeline.sh`, `v5_pipeline.sh` and `repro/recovered/v5ff_ff_pipeline.sh`.
  - v4 crashed at step 30,467 (disk full) and resumed from checkpoint-28000 weights. The already-trained batches were skipped;
    the optimizer and schedule restarted (`work/ms2smiles/train_q08b_v4_fold0.log` + `$B/train_q08b_v4_fold0_resume.log`).
  - v5ff was stopped by hand after the 60k evaluation; `checkpoint-60000` was kept as `eval_ckpts/q08b_v5ff_fold0_60k`.
- **Checkpoints:** v4 final, v5 final and v5ff 60k are deleted.

### Stages 4–5: v6ff60, v7ff (data present)

- `train_v6_ff.jsonl` (2,118,201) = formula-first of:
  - v2 + v2b + aux_coconut_sim (676,761);
  - `pubchem_np/sim2_rows_adp.jsonl` (931,828; ICEBERG sims made timsTOF-like with `build_sim_rows.py --policy work/ms2smiles/adduct_policy.json --tims_ces`, present);
  - `pubchem_np/sim1raw_rows_adp.jsonl` (509,612, present).

  The exact formula-first command is not recorded. The counts are exact, and `formula_first_rows.py` is deterministic (fixed shuffle seed 29).
- `train_v7_ff.jsonl` (676,761) = formula-first of v2 + v2b + aux_coconut_sim. It is present, so the deleted v2 / v2b /
  aux_coconut_sim rows survive inside it in formula-first form.

### Stages 6–7: small vocabulary, v7fp32 (present)

- `repro/recovered/small_vocab2_run.sh`: `small_vocab.py census → tokenizer → verify → convert` on v7ff final gives
  `$B/small_vocab2/q08b_v7ff_sv2` (present, 871 ids).
- `train_v7_canonmix.jsonl` = `canon_mix.py build --src train_v7_ff.jsonl --n 170000` with the default seed 11
  (`repro/recovered/v7canon_pipeline.sh`).
- Training as in `repro/recovered/v7fp32_pipeline.sh`; the `run sh` line is in `$B/train_q08b_v7fp32_fold0.log`.

### Stages 8–12: v9, v10b, v11r, v12f, v13g (data present; scripts recovered)

- **v9** (`v9_data_build.sh`): `train_v7_ff` + formula-first of `sim2_rows_adp` + `sim1raw_rows_adp`, then `canon_mix --seed 13`.
- **v10b** (`v10_pipeline.sh` builds the data; `v10b_train.sh` trains at LR 5e-6; the LR 1e-5 run `v10` was aborted at step 22,500):
  - real draws v2c / v2d (seeds 2, 3);
  - ICEBERG rows re-drawn with seed 2: `sim2_s2` 931,772 + `sim1raw_s2` 509,188 + ICEBERG COCONUT `coconut_s2` 64,564;
  - `canon_mix --seed 21`;
  - inputs also kept as `.zst` in `$B/v10_data/`.
- **v11r** (`v11r_train.sh`): real-only draw v2e (seed 4), `canon_mix --seed 41`.
- **v12f** (`v12f_train.sh`): draw v2f (seed 5, `--struct_file v12f_structs.json`), `canon_mix --seed 51`.
- **v13g** (`v13g_train.sh` builds the data; `v13g_train2.sh` re-runs the leak check without the 49 npex val-loss rows and trains):
  - real v2g / v2h / v2i / v2j (seeds 6–9; i, j with `--struct_file`): 263,470 + 263,476 + 67,159 + 67,161;
  - ICEBERG re-drawn with seed 3: `sim2_s3` 932,902 + `sim1raw_s3` 509,551 + `coconut_s3` 64,805;
  - GLACIER, public MassSpecGym weights: `sim_coconut_glacier/coconut_gl_s2.jsonl` 64,456 + `sim_pubchem_glacier/pubchem_gl_s2.jsonl` 1,442,183 (both present);
  - `canon_mix --seed 61`, 3,675,163 rows;
  - the run ended at ~108k of 153,132 steps; checkpoint-100000 (present) is the parent of mix2.

### Stage 13: mix2 (data and weights deleted; recipe reconstructed)

Recipe sources:

- `task_archive_2026-11-19.md`, item "v13g + 模拟谱 + 全部真实谱 + 仪器行，2 epoch (= mix2)";
- the surviving `$B/v13g_npex05/run.sh` (copy: `repro/recovered/v13g_npex05_run.sh`).

Starting point and data:

- Start: `$B/eval_ckpts/q08b_v13g_100000`.
- **npex-range GLACIER sims:** `cache_rows.py` over `sim_cache_npex`.
  - The cache held the first 1,018,503 PubChem structures by maximum Tanimoto (≥ 0.5) to any enveda-np-examples molecule,
    simulated for all adducts.
  - Eval keys were excluded.
  - The output `$B/v13g_npex05/rows.jsonl` (1,018,503 rows, built 11-08 22:08) **survives** and is most likely the npex block of mix2.
- **COCONUT GLACIER sims:** `cache_rows.py` over `sim_cache_coconut` (395k structures, 1.69M spectra, same per-adduct weights as
  the npex cache). The cache is **deleted, but regenerable**:
  - the per-adduct weight map was recovered from the 11-08 session record (`[M+H]+`, `[M+Cl]-` and the four water-loss adducts:
    `magma_smoke/base2/ft_base2.pt`; `[M-H]-`, `[M+CH2O2-H]-`, `[M+K]+`: `base3/ft_base3.pt`; `[M+Na]+`: `specialists/na/ft.pt`;
    `[M+NH4]+`: `specialists/nh4_full/ft.pt`; all four files present). When it was set (13:33 JST) only `adduct_[M+H]+` had started,
    with base2 before and after, so the whole cache used this map;
  - `sim_cache.py prepare --source coconut` is deterministic; re-run on 12-16 it gives 394,792 structures (198,836 with N, 195,956
    without) and 1,688,601 planned spectra, identical to the original log;
  - `build_mix2_data.sh` (default `COCO_SRC=orig`) writes this `config.json`, then runs prepare, the GLACIER simulation and
    `cache_rows.py`. Remaining differences: GLACIER batch padding (mean cosine 0.9998) and unseeded random-SMILES spellings.
    Not run by us (cost ~1.7M GLACIER spectra); listed as unverified in `REPRODUCIBILITY_DISCLOSURE.md` §2.
- **Real rows:** v13g's four draws v2g–v2j (661,266 rows).
  - v2i / v2j **survive** in `work/ms2smiles`.
  - v2g / v2h are deleted; regenerate with seeds 6 / 7 and `--no_mass_filter`.

Pipeline and training:

- `add_instr.py`: real rows get the instrument class of their source library from `meta.parquet`; sims get `--fixed GLACIER`.
  Then formula-first and `canon_mix` (seed not recorded). There was no heavy-molecule cut yet.
- Exclusion list `v13g_mix2/exclude_ik14.json` (2,091 keys) = eval v3 structures (994) ∪ eval v4 holdout (1,200).
  - `repro/build_exclude_ik14_mix2.py` rebuilds it **byte-identical** to the surviving copy `$B/v13g_npex05/exclude_ik14.json`
    (checked 12-11).
  - The same 2,091-key list is what `logs/e2e_mix5/rows.sh` loaded from `v13g_mix2/` ("exclude keys 2091").
- Training (chain2/3 and notes): LR 1e-5, BS 24, gradient checkpointing off, fp32 + bf16, 2 epochs = 172,648 steps planned.
  - Output `v13g_mix2/out/v1-20261109-002804`.
  - The submitted and continued checkpoint is **checkpoint-129000** (~1.49 epochs; the cosine schedule was set for 2 epochs).
  - Implied rows per epoch: 172,648 / 2 × 24 ≈ 2,071,776, i.e. COCONUT ≈ 392k rows.
- Local weights deleted; the original survives as our Kaggle dataset `casmi26-e2e-mix2` (downloaded 12-15 to `$B/repro_e2e/kaggle_mix2/`, §6).

### Stage 14: mix3 (data and weights deleted; scripts mostly survive)

The surviving `$B/magma_smoke/prod_e6/chain1.sh`, `chain1b.sh`, `chain2.sh` and `chain3.sh` (copies in `repro/recovered/mix3_prod_e6_*`) contain the whole recipe:

- **GLACIER production weights:** `magma_smoke/prod_e6/ft_prod.pt` (**present**) = e6 + npex A+B × 20 with equal replay, LR 1e-5, bs 16.
- **Simulation:**
  - acquisition plan v2 (`logs/sim_plan_v2/plan_npex.jsonl` 1,214,154 and `plan_coconut.jsonl` 391,386 structures, **present**);
  - `sim_cache2.py run --workers 6 --pipe 4 --pipe_cpu 3` into `$B/sim2/{npex,coconut}`, ~6.8M spectra: **deleted**.
- **Rows** (chain2.sh step e):
  - `cache_rows.py` with `--exclude_ik14 v13g_mix2/exclude_ik14.json`;
  - `heavy_cut.py` > 500 Da to 18 % (seed 1 npex, seed 2 COCONUT);
  - `add_instr --fixed GLACIER`;
  - real rows `real_v3{g,h,i,j}` = `add_instr` of `work/ms2smiles/train_fold0_v3{g,h,i,j}.jsonl` (**present**; seeds 6–9 with `--test_adducts`, 260,247 + 260,248 + 64,504 + 64,502 = 649,501);
  - formula-first, `canon_mix --seed 92`.
  - chain2's row step failed because `cache_rows.py` needs `<cache>/structures.jsonl`. It was re-run as `rows2.sh` (lost).
- **Training** (chain3.sh): from mix2 checkpoint-129000 on 1,889,848 rows (`chain3.log`), LR 1e-5, BS 24, GC off, fp32 + bf16, 1 epoch.
  - Result: `v13g_mix3/out/v0-20261111-063013/checkpoint-78744`.
- Lost pieces: `heavy_cut.py`, reconstructed as `repro/heavy_cut.py`. Its logic is copied verbatim from `ms2smiles/heavy_cut2.py`,
  whose docstring says it is heavy_cut.py with the share as a parameter.
- Local weights deleted (Kaggle private dataset `casmi26-e2e-mix3`, pinned hash `eeea6053…`).

### Stage 15: mix4

Recipe sources:

- `task_archive_2026-11-19.md`, item "e2e mix4 = mix3 base + 1 遍" (11-12 23:40 – 11-13 08:16);
- `ms2smiles/sim3_rows.py` (docstring "e2e training rows for mix4");
- `logs/e2e_mix5/rows.sh`, which re-used mix4's format, cut and real files.

Data:

- **Simulation:** GLACIER C production `magma_smoke/mce4/prod/ft_C_prod.pt` (present).
  - Acquisition plan v5 (`acq_plan5.py`): per-structure adducts and CE lists aligned to enveda-np-examples and to 3 LB probes.
  - Merged-CE spectra are an "A-sum" of single-energy predictions (`sim3_v5_assemble.py`).
  - Store: `$B/sim3_v5final/{npex,coconut}` (**present**). npex = PubChem structures with maximum Tanimoto ≥ 0.5 to an npex molecule (1.21M); COCONUT 0.39M.
- **Rows:**
  - `sim3_rows.py <store> --exclude_ik14 v13g_mix2/exclude_ik14.json` with the default seed 1 (mix5 explicitly moved to "a new seed 21");
  - `heavy_cut.py` to 18 % > 500 Da (seed 1 npex, 2 COCONUT) → npex ≈ 919k, COCONUT ≈ 323k rows;
  - `add_instr --fixed GLACIER`.
- **Real rows:** `real_v4{g,h,i,j}` = `add_instr` of `work/ms2smiles/train_fold0_v4{g,h,i,j}.jsonl`.
  - These **survive**: 257,930 + 257,927 + 63,556 + 63,554 = 642,967. The counts match `logs/e2e_mix5/rows.out`.
  - Draws: seeds 6–9 with `--test_adducts --ce_list`, the precursor-mass rule on; v4i / v4j are fold-0 top-ups via `--struct_file v12f_structs.json`.
  - The union covers 267,697 structures, including fold 0 and 372/400 + 373/400 of eval v4 groups A / B (checked 12-11).
- **Mixing:** formula-first, then `canon_mix` (seed **not recorded**).
  - Total 1,885,337 rows, of which ~1.197M contain a merged-CE spectrum.
  - `args.json`: `lazy_tokenize false`, save every 20,000 steps, eval every 10,000. Final train loss 0.2419.

Local evaluation at the time (eval v3, mixed 32 + 32 sampling): mix4 0.3978 vs mix3 0.3875.

### Stage 16: mix5

The surviving `logs/e2e_mix5/rows.sh` → `recut30.sh` → `run.sh` (copies with their `.out` logs in `repro/recovered/`):

- **Simulation stores** (all GLACIER C production, plan v5, **present**): `sim3_v5final/npex`, `sim3_v5final/coconut`,
  `sim_ext2m/final` (npex-neighbour tier 0.466 ≤ T < 0.5) and `sim_ext3m/final`.
- **Rows:**
  - `sim3_rows.py --seed 21 --part k/4`;
  - exclusion = mix2 keys + `local_eval/simtest` + `local_eval/v4ab` answers (2,577 keys);
  - `heavy_cut2.py` share **0.30** (seeds 1–4) → npex 1,077,481, COCONUT 378,640, ext2m 520,294, ext3m 562,032;
  - `add_instr --fixed GLACIER`.
- **Real rows:** mix4's `real_v4g..j` + 80 eV CE-fill blocks (`mix5_ce80.py`: 41,113 + 41,113 + 8,237 + 8,237 rows get one predicted 80 eV block).
- **Mixing:** formula-first, then `canon_mix --seed 94` → `train30.jsonl`, 3,181,414 rows. The first version at 18 % (`train.jsonl`, 2,809,296) and a 23.9 % version were not used for training.
- **Training:** from mix3 checkpoint-78744; LR 1e-5, BS 24, 1 epoch, 132,559 steps; final checkpoint used.

### Stage 17: mix4prod (production continuation; everything present)

`logs/e2e_mix4prod/data.sh` and `train.sh` (copies in `repro/recovered/`). This is one more epoch from mix4 on a **new** production dataset, not on mix4's data.

Data (all intermediates kept in `$B/v13g_mix4prod/tmp/`):

1. **Real rows (all structures):** draws seeds 71 / 72 with `--struct_file team_yamada/cont2_prod_20261130/lists/struct_file_all.json`.
   - All structures are included, also eval A/B (this is the production model).
   - Flags: `--atom_counts --test_adducts --ce_list`, plus `add_instr`.
2. **B block:** seeds 73 / 74, keeping only the structures mix4 never saw (2,825 rows).
   - Rule 13: peaks above precursor + 2 Da are removed (0 found).
   - Total real 648,717.
3. **A/B-derived npex-neighbour sims:** `ab_derived_v1.json` structures from sim3 npex > ext2m > ext3m, one row per structure,
   heavy share 0.18, cap 700,000.
4. **LOTUS block:** LOTUS self rows × 2 (138,993 each) + LOTUS neighbours (222,014), no heavy cut, 500,000 in total.
   - Keep / priority lists from `$B/e2e_dreams08b_r5l/tmp` (present).
   - A/B molecules excluded.
5. **COCONUT replay:** 150,000 rows, heavy share 0.18.

Post-processing and mixing:

- Sims get `add_instr GLACIER`; `r5l_post.py hpeak` removes the artificial precursor + 1.00783 Da peak (6.0 % of spectra).
- Formula-first, `canon_mix --seed 7611`, then `shuf` with seed stream 7612 → `$B/v13g_mix4prod/train.jsonl`, 1,998,717 rows (**present**, 3.2 GB).
- Helpers `r5l_post.py` and `lotus_sim_prep.py` are untracked in git; copies are in `repro/recovered/`.

Training: mix4's settings, plus `LAZY` tokenisation on, save every 10,000 steps and full optimizer state in checkpoints. Final checkpoint-83280.

## 6. Status of every input file (12-11)

- **Present, exact:**
  - `train_v6_ff`, `train_v7_ff`, `train_v7_canonmix`, `train_v9_mix`, `train_v10_mix`, `train_v11r_mix`, `train_v12f_mix`,
    `train_v13g_mix` (`$B/`);
  - `v13g_mix4prod/train.jsonl` and its `tmp/`;
  - `.zst` intermediates in `$B/v9_data`, `v10_data`, `v13g_data`;
  - real draws `work/ms2smiles/train_fold0_v2{i,j}`, `_v3{g,h,i,j}`, `_v4{g,h,i,j}`;
  - `$B/v13g_npex05/rows.jsonl` and `exclude_ik14.json`;
  - ICEBERG row files `pubchem_np/sim2_rows_adp.jsonl` and `sim1raw_rows_adp.jsonl`; raw ICEBERG shards `pubchem_np/sim2`, `sim1raw`;
  - GLACIER stores `sim3_v5final/{npex,coconut}`, `sim_ext2m/final`, `sim_ext3m/final` (and the mix4prod stores listed in `data.sh`);
  - GLACIER weights `prod_e6/ft_prod.pt` and `mce4/prod/ft_C_prod.pt`;
  - plan v2 files; `aux_coconut.jsonl`; all validation sets.
- **Present, transformed only:** the v2 / v2b / aux_coconut_sim rows (inside `train_v7_ff`); the v2g / v2h rows (inside `train_v13g_mix`, after canonical mixing).
- **Deleted:**
  - real draws v2, v2b, v2g, v2h (all regenerable with `build_data.py`);
  - `aux_coconut_sim.jsonl`, `pubchem_np/sim/pubchem_np_sim.jsonl`, `pubchem_np/sim2_rows.jsonl`, `train_v5_ff.jsonl`;
  - the whole `v13g_mix2` and `v13g_mix3` directories (incl. `train.jsonl`, `exclude_ik14.json`, `heavy_cut.py`, `rows2.sh`, `real_rows.sh`, logs);
  - `sim_cache_npex`, `sim_cache_coconut`, `$B/sim2` (mix2 / mix3 simulation caches);
  - `v13g_mix4/train.jsonl`, `real_v4*.jsonl`, `logs/e2e_mix4/run.sh`;
  - `v13g_mix5/train30.jsonl` and its intermediates;
  - checkpoints of stages 1–5 and 7–11, and of mix2 and mix3 (local).

  The deletions were HDD clean-ups of 11-18 (intermediate `ff.jsonl`) and 11-27 (whole directories, logged in `task_archive_2026-11-27.md`).

**Status changes on 2026-12-15** (rebuild work under `$B/repro_e2e/`, plan in `ms2smiles/repro/REPRO_PLAN.md`):

- **Restored exactly:** the v2 (263,474) / v2b (263,469) real draws and `aux_coconut_sim` (149,818) were recovered from the
  surviving `train_v7_ff.jsonl` by inverting its formula-first permutation (seed 29) and stripping the formula prefix
  (`ms2smiles/repro/recover_v3set_from_v7ff.py` → `$B/repro_e2e/stage1/`). This is the original content, not a re-draw.
- **mix3's simulated spectra are recoverable:** `fpnet_sim2/work` was packed from `$B/sim2` on 11-11 05:28, before the 12:26
  Na / formate re-simulation and before mix3 started training (06:30). It holds 6,764,323 spectra; against `fpnet_sim3` the 8
  shared adducts agree spectrum by spectrum. `ms2smiles/repro/restore_sim2_from_fpnet.py` converts it back to the sim-cache
  format (count check passed: npex 1,208,299 structures / 5,033,034 spectra, COCONUT 386,741 / 1,731,289). The archive is
  `casmi/fpnet_sim2.tar.zst`, unpacked to `$B/repro_e2e/fpnet_sim2_x/`.
- **Original mix2 / mix3 weights** were downloaded from our private Kaggle datasets to `$B/repro_e2e/kaggle_mix2/` and
  `kaggle_mix3/` (comparison targets and fall-back parents).
- **mix2 rebuild done:** `GO=1 OUT=$B/repro_e2e/mix2 bash ms2smiles/repro/build_mix2_data.sh` gave 2,069,363 rows (original
  ≈ 2,071,776, −0.1 %; exclusion list identical, 2,091 keys; this run used `COCO_SRC=v5final`, i.e. the COCONUT block substituted by the C-production simulation, §8 item 3).
  Trained from v13g checkpoint-100000 with the original schedule (2 epochs cosine, stopped at step 129,000). Result: paired MRR@25 vs the original mix2 (Kaggle copy) on fold-0 eval v3 (645 unseen molecules, 64 samples): −0.003, 95 % CI −0.022 to +0.016 (built with `COCO_SRC=v5final`).

## 7. How to regenerate

All builders below default to a **dry run** that prints the commands. Set `GO=1` to execute. They refuse to write into the
original run directories and never overwrite the surviving `work/ms2smiles/train_fold0_*.jsonl` (re-draws use new tags).

0. `python prep.py` (repository venv) → `work/meta.parquet`, `peaks.npz`, `structs.parquet` from `data/train.parquet`.
   Every real-row builder reads these.
1. **mix4prod** (shortest, everything present): run `bash repro/recovered/mix4prod_data.sh` with its paths. Alternatively use the
   present `train.jsonl` directly, then `logs/e2e_mix4prod/train.sh` from mix4 checkpoint-78556 (~5 h on one RTX 5090).
2. **mix4:**
   - `GO=1 OUT=<dir> bash ms2smiles/repro/build_mix4_data.sh` (CPU, ~1 h);
   - then `ms2smiles/train.sh` with the parameters printed at the end (`args.json` of the original run), from mix3 checkpoint-78744 (~4.5 h).
3. **mix5:** `GO=1 OUT=<dir> bash ms2smiles/repro/build_mix5_data.sh`, then the training command of `logs/e2e_mix5/run.sh`
   from mix3 checkpoint-78744 (~7.8 h).
4. **mix3** (needed by 2 and 3 if the Kaggle copy of mix3 cannot be used):
   - `GO=1 RESIM=1 OUT=<dir> bash ms2smiles/repro/build_mix3_data.sh` (GLACIER simulation ~3.5 h GPU, rows ~1 h);
   - training as chain3.sh from mix2 checkpoint-129000 (~4.6 h).
5. **mix2:** `GO=1 OUT=<dir> bash ms2smiles/repro/build_mix2_data.sh` (re-simulates the original COCONUT cache; `COCO_SRC=v5final`
   uses the surviving C-production store instead, ~1 h CPU), then 2 epochs from `$B/eval_ckpts/q08b_v13g_100000`;
   stop at step 129,000 (~7.5 h).
6. **Stages 1–12** (only if the v13g checkpoint-100000 anchor is not accepted):
   - stages 4–12 re-run from the present data files with the recovered scripts;
   - stages 1–3 need the deleted v2 / v2b draws and ICEBERG files regenerated (§5); scripts `v4_pipeline.sh`, `v5_pipeline.sh` (git),
     `v5ff_ff_pipeline.sh`, `v6ff60_ff6_pipeline.sh`, `v7ff_ff7_pipeline.sh`, `small_vocab2_run.sh`, `v7fp32_pipeline.sh`,
     `v9_data_build.sh`, `v10_pipeline.sh` + `v10b_train.sh`, `v11r_train.sh`, `v12f_train.sh`, `v13g_train.sh` + `v13g_train2.sh`;
   - roughly 60 GPU hours in total.

Anchor checkpoints that survive locally: `small_vocab2/q08b_v7ff_sv2` (after stage 6), `eval_ckpts/q08b_v13g_100000` (after stage 12),
mix4, mix5, mix4prod.

## 8. What cannot be byte-reproduced (by severity)

1. **GPU training is not bit-deterministic** (flash-attention, bf16 autocast, dataloader workers). Even identical data and
   parents give slightly different weights, so every retrained stage is a "reasonable delta" of the original, never a hash match.
2. **mix3's simulation cache `$B/sim2` was deleted** (1.24M of 1.89M rows).
   - *12-15:* the same spectra survive in the FPNet package `fpnet_sim2` (§6), so no re-simulation is needed; only the row
     sampling (`cache_rows.py`, unseeded random SMILES) differs from the original.
   - mix3's weights exist as the Kaggle copy (pinned `eeea6053…`, downloaded 12-15), so mix4 and mix5 can also be retrained
     from the exact original parent.
3. **mix2's COCONUT block was deleted** (`sim_cache_coconut`). *12-16:* its weight map was recovered and its plan re-derived
   identically (Stage 13), so `build_mix2_data.sh` now re-simulates it by default. The 12-15 rebuild run used the substitute
   (`COCO_SRC=v5final`, later C-production simulation of the same structures), the largest content deviation of that run. mix2's original weights exist only on Kaggle (downloaded 12-15 to `$B/repro_e2e/kaggle_mix2/` as the comparison target).
4. **Unrecorded seeds:**
   - the `canon_mix.py` seeds of mix2 and mix4 (placeholders in the builders);
   - the v2 / v2b draw seeds;
   - random-SMILES spellings come from RDKit `MolToSmiles(doRandom=True)`, which is not seeded, in `cache_rows.py` and
     `sim3_rows.py`. Answers are therefore spelled differently on every rebuild, although structures, spectra selection and
     counts follow the seeded parts.
5. **Stages 1–3 data** (v2 / v2b, ICEBERG COCONUT and PubChem-NP rows, `sim2_rows`, `train_v5_ff`) must be regenerated from
   the surviving structure lists and raw shards. ICEBERG re-simulation of `pubchem_np_sim_src.jsonl` is required for v4.
6. **Code drift since the original runs** (all handled by flags in the builders):
   - `build_data.py` now applies the precursor-mass rule by default (`--no_mass_filter` for v2* and v3*);
   - `sim3_rows.py` gained `--part` and other options on 11-17 (defaults keep the old behaviour);
   - `train.sh` defaults to lazy tokenisation since 11-20 (`LAZY=false` for mix2–mix5).

   Several scripts used were only on the HDD or untracked in git; verbatim copies are now in `ms2smiles/repro/recovered/`.
7. **Minor unknowns:**
   - whether mix2 re-ran `cache_rows.py` for its npex block or reused `v13g_npex05/rows.jsonl` (counts identical: 1,018,503 vs "101.9 万");
   - rows2.sh's exact fix for `structures.jsonl` (rebuilt from the plan file).

## 9. Files added with this document

- `ms2smiles/repro/build_exclude_ik14_mix2.py`: rebuilds the 2,091-key eval exclusion list (byte-identical, verified).
- `ms2smiles/repro/heavy_cut.py`: the mix3 / mix4 > 500 Da cut (heavy_cut2.py logic, share 0.18).
- `ms2smiles/repro/build_mix2_data.sh`, `build_mix3_data.sh`, `build_mix4_data.sh`, `build_mix5_data.sh`: reconstructed data builders, headed
  "RECONSTRUCTED 12-11 — NOT BYTE-IDENTICAL" with their sources. Checked with `bash -n`, `py_compile` and dry runs only; not run at scale.
- `ms2smiles/repro/recovered/`: verbatim copies of the surviving original build and train scripts and their row-count logs, which
  were outside git (HDD or git-ignored `logs/`), with the stage in each file name.

Added 2026-12-15:

- `ms2smiles/repro/recover_v3set_from_v7ff.py`: exact recovery of the v2 / v2b / aux_coconut_sim rows from `train_v7_ff.jsonl`.
- `ms2smiles/repro/restore_sim2_from_fpnet.py`: FPNet package → sim-cache format, for mix3's simulated spectra.
- `ms2smiles/repro/eval_mix2_pair.sh` + `paired_mrr.py`: paired evaluation of a rebuilt checkpoint against the original Kaggle
  weights (same commands as chain3.sh; per-molecule differences with a 10,000-sample bootstrap 95 % CI, split tims / np / npex).
- `ms2smiles/repro/DIRECT_MIX2.md` + `direct_mix2.sh`: alternative recipe that trains mix2 directly (fall-back, not started).
