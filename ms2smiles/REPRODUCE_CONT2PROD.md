# Reproducing cont2prod (the fourth e2e sampling model) in the CASMI 2026 submissions

Written 2026-12-15 for the hosts' reproducibility requirement (Rules 2.8: training code, inference code and environment for every artifact actually used, intermediates included, no NIST). **[V]** = verified on disk on 12-15. **[I]** = inferred from code or notes without re-running anything.

Path shorthand:
- `C` = `/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi` (HDD)
- `W` = `C/cont2prod_own` (the run directory of the shipped model)
- `K` = `C/team_yamada/cont2_prod_20261130` (the training kit; Kaggle dataset `wuliaokaola/casmi26-cont2-prod-kit`)
- `H` = `C/team_yamada/glacier_handover_20261129` (GLACIER inference code + our `ft_C_prod` weights)
- The repo root is `/home/ri/Dev/CASMI`.

Related docs: [REPRODUCE_DREAMS.md](REPRODUCE_DREAMS.md) (the DreaMS encoder line; the cont2 lineage itself is in §2 below), [REPRODUCE_GLACIER.md](REPRODUCE_GLACIER.md) (the simulator that made the simulated rows), [REPRODUCE_E2E_MIX.md](REPRODUCE_E2E_MIX.md) (the Qwen e2e line), [repro/final/FROZEN.md](repro/final/FROZEN.md) §3 (dependency table).

The five scripts that produced the model are in [repro/cont2prod/](repro/cont2prod/), copied byte-for-byte from `W` on 12-15.

---

## 1. What ships

| Item | Value | Source |
|---|---|---|
| Kaggle dataset | `wuliaokaola/casmi26-e2e-cont2prod-08b`, **private**, version 1 (12-13) | [V] `logs/upload_cont2prod_own.out` l.131 |
| Weights | `model.safetensors`, 1,999,489,104 B, sha256 `fe62305de304d5987a9015bca6a4a595ca99c476ab6f6493dbdd1e7a3a7a4655` | [V] `W/out_cont2prod/v0-20261212-191741/checkpoint-58288/`; asserted at run time in `nb_src/ownNMR7/e2e/run_e2e18.py` l.230 |
| Architecture | Qwen3.5-0.8B with the CASMI spectrum encoder and the 871-id small vocabulary, with our own peak encoder (`PeakEncoder` in `spec_encoder.py`), not DreaMS; same model class as mix4prod / mix5 | [V] `checkpoint-58288/config.json`; lineage in §2 |
| Role | **Fourth sampling model** of the e2e driver (vote weight and log P term as configured in `run_e2e18.py`) | [V] `nb_src/ownNMR7/e2e/run_e2e18.py` l.228-235 |
| Used by | `own2` (e2e-alone, private 0.483) and `ownnmr9` (fusion, private 0.486) — both final picks | [V] [repro/final/FROZEN.md](repro/final/FROZEN.md) §3 |
| Training record shipped with it | `training_record.tar` (2 MB): `args.json`, `trainer_state.json`, training log, the step scripts | [V] `logs/upload_cont2prod_own.out` l.68-70 |

**Not to be confused with** `wuliaokaola/casmi26-e2e-cont2-08b` (sha `6271d5a9…`), the earlier cont2 model. In **both** final submissions that dataset is mounted and hashed but never loaded for prediction: the fourth model is cont2prod in each. [V] 12-15, decoding the compressed driver of the frozen `ownnmr9` notebook: `e2e/run_e2e18.py` l.228 globs `casmi26-e2e-cont2prod-08b` and l.235 asserts `fe62305d…`, while `c03.py` l.8 only hashes `casmi26-e2e-cont2-08b`. The sha assertion still makes the old dataset a hard runtime dependency. See [repro/final/FROZEN.md](repro/final/FROZEN.md) §5.

### 1.1 Why we retrained it ourselves

The teammate-trained cont2 production model (`beaachcities/casmi26-e2e-cont2prod-08b`, sha `6502cd04…`) was used in every submission up to 12-13. We could not see its run logs, so for the final picks we retrained the same recipe ourselves from the kit we had written for the handover, and swapped the sha pin `6502cd04…` → `fe62305d…` and the mount to our own account ([patch_nb_e2e_own_all.py](patch_nb_e2e_own_all.py)). [V] the patch script and the frozen notebook (FROZEN.md). The public LB went 0.545 → 0.551 with the whole dependency swap (cont2prod + popularity-prior rebuild + glacier package); the three parts were not separated. [V] Kaggle public scores, recorded in our internal work log (12-15).

## 2. Lineage

```
Qwen3.5-0.8B (public), small-vocabulary base e2e_clean_v1/base_sv2 (871 ids); old spectrum encoder, not DreaMS
  → clean 0.8B run 1 (ours, 11-23; 1-epoch run stopped at ~52k steps, ckpt-50000 kept)     logs/training/clean08b_run1/
    → clean 0.8B run 2 (ours, 11-23/24; 288,158 steps)                                     logs/training/clean08b_run2/
      → cont2  (ours, 11-26; 82,722 steps, sha 6271d5a9)                                    logs/training/cont2/
        → cont2prod  (our run, 12-12/13, sha fe62305d)   W/out_cont2prod/v0-20261212-191741/checkpoint-58288
```

The starting checkpoint is `K/cont2_kaggle_dataset` = cont2 (`wuliaokaola/casmi26-e2e-cont2-08b`, created 11-26). [V] `args.json` field `model`. **cont2 was trained by us on 11-26**, before the team merged; an earlier version of this document wrongly called it "the teammate's run" (corrected 12-16 after the teammate pointed it out). The teammate trained only the first cont2 production model (`6502cd04…`, 12-02), starting from this cont2 as the kit README says.

All three ancestor runs were trained on one RTX 5090 with `ms2smiles/train.sh` (ms-swift SFT, fp32 weights + bf16 autocast, BS 24, cosine schedule, warmup 0.01, seed 42, eval loss on `val_ab_v1_500_instr.jsonl`). Their `args.json` and `logging.jsonl` are in `logs/training/{clean08b_run1,clean08b_run2,cont2}/` [V]. The training data were deleted after training; the build scripts below regenerate them (seeded except RDKit `doRandom` spellings, so equal in distribution, not byte-identical).

| Stage | Data (rows) | Build | Training |
|---|---|---|---|
| clean 0.8B run 1 | `e2e_oldsim_v1/train.jsonl`, 5,428,197 rows: one row per structure from all old GLACIER `ft_C_prod` (plan v5) simulation stores (npex range T ≥ 0.5, ext2m, COCONUT + neighbours 1–3, ext3m, PubChem-NP) minus `exclude_ab_v1`, plus the 4 cleaned real draws of `e2e_clean_v1` (real ≈ 11 %); > 500 Da kept at 18 %, formula-first + 50:50 canonical / random SMILES | [rows_old.sh](../logs/e2e_clean/rows_old.sh) ([out](../logs/e2e_clean/rows_old.out)) | [train_oldsim2.sh](../logs/e2e_clean/train_oldsim2.sh): from base_sv2, LR 3e-5; stopped by the team lead at ~52k steps ([out](../logs/e2e_clean/train_oldsim2.out)) |
| clean 0.8B run 2 | `train_ep2.jsonl`, 6,915,780 rows = run-1 data + 6 more full real draws v4k … v4p (build_data seeds 10–15, fold-0 train only, 10 test adducts, timsTOF line, 80 eV CE-fill, rule 13, `exclude_ab_v1`) | [real_more.sh](../logs/e2e_clean/real_more.sh), [real_more2.sh](../logs/e2e_clean/real_more2.sh) | [train_oldsim3.sh](../logs/e2e_clean/train_oldsim3.sh): from run-1 checkpoint-50000 (weights only), LR 2.7e-5, 1 epoch ([out](../logs/e2e_clean/train_oldsim3.out)) |
| cont2 | `cont2/train.jsonl`, 1,985,323 rows (82,722 steps × 24): 1,241,528 simulated rows from the second acquisition pattern `sim_alt/{npex,coconut}` (GLACIER `ft_C_prod`; sim3_rows seeds 171/172, heavy_cut2 seeds 181/182 at 18 %, `noisify_rows --timstof`, canon_mix seed 132) + 743,795 real rows from three new full draws v4x / v4y / v4z (build_data seeds 31–33, same pipeline as run 2; canon_mix seed 131); shuffled with seed 41. Rule-15 check: A/B 0, `exclude_ab_v1` 0 | [redraw.sh](../logs/e2e_clean/redraw.sh) + [redraw_extra2.sh](../logs/e2e_clean/redraw_extra2.sh) (real draws), [cont2_real.sh](../logs/e2e_clean/cont2_real.sh) ([out](../logs/e2e_clean/cont2_real.out)), [cont2.sh](../logs/e2e_clean/cont2.sh) ([out](../logs/e2e_clean/cont2.out)) | `cont2.sh` step 5: from run-2 checkpoint-288158, LR 1e-5, 1 epoch, 7 h 05 min |

cont2 predates the 11-27 "A/B invisible" data rule: its simulated rows include npex-range structures whose plans were seeded from A/B (they pass `exclude_ab_v1` but not the later `ab_derived_v1` drop), so it has no clean A/B score. This does not affect the production use of cont2prod (production rule: all data).

## 3. Training data (1,398,890 rows)

Built on 12-12 by [repro/cont2prod/step31_real.sh](repro/cont2prod/step31_real.sh) … [step34_35.sh](repro/cont2prod/step34_35.sh), following the kit's `README_ja.md` sections 3-1 … 3-5. Log: [logs/cont2prod_own/logs/](../logs/cont2prod_own/logs). All row counts below are **[V]** from those logs.

### 3-1 Real spectra — 968,836 rows

Three independent draws (seeds 41, 42, 43) over the full structure list `K/lists/struct_file_all.json`:

1. `build_data.py --atom_counts --train_only --test_adducts --ce_list --workers 8` — competition training spectra only, the 10 test adducts only, merged collision-energy lists kept as lists. Per draw: 322,944 rows, 2,125,259 of 2,522,559 spectra eligible, precursor-mass contract applied (51,813 spectra > 50 ppm dropped, 17,258 at 20–50 ppm get the theoretical mass).
2. `add_instr.py` — instrument line from the source instrument (timsTOF 179,944 / Orbitrap 92,497 / QTOF 35,329 / unknown 10,748 / triple quadrupole 2,675 / ion trap 1,712 / other 39 per draw).
3. `mix5_ce80.py` — adds the 80 eV block from the CE-fill model where available (49,476 of 52,262 eligible rows per draw).
4. `K/code/rule13_rows.py` — rule 13: drop peaks above precursor + 2 Da.
5. `formula_first_rows.py` + `canon_mix.py build --seed 141` — 50 % formula-first prompts, 50:50 canonical / random SMILES (measured canonical share 0.501).

### 3-2 A/B and their neighbours, simulated — 3 × 13,485 rows

13,547 structures (`K/lists/ab_and_neighbours_13547.jsonl`), planned with `acq_plan5.py` (v5 weights: adduct and CE-list mix fitted to the npex pattern; 13,505 used, 4.73 spectra per structure), simulated with **our GLACIER `ft_C_prod`** (`H/weights/ft_C_prod.pt`, mode C, 4 shards × 4 workers), assembled by `sim3_v5_assemble.py`, then `sim3_rows.py` with seeds 701/702/703 → `add_instr.py --fixed GLACIER` → `noisify_rows.py --timstof`.

The GLACIER *inference package* (`GL_PKG`) is the `casmi26-glacier` folder of a third-party Kaggle dataset, but its content is public: a subset of ms-pred (commit `708148c2a8eb`, MIT) plus pure-torch shims; its bundled public `glacier.pt` is **not** used here because `--weights` points at our `ft_C_prod.pt`. [V] `LICENSE-NOTICE.txt` of that folder. Our own equivalent package is `wuliaokaola/casmi26-midx2-glacier`.

### 3-3 Replay of cont2's own simulations — 389,599 rows

`sim3_rows.py` over `C/ms2smiles/sim_alt/{npex,coconut}/final` (the GLACIER simulations cont2 itself had used; still on disk, 52 GB), 4 parts, seeds 330–333 → 1,204,997 npex + 389,584 COCONUT rows → sample 380,000 + 120,000 (`shuf --random-source=<(yes 331)` / `332`) → `heavy_cut2.py … 333 0.18` caps rows above 500 Da at 18 % (500,000 → 389,599) → `add_instr.py --fixed GLACIER` → `noisify_rows.py --timstof`.

No A/B exclusion is applied in this step: cont2prod is a **production** model, which by our base/production rule trains on all npex data. That is why it has no clean local score (§5).

### 3-4 Mix and checks

Simulated blocks → `formula_first_rows.py` → `canon_mix.py build --seed 142` (canonical share 0.499) → concatenated with the real block and shuffled with `shuf --random-source=<(yes 43)`.

Checks run on the mixed file, all passing: 1,398,890 rows; **0** rows with a literal `Instrument: GLACIER` line (the simulated rows carry `timsTOF`, per the 11-25 rule); formula-first share 0.501; `small_vocab.py verify` (its 2 of 3 "differs" lines are also produced by cont2's own validation file → tool artefact, not a data problem). Real rows are 69 % of the file, where the kit expected about 60 %, and the replay block came out below the planned 500k because of the heavy-molecule cap. [V] `logs/cont2prod_own/logs/step34_35.log` (rows, `GLACIER` lines, formula-first share); real share = 968,836 / 1,398,890 from the step logs in [../logs/training/cont2prod/](../logs/training/cont2prod/).

## 4. Training

[repro/cont2prod/step35_train.sh](repro/cont2prod/step35_train.sh) → `ms2smiles/train.sh` (ms-swift `sft`, external plugin `ms2smiles/model_spec.py`, template `casmi_spec`).

| Setting | Value |
|---|---|
| Start | `K/cont2_kaggle_dataset` (cont2) |
| Train / val | `W/train_prod.jsonl` / `K/val/val_ab_v1_500_instr.jsonl` |
| Epochs / steps | 1 epoch = **58,288** steps |
| LR / schedule / warm-up | 1e-5, cosine, warm-up ratio 0.01 |
| Batch | 24, no gradient accumulation |
| Precision | fp32 weights + bf16 autocast (`DTYPE=float32 BF16=true`) |
| Gradient checkpointing | on |
| Max length / seed | 768 / 42 |
| Save / eval | every 20,000 / 10,000 steps |
| Hardware and time | one RTX 5090, 4 h 43 m, 9.0 GiB peak |
| Final train loss | 0.1981 |

[V] `W/out_cont2prod/v0-20261212-191741/args.json` and `logs/cont2prod_own/logs/step35_train.log`.

Environment: the training process runs in the `arc26` virtual environment (`/home/ri/Dev/arc26/.venv`, Python 3.12, ms-swift); data building runs in the repo venv (`.venv`, Python 3.13). See the top-level environment note of the delivery README.

## 5. Verification

- **Val loss on A/B (monitoring only)**: 0.206 at the first evaluation (step 10,000) → 0.153 at the end (steps 10k/20k/30k/40k/50k: 0.206/0.184/0.170/0.159/0.154). Because step 3-3 and the A/B simulation deliberately include A/B molecules, this is *not* a clean score; it is reported only to show the run converged. [V] `eval_loss` in [../logs/training/cont2prod/logging.jsonl](../logs/training/cont2prod/logging.jsonl) (corrected 12-16: an earlier version gave 0.184, the step-20k value, as the start).
- **Downstream**: the swap to this checkpoint (plus two other dependency swaps) moved the e2e-alone public LB from 0.545 to 0.551 and was carried by both final picks, which scored private 0.483 / 0.486.
- **Determinism**: data building is seeded throughout (41/42/43, 701–703, 330–333, 141/142, shuffle 43); random SMILES spellings come from RDKit `doRandom` and are not seeded, so a rebuild is equal in distribution, not byte-identical.

## 6. Gaps

| # | Gap | Best rebuild |
|---|---|---|
| C1 | *(resolved 12-16)* The starting cont2 checkpoint (sha `6271d5a9…`) was first listed as the teammate's run; it is ours (11-26). | Its lineage, data builds and training logs are now in §2 and `logs/training/{clean08b_run1,clean08b_run2,cont2}/`. |
| C2 | The CE-fill model `v4u` that produced the 80 eV blocks of step 3-1 was deleted; its outputs survive. | Retrain with `cefill_train.py` on `train.parquet` (same note as G3 of [REPRODUCE_DREAMS.md](REPRODUCE_DREAMS.md)). *12-16:* the training commands of the chain v1 → v3 → v4u were recovered from the session records: [repro/cefill/rebuild_cefill_v4u.sh](repro/cefill/rebuild_cefill_v4u.sh) (code unchanged, `torch.manual_seed(0)`). |
| C3 | Step 3-3 replays simulations made earlier for cont2 (`sim_alt`), not simulated in this run. | Re-simulate the same structure lists with GLACIER `ft_C_prod` (`tt_sim_pipe2.py`, as in step 3-2); the two caches were produced by the same weights and mode. |
| C4 | `GL_PKG` pointed at a third-party dataset folder. Content is public MIT code and the bundled public checkpoint is unused, but we have not byte-compared it with our own `casmi26-midx2-glacier` package. | Re-run step 3-2 with `GL_PKG` set to our own package and compare the simulated spectra. |
| C5 | No clean held-out score exists for this checkpoint by construction (production rule). | None needed; stated as a limitation. |
