# Reproducing the GLACIER forward model (MS/MS simulator) used in our CASMI 2026 submissions

Written 2026-12-11. Scope: the GLACIER weights our notebooks load, how they were trained, the simulated-spectrum stores made
with them, and what cannot be rebuilt byte for byte. The e2e LLM, FPNet and DreaMS models have their own documents.

Notation:
- `B` = `/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi` (HDD).
- `M` = `$B/ms2smiles/magma_smoke` (GLACIER work directory; the name is historical, see `$M/README.md`).
- `PKG` = `$B/public_backup/datasets/dmitriigluzdov__casmi26-attributed-v4g-reproduction-assets/casmi26-glacier`
  (public GLACIER inference package; model code + public weights).
- "arc26 python" = `/home/ri/Dev/arc26/.venv/bin/python` (torch 2.11, RTX 5090); `.venv` / `.venv479` = repo venvs.
- **[V]** = verified present on disk or in a log on 2026-12-11 (path given). **[I]** = inferred: reasoning given, not verified.

Reconstructed scripts for every stage are in [repro/glacier/](repro/glacier/). They were only syntax-checked, never run.
Each one says in its header which commands are the original ones (copied from a `run.sh` on the HDD) and which are reconstructed.

---

## (a) GLACIER checkpoints in submissions

**Final submissions (12-15 freeze, `ms2smiles/repro/final/FROZEN.md`):** fusion `casmi26-fusion-midx2-ownnmr9` v2 and e2e-alone
`casmi26-e2e-r18r-r5m4pgfc-own2` v3. Re-checked in their decoded code (`ms2smiles/decode_nb.py`):

- **Our GLACIER weights:** only `ft_C_prod.pt` from `wuliaokaola/casmi26-tt-glc` is loaded, by the e2e re-ranking term
  (`gl_cos_kaggle.py --weights <tt-glc>/ft_C_prod.pt`, decoded ownnmr9 `run_e2e18.py` l.504-509; same in own2), β 1.5, sqrt query
  intensities. `ft_full` / `ft_base2` (tt-assets) and `ft_e6` are referenced **0 times** in either notebook (the [I] below is now [V]).
- **GLACIER code package:** `**/casmi26-glacier/gl_runner.py` now comes from our `wuliaokaola/casmi26-midx2-glacier`, the upstream
  package with `__pycache__` removed and every other file byte-identical ([REPRODUCE_ASSETS.md](REPRODUCE_ASSETS.md) §3). Neither
  final notebook mounts `dmitriigluzdov/...` or `ahmedberatozer/...`; those names survive only in attribution comments.
- **midx side (ownnmr9 only):** the GLACIER re-scoring term of frozen cell 41 imports the same package's `gl_runner.py` with its
  public MassSpecGym checkpoint (allowed, discussion 761105); it never loads our weights.

The table below is the 12-11 survey and is kept for the history of earlier submissions.

| Kaggle dataset | File | Our name | Used for | Evidence |
|---|---|---|---|---|
| `wuliaokaola/casmi26-tt-glc` (ours, CC0-1.0 at upload; CC BY-NC 4.0 since 12-15) | `ft_C_prod.pt` (60,739,531 B, **sha256 `4f347c4e1580e8c3bb3dc13bd22fbb8e1e8cb0c1237379a8b1ab2f2ddd087e7b`**) | GLACIER **C production** (mce4 base + npex fine-tune) | e2e candidate re-ranking: `gl_cos_kaggle.py` predicts every candidate's spectrum under each query spectrum's adduct/CE (merged CE lists via the set-Transformer C mode, "Unknown" instrument slot) and adds β·z(cosine) to the e2e ranking key (β 1.5 since v29). Since 11-26 the embedded copy is patched by `nb_glsqrt.py` (sqrt query intensities) | [V] local copy `$B/kaggle_ds/casmi26-tt-glc/` (dataset-metadata.json, README.md); sha256 computed 12-11 is identical for the local dataset copy and `$M/mce4/prod/ft_C_prod.pt`, and matches the sha printed by `$M/mce4/prod/run.out` at training time and `team_yamada/glacier_handover_20261129/SHA256SUMS`. Kaggle log `kaggle_tt/nb_e2e_d24m3pol_out_v2/e2e/gl_cos_1.log`: "GLACIER C loaded /kaggle/input/datasets/wuliaokaola/casmi26-tt-glc/ft_C_prod.pt". Best e2e-alone notebook `kaggle_tt/nb_e2e_r18r_r5m4p` attaches tt-glc and its embedded code loads `ft_C_prod.pt` and holds the "11-26 query-scale fix" (decoded 12-11). Fusion notebooks (`nb_fusion_d24m3pi_m0531vlv_smoke` etc.) attach tt-glc; their e2e side is the d24m3polint e2e-alone run (notebook header) |
| same dataset | `glacier_mce.py`, `glacier_ext.py`, `tt_sim_pipe2.py`, `tt_sim.py` | model patches (mode C set-Transformer `mce_set`, depth-4 head) + simulator | loading `ft_C_prod.pt` needs `glacier_mce.patch_c` + `glacier_ext.depth4` (`gl_cos_kaggle.py` lines ~20-27) | [V] same dir |
| `dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets` (public, third party) | `casmi26-glacier/` (gl_runner.py, ms-pred subset commit 708148c2a8eb, shims, `ckpt/glacier.pt`) | GLACIER **code package** (`GL_PKG`) | model class + featurisation for every GLACIER call above; its `glacier.pt` is NOT used by our code (we load ft_C_prod.pt over it) | [V] attached in `nb_e2e_r18r_r5m4p/kernel-metadata.json`; `PKG/LICENSE-NOTICE.txt` |
| `wuliaokaola/casmi26-tt-assets` (ours) | rdkit 2025.3.6 cp313 wheel (`*.whl.ice`), pytorch_lightning / torchmetrics / einops wheels; also `ft_full.pt`, `ft_base2.pt` | GLACIER site wheels (`GL_WHEELS`) | environment only. `ft_full.pt` / `ft_base2.pt` are old GLACIER weights from the test-time-training era; the current notebooks do not reference them (decoded e2e notebook: 0 hits) | [V] `$B/kaggle_tt/assets/`; *12-15:* [V] 0 references in both final notebooks (decoded with `decode_nb.py`) |
| `ahmedberatozer/casmi26-glacier` (public, third party) | public MassSpecGym `glacier.pt` | used **inside the third-party midx pipeline** of the fusion notebooks, not by our code | out of scope for our training; listed so the reviewer knows two GLACIER weight sets ship | [V] fusion `kernel-metadata.json` |
| `wuliaokaola/casmi26-glacier-e6`, `-e6-post` (ours) | `ckpt/ft_e6.pt` | e6 | fused-list post-rerank experiment (LB 0.493 < 0.504, not adopted) | [V] `$B/kaggle_tt/kaggle_glacier_e6*`; internal note `glacier-fused-rerank.md`. Not in current submissions |

The same `ft_C_prod.pt` also produced **every simulated spectrum** in the stores of section (d), which are training data for
the e2e LLM and FPNet (see their documents). Simulation happened offline; it is not run in the notebooks.

`wuliaokaola/casmi26-glacier-handover` (private, shared with team mate) holds the same weights + simulation code
(internal work log; local dir `$B/team_yamada/glacier_handover_20261129/`, its `weights/` dir is empty locally now [V]).

---

## (b) Lineage of `ft_C_prod.pt`

One chain of 12 trainings, each initialised from the previous weights. Every stage was trained with
`ms2smiles/glacier_ft.py` (stages 1-8) or `ms2smiles/glacier_ft_mce.py` (stages 9-11); AdamW, weight decay 0,
warmup 100 steps + cosine to 0, grad clip, cosine loss on sqrt(I/max) intensities, fragment loss weight as in the public
checkpoint. Architecture: ms-pred `glacier.JointModel`, 15.1M params (GLACIER.md "Model"); stage 8 adds a 5th
fragment-cardinality class (depth 4, +257 params, `glacier_ext.depth4`); stages 9-11 add the merged-CE set module
(`glacier_mce.py`, mode C).

All weight files below are **present** [V] (`ls -l` 12-11; 60.5-60.7 MB each). "npex C ×80" = the 425 group-C npex
spectra (`$M/ft_full/train_npex.jsonl`) appended 80 times (`--extra_rep 80`).

| # | Output (under `$M`) | Init | Training data (rows) | Exclusion | Key hyper-parameters | Command source |
|---|---|---|---|---|---|---|
| 0 | `PKG/ckpt/glacier.pt` (sha256 9192e4c2…, re-saved state dict of ms-pred `best.ckpt` sha 5a47cecc…) | — | MassSpecGym (public, ms-pred authors) | — | epoch 23, step 74,352, LR 4e-4 (GLACIER.md "Model", from ckpt hparams) | third party |
| 1 | `ft_full/ft_full.pt` (= `glacier_base/glacier_base.pt`, read-only copy) | public glacier.pt | MAGMA depth-3 labels, 10 ppm: 778,385 enveda-180 spectra, 7 adducts (`ft_full/train.jsonl`) + npex C ×80 | eval v4 holdout molecules (`work/ms2smiles/eval_v4/holdout.parquet` mask_keys) | 51,000 steps (1 pass), LR 3e-5, bs 16, instrument slot Unknown | [V] `ft_full/data.sh`, `ft_full/run.sh`, `ft_full/data.log` |
| 2 | `base2/ft_base2.pt` | ft_full / glacier_base | `ft_full2/train.jsonl` = ft_full rows + 38,554 rows for 12,445 molecules without [M+H]+ (`glacier_ft_data2.py`, `ft_full2/label.log`) = 816,939, + npex C ×80 = 850,939. That train.jsonl is `cat ft_full/train.jsonl ft_full2/extra.jsonl` [I; the byte sizes add up exactly, 1,034,963,032 + 42,009,890 = 1,076,972,922] | as 1 | 53,183 steps, LR 1.5e-5, bs 16, eval every 5,000 | [I] no run.sh; reconstructed from `base2/train.log` ("init …glacier_base.pt", "extra npex spectra 425 x 80 of 850939", "step 50/53183 … lr 7.65e-06" = warmup half of 1.5e-5) |
| 3 | `base3/ft_base3.pt` | base2 | 144,330 non-enveda train.parquet spectra (QTOF/Orbitrap; formate, Cl, K, NH4, Na, [M-H]-; ≤ 10 per molecule×adduct; kept by per-source explained-intensity check) + 300,000 random base2 rows = 444,330, + npex C ×80 | eval v4 molecules out (run.sh comment) | 27,770 steps, LR 1e-5, bs 16, instrument slot per record | [V] `base3/run.sh`, `base3/train.sh` (inline data build), `base3/train.log` |
| 4 | `base4/ft_base4.pt` | base3 | `base4/make_data.py`: base3 new rows 144,330 + part3 [M-H]- 94,944 + part4 [M+H]+ 335,823 + water losses 12,441 + all base2 enveda 816,939 = 1,404,477 (+ npex C ×80) | as above | 43,889 steps, LR 1.4e-5, bs 32 | [V] `base4/make_data.py`, `base4/make_data.log`, `base4/train_bs32.sh` (matches log: 43,889 steps) |
| 5 | `base4_lr5/ft_b4lr5.pt` | base4 | same rows as 4 | — | 43,889 steps, LR 5e-5, bs 32, eval every 2,500 | [I] no run.sh; from `base4_lr5/train.log` (init line, "step 50/43889 … lr 2.55e-05") |
| 6 | `base4_lr5e3/ft_b4lr5e3.pt` | base4_lr5 | same rows | — | 43,889 steps, LR 5e-5, bs 32 | [V] `base4_lr5e3/run.sh` |
| 7 | `base4_lr5e5/ft_b4lr5e5.pt` (**e5**) | base4_lr5e3 | same rows | — | 2 epochs = 87,779 steps, LR 5e-5, bs 32 | [V] `base4_lr5e5/run.sh` (conditional "still rising" branch taken, log in `base4_lr5e5/run.log`) |
| 8 | `e6/ft_e6.pt` (**e6**) | e5 | pool5 draws of epochs 0+1 (`e6/make_data.py`): 2,537,558 rows (enveda 1,516,392, external 1,021,166; Orbitrap CE → NaN 921,576; ion trap / other and npex dropped), MAGMA **depth-4** labels + npex C ×80 | pool5 drops eval v4 A + npex B molecules (InChIKey-14), precursor > 1200, > 50 ppm precursor error (`glacier_pool.py`) | `--depth4 --new_lr_mult 10 --ce_nan`, 79,298 steps, LR 5e-5, bs 32 | [V] `e6/run.sh`, `e6/make_data.py`, `e6/make_data.log` |
| 9 | `mce3/ft_C.pt` | e6 | `mce/train.jsonl` (640,000 random e6 rows with CE lists restored + per-energy weights, `mce_make_data.py`) + npex C once + 120,000 synthetic enveda merged-CE rows (`mce_synth.py`, `mce3/train_extra.jsonl`) | [DATA_CONTRACT.md](DATA_CONTRACT.md) rules 4/6/10 (`mce_make_data.py` docstring) | mode C, 40,000 steps, LR 2.5e-5 (new module ×10), bs 16 | [V] `mce3/run.sh`, `mce/make_data.log`, `mce3/synth.log`, `mce3/train_C.log` |
| 10 | `mce4/ft_C.pt` (**C base**) | mce3/ft_C.pt | `mce4_make_data.py`: whole e6 pool 2,537,558 + `pool5/envrest_ok.jsonl` 1,988 = 2,539,546 rows with CE lists + npex C once (425) + 320,520 synthetic enveda merged rows (`mce4/train_extra.jsonl`) | as 9 | mode C, **wall-clock budget 5.5 h** (`--steps 1000000 --hours 5.5`, stopped at step 193,017), LR 2.5e-5, bs 16, 6 workers | [V] `mce4/run.sh`, `mce4/make_data.log`, `mce4/synth.log`, `mce4/train_C.log` ("time budget reached at step 193017") |
| 11 | `mce4/prod/ft_C_prod.pt` (**C production, shipped**) | mce4/ft_C.pt | `mce_prod_build.py`: npex A+B+C rows (C 425 + A/B 748 = 1,173) ×20 + 23,460 replay rows sampled from mce4 train + train_extra = 46,920 rows | none: production deliberately sees **all** npex (A, B, C) ([DATA_CONTRACT.md](DATA_CONTRACT.md) rule 10; GLACIER.md "Convention: base version and production version") | mode C, 2,932 steps (1 pass), LR 1e-5, bs 16 | [V] `mce4/prod/run.sh`, `mce4/prod_build.log`, `mce4/prod/run.out` (sha) |

Not in the chain (evaluation-only side branches): base4d4, base4_lr5e3d4 (e3d4), ce35, ce80_*, ce_infer_exp, mce (A/B modes),
mce2, mce5-7, prod_e6 (`prod_e6/ft_prod.pt`, used for the older sim2 stores), spec_e6, spec_C, specialists, ft_mh,
clean_v1 / prodC (11-22: "for local validation only, no production, no re-simulation", [DATA_CONTRACT.md](DATA_CONTRACT.md), 11-21 box item 5).

### Exclusion rules, by stage

- Stages 1-7: eval v4 holdout molecules (`holdout.parquet`, groups A/B/C definitions; group C npex added back ×80).
- Stages 8-11: `glacier_pool.py` drops eval v4 group A + npex group B molecules by InChIKey-14 (label_filter_stats.py
  docstring; pool5 funnel "after eval molecules out 1,438,288", `pool5/run.log`).
- **Neither** `exclude_ab_v1` (11-21 rule: A/B + spectral/fingerprint neighbours) **nor** the 11-27 "A/B invisible"
  rule applies to the shipped GLACIER: both rules are later than the weights (11-12) and were written for training/simulation
  data of clean evaluation models. The clean GLACIER rebuilt under exclude_ab_v1 (`clean_v1`, `prodC`) exists but is
  evaluation-only ([DATA_CONTRACT.md](DATA_CONTRACT.md), 11-21 box item 5; internal note `eval-models-old-sims.md`).
- Old rule 12 (T ≥ 0.6 to every local eval set) was never applied to GLACIER training data.
- Production (stage 11) includes npex A and B on purpose; ft_C_prod must therefore never be scored on npex A/B locally
  (internal note `glacier-base-production.md`, 11-21 update).

### Labelling inputs (MAGMA)

| Labels | Script | Settings | Output | Present |
|---|---|---|---|---|
| enveda-180, depth 3 (stages 1-7) | `glacier_ft_data.py` (`ft_full/data.sh`) + `glacier_ft_data2.py` (ft_full2, base3 parts 2-4) | 10 ppm, 12-20 workers, ms-pred MAGMA in `$M/ms_pred_src/src` | `ft_full/`, `ft_full2/`, `base3/part2-4/` (`extra.jsonl`, `spec_files.hdf5`) | [V] |
| enveda-180, depth 4 (`part9`) | `glacier_ft_data4.py` (Rust core) | `GL_DEPTH=4 GL_PPM=10`, 16 workers | `base3/part9/extra.jsonl` (816,939 rows) | [V] `part9/label9.sh` |
| non-enveda rows of base4, depth 4 (`part10` a10 / b50) | `glacier_ft_data5.py` (Rust + per-molecule cache) | a10 = pluskal/mona/spectraverse 10 ppm; b50 = massbank/msdial/riken 50 ppm | `base3/part10/{a10,b50}/extra.jsonl` | [V] `part10/label10.sh`, `make_missing.py` |
| remaining depth-4 sets (`part11`: npex, b50, a10 (+a10b → `a10_all.jsonl`), rikenO) | `glacier_ft_data5.py` | 10 / 50 ppm per library | `base3/part11/…` | [V] `part11/label11.sh`, `label_rikenO.sh`, `label_a10b.sh`, `make_a10b.py` |
| filters + pool | `label_filter_stats.py` → `logs/label_filter/{rows,layer1}.parquet`; `glacier_pool.py build/draw` | layer 1 by source, layer 2 per spectrum (ex ≥ 0.6 & ≥ 3 peaks at 10 ppm; ≥ 0.7 & ≥ 4 at 50 ppm; ≥ 50 % left after m/z<60 cut; prec ≤ 1200; ≤ 50 ppm precursor error) | `$M/pool5/{pool.jsonl,pool.parquet,epoch0.jsonl,epoch1.jsonl}` 1,438,288 rows / 252,156 molecules | [V] `pool5/run.sh`, `pool5/run.log`, `logs/label_filter/run.log`, GLACIER.md "Label filtering layer 1 / layer 2" and "Training pool pool5" |
| npex A / B labels for production | `$M/prod_e6/label_a.py`, `$M/npex_b35/label_b.py` (HDD only, not in git) | 10 ppm, depth 3 | `prod_e6/a_all.jsonl`, `npex_b35/b_all.jsonl` | [V] |

The layer-1 source decisions are hand-made from tables (GLACIER.md "Label filtering layer 1: by source"); `layer1.parquet` is the materialised result [V].

### Environment

- arc26 venv (torch 2.11, CUDA, RTX 5090) for training and simulation; the GLACIER site
  `$B/iceberg/ice_site` (rdkit 2025.03.6, pytorch_lightning 2.6.6, torchmetrics 1.9.0, einops 0.8.2 from the
  ahmedberatozer/casmi26-iceberg wheels; the runner refuses other RDKit versions) [V] (train logs: "site ready (marker
  matches)"; internal note `iceberg-forward-model.md`).
- `.venv` for data building (rdkit, pandas); `.venv479` for `sim3_v5_assemble.py` (as in the run scripts).
- MAGMA: ms-pred main source copied to `$M/ms_pred_src` (no `.git`; commit not recorded) [V]; Rust MAGMA core
  `rust/magma_fast` (built with maturin into arc26, GLACIER.md "Rust MAGMA").

---

## (c) Training-data provenance and NIST check

**Spectra used to train any stage 1-11:** only rows of the competition file `data/train.parquet` (via `prep.py` →
`work/meta.parquet`, `work/peaks.npz`, `work/structs.parquet`). Libraries in pool5 (`pool5/run.log`): enveda-180 759,938,
pluskal_ms2 410,100, gnps 133,851, massbank 46,518, mona 39,868, riken 20,009, spectraverse 14,452, msdial 11,318,
drug_plus 1,503, masaryk 372, enveda-np-examples 359 — all are `ingest_lib` values of train.parquet
(GLACIER.md "Quality, adduct and collision energy statistics of the official data", [official_stats.log](../logs/riken_calib/official_stats.log)). Stage 1-7 rows are enveda-180 + those same train.parquet libraries.
Synthetic merged-CE rows (stages 9-10) are sums of real enveda-180 single-energy rows (`mce_synth.py`). Production rows are
npex (enveda-np-examples) from train.parquet. **No external spectral library outside train.parquet enters the lineage** [V for
the scripts listed; the side experiments with external QTOF/massbank high-energy spectra (ce35, ce80_*) are not ancestors of
ft_C_prod].

**Base weights:** public ms-pred GLACIER MassSpecGym checkpoint. Host ruling collected in discussion 748270 (our internal note
`casmi-competition-facts.md`, checked 2026-10-28): "MassSpecGym and permissively licensed models trained on it, including
ICEBERG/GLACIER (MassSpecGym weights)" are allowed. MassSpecGym is built from public libraries (MoNA/MassBank/GNPS); that
it contains no NIST data is from the MassSpecGym paper, **not verified locally** [I].

**Structures for simulation:** PubChem (tier rows of the public `dmitriigluzdov/casmi26-pubchem-popularity-prior`) and
COCONUT (`coco_meta.pkl` of the public v4g assets; filtered list `casmi/coconut_filtered`). Both allowed (discussion 748270).
Acquisition conditions copied from npex molecules (conditions only, not structures; acq_plan5.py docstring).

**NIST verdict:** no NIST spectra, no NIST-trained model and no NIST-derived dataset found anywhere in the GLACIER lineage or
the simulation pipeline. Residual points a reviewer may ask about:
1. `gnps` rows in train.parquet may include GNPS-NIST14-MATCHES records; we read the hosts' post 748270 as allowing that set (our reading, not confirmed for this package),
   and in any case it is host-provided training data.
2. The public `glacier.pt` ships without its own license file; the package notice uses it under ms-pred's MIT licence
   (`PKG/LICENSE-NOTICE.txt`). Licence, not NIST, question.
3. The third-party midx pipeline in the fusion notebooks runs its own GLACIER/ICEBERG (`ahmedberatozer/*`, MassSpecGym
   weights); covered by the same ruling, but not documented here.

---

## (d) Simulation pipeline and stores

All final stores were simulated with `$M/mce4/prod/ft_C_prod.pt`, mode C, by `ms2smiles/tt_sim_pipe2.py`
(arc26 python, fp32; `--n_workers 4 --shards 0,1,2,3 --cpu 8 --prefetch 1 --chunk 32`, 2 workers for the COCONUT-neighbour
batches). Pipeline per store:

1. **Structure list** (who): npex range = PubChem rows by max 10k-bit Tanimoto to any of the 250 npex molecules
   (`npex_range/maxT_{A,B,C,other}.npy`, nearest first; `sim_cache.py prepare --source npex`, later
   `ext2m_list.py` / `ext3m_list.py` rebuild the same order); COCONUT = filtered COCONUT; COCONUT neighbours =
   `coco_nbr_select.py`; PubChem-NP = `pcnp_list.py`.
2. **Acquisition plan v5** (`acq_plan5.py`): each structure copies the (adduct, CE-list) set of one of its 10 nearest npex
   molecules (same nitrogen status), pattern weights fitted so CE-35/50/80 shares match the LB probes (0.21/0.14/0.14) and
   adduct shares match npex (`plan_v5.log`). Older plans v2/v3 (`acq_plan2.py`, `acq_plan3.py`) are kept because v3 drives
   sim3_mceA and v5 re-uses v2's structure order.
3. **Singles**: every distinct (adduct, single energy) needed by the plan (merged lists expanded) → `plan_singles.jsonl`.
4. **Simulate** singles with `tt_sim_pipe2.py` → `singles/shard_<k>.jsonl`.
5. **Assemble** (`sim3_v5_assemble.py`, `.venv479`): single conditions taken directly; merged conditions = A-sum
   sqrt(Σ w_i I_i²) with `glacier_mce.wfix` weights ([20,50] equal), top 100 peaks → `final_<b>.jsonl.gz`.
6. (e2e rows, `sim3_rows.py` — belongs to the e2e document.)

| Store (under `$B/ms2smiles`) | Structures | Plan input | Simulation runs | Final | Weights | Status |
|---|---|---|---|---|---|---|
| `sim3_v5final/npex` | 1,214,154 (T ≥ 0.5 tier 1,018,503 + < 235 Da of lower tier) | `sim_plan_v2/plan_npex.jsonl` (`acq_plan2.py` on `sim_cache_npex/plan_sorted.jsonl`, first 1,018,503 + small) → `sim_plan_v5/plan_npex.jsonl` | singles from three runs: `sim3_mceA/npex` (plan v3 merged expansions, `sim3_expand.py`), `sim3_v5delta/npex` (v5 singles missing there), `sim3_v5rest/npex` (v5 singles only the old e6 sim2 had) | 66 files `final_*.jsonl.gz` (10 GB with coconut) | ft_C_prod for all three: v5delta/v5rest `run.sh` [V]; sim3_mceA from the session transcript (`M=$B/magma_smoke/mce4/prod/ft_C_prod.pt … tt_sim_pipe2.py --src $B/sim3_mceA/$k/plan_singles.jsonl --weights $M --mode C`) [V, transcript `~/.claude/projects/-home-ri-Dev-CASMI/3a8a81a8-….jsonl`] | final [V]; **sim3_mceA singles deleted 11-28** (`logs/cleanup_1128.out` "deleted ms2smiles/sim3_mceA (20G)"); `sim_cache_npex/` (plan_sorted) gone |
| `sim3_v5final/coconut` | ~391k filtered COCONUT | `sim_plan_v2/plan_coconut.jsonl` → `sim_plan_v5/plan_coconut.jsonl` | same three runs, `coconut` set | `final_*.jsonl.gz` | ft_C_prod | as above (`sim_cache_coconut/` gone) |
| `sim_ext2m/final` | 932,965 (0.466 ≤ T < 0.5) | `ext2m_list.py` → `structures.jsonl` → `acq_plan5.py` → `plan_v5.jsonl` | `sim_ext2m/run.sh`: 4.85M singles, 0 failed | [V] `assemble.out` | ft_C_prod [V] | complete, all intermediates present |
| `sim_ext3m/final` | 871,222 (0.445 ≤ T < 0.466) | `ext3m_list.py $E 0.445` | `sim_ext3m/run.sh` (list → plan → singles → sim → assemble → rows) | [V] `run.out` | ft_C_prod [V] | complete |
| `sim_coconut_nbr/final` | 332,412 (≤ 10 PubChem rows per COCONUT seed at T ≥ 0.9, filled from 0.8) | `coco_nbr_select.py` → `structures_new.jsonl` (already-simulated removed) | `sim_coconut_nbr/run.sh` | [V] | ft_C_prod [V] | complete |
| `sim_coconut_nbr07/final`, `sim_coconut_nbr50/final` | 0.7-0.8 fill; 50 per seed at T ≥ 0.7 | `coco_nbr_select.py` (`NBR_TMIN 0.7`, `NBR_K 50`) | their `run.sh` | [V] | ft_C_prod [V] | complete |
| `sim_coconut_gap/final` | 25,657 COCONUT structures never simulated | `to_sim.jsonl` | `logs/e2e_clean/sim_coconut_gap.sh` | [V] | ft_C_prod [V] | complete |
| `sim_pcnp/final_s0..s3` | PubChem-NP (NP-likeness ≥ 1) structures mix3 had seen | `pcnp_list.py` | run.sh was a sed copy of `sim_ext3m/run.sh` (transcript); **run.sh, plan and singles not on disk**; `finish2.sh` (assembly + rows) [V] | [V] | ft_C_prod (transcript `E=$B/sim_pcnp; M=$B/magma_smoke/mce4/prod/ft_C_prod.pt`) | finals only |

Which stores feed which model is in the e2e/FPNet documents; [DATA_CONTRACT.md](DATA_CONTRACT.md), 11-21 box item 5, lists the store set used for clean models.

Simulation speed: ~2,300 spectra/s on one RTX 5090 with 4 pipelined GPU processes (internal note `glacier-sim-pipeline.md`).

Known simulator artefact (not fixed in the stores): a precursor + 1.00783 Da peak (13C isotope learned as intact + H);
post-filter tested 12-03, no measurable effect (GLACIER.md "Precursor + 1.00783 Da false peak"; internal note `glacier-isotope-hpeak.md`).

---

## (e) Gaps: what cannot be byte-reproduced, and the best rebuild

| # | Gap | Why | Best approximate rebuild |
|---|---|---|---|
| G1 | **mce4 C base stopped by a wall-clock budget** (5.5 h, step 193,017 of a 1,000,000-step cosine schedule whose progress = max(step/steps, elapsed/5.5 h)) | the LR schedule and stop step depend on throughput (GPU sharing, 6 DataLoader workers) | rerun with `--steps 193017` and no `--hours`; the schedule then follows step progress, which differs from the original elapsed-time progress → statistically equivalent, not identical. Accept `ft_C_prod.pt` sha 4f347c4e… as the reference artefact |
| G2 | GPU nondeterminism everywhere | AdamW on CUDA, DataLoader worker ordering, no seed recorded for `glacier_ft.py` / `glacier_ft_mce.py` | expect cosine-level, not bitwise, agreement; compare to the eval numbers in each stage's `train.log` (e.g. mce4 tims single 0.7848, npex single 0.6475 at step 193,017) |
| G3 | No run script for **base2** and **base4_lr5** | launched by hand | reconstructed from their train.log headers (init, row counts, steps, LR at step 50) — `repro/glacier/02_train_base_chain.sh` |
| G4 | **missing.parquet creation** for `ft_full2` (12,445 molecules without [M+H]+) and `base3` / `base3/part2-8` (non-enveda selection, ≤ 10 per molecule×adduct) | written inline, not saved | the files themselves exist [V] (`ft_full2/missing.parquet`, `base3/missing.parquet`, `base3/part*/missing.parquet`); a rebuild should copy them. A from-scratch selector is sketched (marked reconstructed) |
| G5 | **sim3_mceA singles deleted** (11-28) and `sim_cache_npex` / `sim_cache_coconut` (plan_sorted inputs of plan v2) gone (the COCONUT `plan_sorted.jsonl` is re-derivable: `sim_cache.py prepare --source coconut`, identical counts on 12-16); `sim3_v5final` cannot be re-assembled from disk | disk cleanup (user-approved) | the plans survive (`sim_plan_v2`, `sim_plan_v3`, `sim_plan_v5`). Rebuild = expand **all** plan-v5 singles and simulate them once with ft_C_prod, then assemble with `ASM_SRC`/`ASM_PLAN` (what ext2m/ext3m did). Differences: batch-size/padding effects (mean cosine 0.9998 between batch sizes, internal note `glacier-sim-pipeline.md`) and nothing else, since all three original runs used the same weights |
| G6 | `sim_pcnp` run.sh / plan / singles missing | only finals kept | rerun `pcnp_list.py` → `acq_plan5.py` → singles → `tt_sim_pipe2.py` → assemble per shard (`repro/glacier/07_simulate_stores.sh`) |
| G7 | Inputs referenced by list/row scripts now missing: `$B/ms2smiles/v13g_mix2/exclude_ik14.json` (sim3_rows, pcnp_list, coco_nbr_select), `work/ms2smiles/pretrain_v1/exclude_keys.json` | deleted directories | for GLACIER itself not needed. For structure lists, rebuild the exclusion from `work/ms2smiles/eval_v4/holdout.parquet` + eval v3 answers, or (submission view) skip it: eval-key exclusion only protects local evaluation |
| G8 | ms-pred MAGMA commit not recorded (`$M/ms_pred_src` has no .git) | copied tree | the tree is on disk; ship it as is. The inference subset in PKG is commit 708148c2a8eb *12-16:* the copied tree is shipped as [third_party/ms-pred_src_used/](../third_party/ms-pred_src_used/) (MIT, unchanged). |
| G9 | `glacier_ft_mce.py`, `gl_cos_kaggle.py`, `coco_nbr_select.py` have uncommitted edits; scripts were first committed 11-19, after stages 1-11 ran (11-07 … 11-12) | git started 11-10 | glacier_ft_mce.py diff = opt-in `--compile`, `--fused_opt`, `MCE_WARMUP` (default 100): behaviour-neutral by default [V `git diff`]. Edits between 11-12 and 11-19 cannot be excluded [I] |
| G10 | Layer-1 source filter is a hand decision | from tables + user decisions | `logs/label_filter/layer1.parquet` is the materialised decision; reuse it |
| G11 | Upstream data versions: PubChem tier and COCONUT copies are third-party Kaggle datasets (`dmitriigluzdov/*`); their versions are whatever was downloaded ~11-05 | public datasets can change | keep `public_backup/` copies; record their dataset versions before archiving |
| G12 | Production npex A/B label scripts (`prod_e6/label_a.py`, `npex_b35/label_b.py`) and several per-stage `make_data.py` live only on the HDD | not in git | copied by path into the reconstructed scripts; consider `git add` of copies |

---

## Rebuild order (summary)

The scripts write into `$OUT_ROOT` (default `$B/ms2smiles/repro_glacier`), never into `$M`. Repo scripts with `$M` hard-coded
(`label_filter_stats.py`, `glacier_pool.py`, `envrest_merge.py`, `mce*_make_data.py`, `mce_synth.py`, `mce_prod_build.py`) are copied to
`$OUT_ROOT/code` with that path rewritten by `sed`. Inputs that cannot be regenerated (gaps G4, G10, the npex A/B production labels) are
copied from `$M`.

```
00_env.sh                       paths, interpreters (sourced by the others)
01_magma_labels_d3.sh           ft_full, ft_full2, base3 parts (depth 3)            CPU ~4-8 h
02_train_base_chain.sh          stages 1-7 (ft_full -> e5)                           GPU ~20 h
03_labels_d4_pool5.sh           part9/10/11 depth-4 labels, filters, pool5 + draws    CPU ~12 h
04_train_e6.sh                  stage 8                                              GPU ~4 h
05_train_mce_c_prod.sh          stages 9-11, sha check of ft_C_prod                   GPU ~8 h
06_sim_plans.sh                 structure lists + plans v2/v3/v5                      CPU
07_simulate_stores.sh           all stores with ft_C_prod                            GPU ~15 h
```

Times are from the original logs. Each script checks its inputs exist and stops otherwise.
