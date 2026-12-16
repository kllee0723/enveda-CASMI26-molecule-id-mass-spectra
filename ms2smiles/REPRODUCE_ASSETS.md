# Reproducing the remaining data assets of the CASMI 2026 submissions

Written 2026-12-15. The models have their own documents ([REPRODUCE_E2E_MIX.md](REPRODUCE_E2E_MIX.md), [REPRODUCE_DREAMS.md](REPRODUCE_DREAMS.md), [REPRODUCE_CONT2PROD.md](REPRODUCE_CONT2PROD.md), [REPRODUCE_FPNET.md](REPRODUCE_FPNET.md), [REPRODUCE_GLACIER.md](REPRODUCE_GLACIER.md)), and the retrieval-side datasets are itemised in [midx2_deps.md](../midx2_deps.md). This document covers the six mounted artifacts that neither of those described, listed as open in [repro/final/FROZEN.md](repro/final/FROZEN.md) §3.

**[V]** = verified on disk on 12-15. **[I]** = inferred from code without re-running. Path shorthand as in the other documents: `C` = `/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi`, repo root `/home/ri/Dev/CASMI`.

| Asset | Used by | Affects the ranking? | Section |
|---|---|---|---|
| `casmi26-pubchem-formula-count` | own2, ownnmr9 | yes (formula prior) | §1 |
| `casmi26-pubchem-popularity-prior` | own2, ownnmr9 | yes (popularity term) | §2 |
| `casmi26-midx2-glacier`, `casmi26-midx2-iceberg` | glacier: both; iceberg: ownnmr9 | yes (GLACIER / ICEBERG scoring) | §3 |
| `casmi26-eng2-fast` | ownnmr9 | no (cached rankers, same output) | §4 |
| `casmi26-eng2-rs` | ownnmr9 | no (Rust kernel, identical lists) | §5 |
| `casmi26-vllm-compile-cache` | own2, ownnmr9 | no (start-up speed only) | §6 |

---

## 1. pubchem-formula-count (16 MB, private)

**What it is.** `pubchem_formula_count.json`: molecular formula → number of PubChem structures carrying it, in the same Hill key format as `formula_prior.json`. The e2e formula predictor blends it with the Kaggle-side counts and the sampling vote (`--formula_source fused`, PubChem weight 0.01, Kaggle 0.05, vote 1.0). [V] [infer_e2e.py](infer_e2e.py) l.492, l.513.

**Generating code.** [pc_formula_count.py](pc_formula_count.py) (committed): counts `rdMolDescriptors.CalcMolFormula` over all 105.9 M structures of the PubChem tier, 16 workers, chunks of 500k.

```sh
.venv/bin/python ms2smiles/pc_formula_count.py 16     # ~40 min on 16 threads
```

**Inputs.** `pubchem_tier__pc_smiles.npy` / `pubchem_tier__pc_off.npy`. The committed script reads the published copy of those arrays; our own rebuild of the tier is [repro/build_pubchem_tier.py](repro/build_pubchem_tier.py) (one row per CID; stereo characters removed; single component, net charge 0, CHNOPSFClBrI, must contain carbon, 150–1250 Da; 106.05 M vs 105.88 M published rows, a 200k sample of the published tier is 99.999 % contained in the rebuild). [V] [midx2_deps.md](../midx2_deps.md) row 12. To rebuild end to end, point `T` in `pc_formula_count.py` at the rebuilt tier.

**Expected delta.** The count per formula shifts with the PubChem snapshot date (ours: 2026-10/12). The prior enters with weight 0.01, so the effect on ranking is small but not zero. Not re-measured.

## 2. pubchem-popularity-prior (43.9 GB, public)

**What it is.** PubChem tier, the chunked 10k fingerprints, and 43 annotation arrays (LOTUS references, PubMed ids, SID counts, synonym counts, NP-likeness, source masks, plus `delta_*` / `growth_*`). The e2e side reads the tier and the `pc_lsid` / `pc_lpmid` popularity arrays; the retrieval side reads more of them.

**Status.** Rebuilt by us on 12-13 ("option B") and uploaded under our own account with the same slug: the 43 annotation arrays were regenerated with the original author's published scripts on a fresh PubChem FTP snapshot (2026-12-12), while 66 files (tier, CID maps, patent counts, fingerprint chunks) are the original files plus rebuild evidence. [V] [midx2_deps.md](../midx2_deps.md) row "↳ popularity-prior 自有版".

**Generating code and record.** `C/midx2_repro/pubchem_annot/`: `TASK.md` (the spec), `scripts/` (the adapted author scripts), `out/` (rebuilt arrays), `REPORT.md` (per-array comparison). Shipped inside the dataset as `README_REBUILD.md` + `rebuild_evidence/`.

**Known deltas** (PubChem grew between the 2026-09-27 and 2026-12-12 snapshots): `pc_lsid` 96.9 % of rows exactly equal (r 0.9994), `pc_lpmid` 98.0 % (r 0.90; the CID-PMID dump was discontinued, so the CID→PMID table now comes from `Literature/cid_literature.tsv.gz`), `pc_lsynonyms` 96.0 %, `pool_lsid` 59.1 % (r 0.995), `pool_lpmid` 73.7 % (r 0.78), `pool_src_mask` 70.9 %; `delta_*` / `growth_*` structure columns identical, count columns drifted. End-to-end check with the rebuilt dataset mounted (`ownGPM`, local): exit 0, no degradation marker, base MRR@25 0.9162 vs 0.9177, top-1 identical for all 166 molecules. [V] same row.

## 3. midx2-glacier and midx2-iceberg (56 MB / 64 MB, public)

**What they are.** Inference *packages* (code + public checkpoints + wheels), not our trained weights:
- `casmi26-glacier`: a subset of ms-pred (github.com/coleygroup/ms-pred, commit `708148c2a8eb`, MIT) with pure-torch shims for the DGL / torch_scatter / LinSATNet functions GLACIER inference needs, plus the authors' MassSpecGym-trained `glacier.pt` (hosts' ruling, discussion 761105).
- `casmi26-iceberg`: the equivalent package for ICEBERG, plus the wheels both runners use (rdkit 2025.3.6 BSD-3, pytorch_lightning / torchmetrics / lightning_utilities Apache-2.0, einops MIT).

[V] `LICENSE-NOTICE.txt` inside the package, read 12-15.

**Our versions.** `wuliaokaola/casmi26-midx2-glacier` and `-iceberg` are the upstream packages with `__pycache__` removed, every remaining file byte-identical, keeping the inner folder name the code globs for (`**/casmi26-glacier/...`). The whole package must stay complete because the cell-42 ICE cache verifies against it. [V] [midx2_deps.md](../midx2_deps.md) row 7; [make_nb_midx2_own.py](make_nb_midx2_own.py) l.13-14 does the mount substitution.

**Rebuild.** Clone ms-pred at that commit, take the listed modules, download the published GLACIER / ICEBERG checkpoints, re-save as `{hyper_parameters, state_dict}` (tensors unchanged, fp32), add the shim files (our own code, in the package). Our fine-tuned GLACIER weights are a separate artifact: [REPRODUCE_GLACIER.md](REPRODUCE_GLACIER.md).

**In the submissions:** `casmi26-glacier` supplies the code that runs our `ft_C_prod`-derived GLACIER scoring in both notebooks; `casmi26-iceberg` is read by the ownnmr9 retrieval side (cell 41/42 ICE).

## 4. eng2-fast (120 MB, private; ownnmr9 only)

**What it is.** A speed-up package for frozen cells 32 / 34 (Engine 2, the two-ranker analog channel): `eng2_fast.py`, `pc_fast_patch.py`, `train_fp_cache_c.npz` (113 MB) and two ranker pickles (`ours_86b181b4….pkl`, `pv_37366c54….pkl`). [V] `C/kaggle_ds/casmi26-eng2-fast/`.

**Why it does not change the result.** [eng2_fast.py](eng2_fast.py) is the frozen `eng_runner.py` with one difference: the 12 HistGradientBoosting rankers (about 500 s of the stage) are unpickled instead of refitted **only when the cache key matches** — sha256 of the training npz, all ranker parameters and the sklearn version. The rankers depend solely on shipped npz files, never on test data; on any mismatch they are trained exactly as before. [V] module docstring and `cached()`.

**Rebuild.** Delete the two pickles and run the stage once with `--write_cache`; the notebook then writes an equivalent cache. `train_fp_cache_c.npz` is a feature cache derived from the shipped Engine-2 tables.

**Open point.** Engine 2 itself consumes third-party tables (`fp-models-v2`, `rank_train.npz`) whose provenance is discussed in [midx.md](../midx.md) §5 and was rebuilt for the final ownnmr9 line (table T); this document covers only the cache package.

## 5. eng2-rs (0.3 MB, private; ownnmr9 only)

**What it is.** One Python wheel, `eng2_ana-0.1.0-*.whl`: a Rust re-implementation of the Engine 2 analog search kernel (pyo3 0.22 + numpy 0.22, `crate-type = cdylib`). Source is in the repository: [rust/eng2_ana/](../rust/eng2_ana/Cargo.toml) (`src/`, `benchmark.py`, `smoke.py`).

**Build.** [rust/eng2_ana/build_v172.sh](../rust/eng2_ana/build_v172.sh) builds and validates inside the exact Kaggle GPU image (`gcr.io/kaggle-gpu-images/python@sha256:9a6bcfda…`, network disabled, cpuset 8-23) with maturin:

```sh
bash rust/eng2_ana/build_v172.sh JOB_DIR MATURIN_BINARY LIBRARY_INDEX_PICKLE TEST_PARQUET
```

**Why it does not change the ranking.** The notebook installs the wheel through the generated `midx_eng2_rs.py` and **falls back to the Numba kernel** if it is missing or fails to import. On the 40-molecule channel replay the analog lists (`eng_lists`) were byte-identical to the Numba kernel and the stage ran 2.7–3.0× faster; raw float32 scores differ by at most 3e-8, which the user accepted on 12-11. [V] [patch_nb_speed1212.py](patch_nb_speed1212.py) header; frozen cells `f32.py` l.20-28 of the decoded ownnmr9 notebook.

## 6. vllm-compile-cache (286 MB, private)

**What it is.** `compile_cache_e2e.tgz`: the vLLM / torch-inductor / Triton compile caches for the e2e engine configurations on a Kaggle T4, members rooted at `root/.cache/vllm/...`. Saves 40–45 s of `torch.compile` per engine start (12 starts in the e2e-alone run, about 6 minutes).

**Generating code.** [make_nb_vllm_cache.py](make_nb_vllm_cache.py) builds a throwaway notebook (`casmi26-vllm-cache`, nothing submitted) from the e2e smoke notebook: one molecule instead of ten, the three cache environment variables pointed at `/kaggle/working/compile_cache`, and a final cell that packs the directory and prints the compile / cache-hit lines of every log. The output is uploaded as this dataset.

```sh
.venv/bin/python ms2smiles/make_nb_vllm_cache.py OUT_DIR   # then push and run on T4, download the tgz
```

**Consumption.** The e2e-alone notebook extracts the tarball into `/` with **no** environment override, so the default cache paths match the ones recorded on the producing run; the fusion notebook uses the same patch for this reason ([patch_nb_fusion_ccache.py](patch_nb_fusion_ccache.py), [patch_nb_e2e_ccache.py](patch_nb_e2e_ccache.py)). A missing tarball only costs compile time.

**Caveat.** The cache key includes the cache path and the engine configuration, so it must be regenerated whenever model configs, the vLLM wheel or the cache location change; a stale cache simply misses. [V] cache-rebuild note of 12-11 (12/12 hits after regeneration).
