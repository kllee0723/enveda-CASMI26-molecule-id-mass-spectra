# Public-input rebuild — fp-models-v2 preparation + chain-3 ranker caches

Date: 2026-12-12
Working directory: `/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/midx2_repro/ranktrain`
Interpreter: `/home/ri/Dev/CASMI/.venv479/bin/python` (RDKit 2026.03.3, numpy, pandas, pyarrow, torch)

Every Python command was run as:

```sh
nohup env OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
  NUMBA_NUM_THREADS=4 CUDA_VISIBLE_DEVICES="" \
  /home/ri/Dev/CASMI/.venv479/bin/python work/runstep.py <log> <stats> \
  taskset -c 8-11 /home/ri/Dev/CASMI/.venv479/bin/python <script> ...
```

`work/runstep.py` (written for this task, stdlib only) spawns the `taskset -c 8-11 ... python`
command, redirects stdout/stderr to the per-step log, samples the process tree's
`VmRSS` and `Pss` once per second, and writes wall time / peak memory / return code to
`logs/<step>.stats`. No network, pip, git, GPU or Kaggle API was used. Nothing outside
this working directory was written.

The two upstream READMEs were **not** included in `./src` (as TASK.md notes), so the
commands quoted in TASK.md were used verbatim, with the pool-dir substitution stated in
TASK.md for Recipe B.

## At a glance

| # | step | wall | peak PSS | peak RSS (tree) |
|---|------|------|----------|-----------------|
| A1 | `prepare_legacy_exports.py flat` | 30.2 s | n/a (single process; RSS≈PSS) | 18.24 GB |
| A2 | `build_fps.py` (patched Pool 4) | 77.4 s | n/a | 10.00 GB |
| A3 | `build_coconut.py` (patched Pool 4) | 94.5 s | n/a | 1.77 GB |
| A4 | `build_dataset.py` (patched Pool 4) — reported run | 58.9 s | **8.96 GB** | 33.31 GB |
| A5 | `prepare_legacy_exports.py selected` | 10.1 s | 6.02 GB | 6.04 GB |
| A6 | `build_pool.py` (patched Pool 4) | 243.3 s | **18.05 GB** | 38.65 GB |
| B1 | `rebuild_c2_np_recs2.py` | 4.0 s | 0.28 GB | 0.32 GB |
| B2 | `rebuild_public_feature_caches.py --full` | 1319.1 s | **17.63 GB** | 17.72 GB |
| B3 | `rebuild_public_c2_fragscores.py --full` | 62.8 s | 0.22 GB | 0.32 GB |

Summed-RSS values overcount substantially for forked workers (copy-on-write pages are
charged to every process); PSS is the meaningful figure. The largest PSS observed was
**18.05 GB (A6)**, under the ~25 GB budget. The A4 first run and A4b reported run are
identical; A4 was re-run once with PSS instrumentation (deterministic code, same outputs).

---

# Recipe A — fp-models-v2 preparation (run from `work/fp-v2`)

## A0. Workspace and symlinks

```sh
mkdir -p work/fp-v2 && cd work/fp-v2
ln -s ../../../inputs/train.parquet data/train.parquet
mkdir -p db/coconut
ln -s ../../../../inputs/coconut_csv-09-2026.csv db/coconut/coconut_csv-09-2026.csv
```

Relative depths in TASK.md were already correct for this layout; no `../` fix was needed.

* `data/train.parquet` → `/home/ri/Dev/CASMI/data/train.parquet` (the `inputs/train.parquet`
  symlink target). Resolved and readable.
* `db/coconut/coconut_csv-09-2026.csv` → `inputs/coconut_csv-10-2026.csv` (the `inputs/`
  symlink is named 09-2026 but points at the 10-2026 file, per TASK.md). Resolved and readable.

## A1. Flat library export

```sh
python ../../src/fp-models-v2/preparation/prepare_legacy_exports.py flat \
  --train ../../inputs/train.parquet --output data
```

* 01:35:02 → 01:35:32, wall **30.2 s**, peak RSS **18.24 GB** (single process).
* Script print: `{"peaks": 401806233, "spectra": 2539608}`; loader print:
  `loaded 2539608 spectra, 401806233 peaks in 12.8s`.
* Outputs (`work/fp-v2/data/`):

| file | bytes | shape / content |
|---|---|---|
| `lib_off.npy` | 20,317,000 | int64, 2,539,609 offsets (= 2,539,608 spectra) |
| `lib_mz.npy` | 1,607,225,060 | float32, 401,806,233 peaks |
| `lib_in.npy` | 1,607,225,060 | float32, 401,806,233 intensities |
| `lib_meta.pkl` | 343,961,834 | dict of 9 metadata columns |
| `train.parquet` | symlink | → `inputs/train.parquet` |

## A2. Structure fingerprints

Run from a patched copy (only `Pool(10)` → `Pool(4)`; see “Fixes”):

```sh
python ../../work/patched/fp-models-v2/preparation/build_fps.py
```

* 01:36:00 → 01:37:18, wall **77.4 s**, peak RSS **10.00 GB** (Pool of 4).
* Prints:

  ```
  unique structures: 275810
  valid: 275810  (70.7s)
  FP matrix (275810, 10407) packed (275810, 1301)
  bits with freq in [0.005,0.995]: 6930
  ```
* Outputs: `data/struct_fp.npy` 358,828,938 B (275,810 × 1,301 packed uint8);
  `data/struct_fp_meta.pkl` 17,095,875 B; `data/struct_fp_freq.npy` 83,384 B.

## A3. COCONUT cleaning

```sh
python ../../work/patched/fp-models-v2/preparation/build_coconut.py
```

* 01:38:12 → 01:39:46, wall **94.5 s**, peak RSS **1.77 GB** (Pool of 4).
* Prints:

  ```
  coconut rows 738794 1s
  normalized 712671 92s
  unique ik14 461997
  formula counts: 86034 median isomers/formula 1.0
  ```
* Output: `db/coconut_clean.parquet` 26,689,289 B, **461,997 rows** × 5 columns
  (`ik14, smiles, formula, mass, np_likeness`).

## A4. Dataset tensors and structure split

```sh
python ../../work/patched/fp-models-v2/preparation/build_dataset.py
```

First run 01:41:12 → 01:42:15 (62.4 s, RSS 33.4 GB). Re-run with PSS instrumentation
01:43:18 → 01:44:17, wall **58.9 s**, peak PSS **8.96 GB** (summed RSS 33.31 GB).
Same deterministic output (seed 0; `Pool.imap` preserves order).

```
meta loaded 7s
usable spectra: 2334564 / 2539608
final spectra: 2334564  (7s)
val structures: 2750 (forced np-examples 250)
val spectra 112964 / train spectra 2221600
chunks 117
flat peaks (104595982,) 49s
saved. total 55s
```

* `ds/spec.npz` 920,814,810 B:

| key | shape | dtype |
|---|---|---|
| `off` | (2,334,565,) | int64 |
| `mz` | (104,595,982,) | float32 |
| `it` | (104,595,982,) | float32 |
| `prec` | (2,334,564,) | float32 |
| `ad` | (2,334,564,) | int16 |
| `ins` | (2,334,564,) | int8 |
| `ce` | (2,334,564,) | float32 |
| `mode` | (2,334,564,) | float32 |
| `six` | (2,334,564,) | int32 |
| `is_val` | (2,334,564,) | bool |
| `src` | (2,334,564,) | int64 |

* `ds/split.pkl` 47,965 B — **VAL = 2,750 structures**, **forced = 250 structures**
  (VAL includes the 250 forced enveda-np-examples structures plus 2,500 sampled).

## A5. Selected-bit fingerprint export (`up_train/`)

```sh
python ../../src/fp-models-v2/preparation/prepare_legacy_exports.py selected \
  --data data --output up_train
```

* 01:44:46 → 01:44:56, wall **10.1 s**, peak PSS **6.02 GB**.
* Script print:
  `{"selected_bits": 6930, "selection_scope": "all legacy training structures, including legacy validation structures", "structures": 275810}`
* Outputs: `fp_bits.npy` 55,568 B (6,930 int64 bit indices);
  `fp_sel.npy` 239,127,398 B (275,810 × 867 packed uint8);
  `fp_meta.pkl` 17,095,875 B.

## A6. Candidate pool

```sh
python ../../work/patched/fp-models-v2/preparation/build_pool.py
```

* 01:45:36 → 01:49:40, wall **243.3 s**, peak PSS **18.05 GB** (summed RSS 38.65 GB; Pool of 4).
* Prints:

  ```
  train structs 275810, new coconut 436387
  coconut fps 436387 (188s)
  train masses (220s)
  POOL (711703, 6930) mass 80.0-1398.7 242s
  ```
* **Pool = 711,703 structures** (6930 selected bits), sorted by exact mass, 80.0–1398.7 Da.
  `pool_meta['src']` counts: 275,316 train-origin + 436,387 COCONUT-origin
  (494 of the 275,810 train structures fall outside the 80–1400 Da mass filter).
* Outputs: `pool_fp.npy` 617,046,629 B (711,703 × 867 packed uint8);
  `pool_mass.npy` 5,693,752 B; `pool_meta.pkl` 64,844,954 B.

---

# Recipe B — chain-3 ranker caches (run from the working-directory root)

The public-rebuild scripts enforce that `--output` / `--output-dir` live inside their own
directory (`Path(__file__).parent`), so the three artifacts were written under
`src/ranker-features/public-rebuilds/` exactly as the TASK commands specify. These are new
output files; no source file was modified.

## B1. c2 query records

```sh
python src/ranker-features/public-rebuilds/rebuild_c2_np_recs2.py \
  --train inputs/train.parquet --split work/fp-v2/ds/split.pkl --pool-dir work/fp-v2 \
  --output src/ranker-features/public-rebuilds/c2_np_recs2.public.pkl \
  --max-mols 400 --seed 0
```

* 01:50:19 → 01:50:23, wall **4.0 s**, peak PSS 0.28 GB.
* **250 records** written to `c2_np_recs2.public.pkl` (2,608,623 B).
* Summary printed by the script:

  ```json
  {"forced_keys": 250, "input_train_rows": 2539608,
   "output": ".../src/ranker-features/public-rebuilds/c2_np_recs2.public.pkl",
   "output_records": 250, "row_groups_with_selected_spectra": [20],
   "source_row_max": 2539607, "source_row_min": 2538424,
   "source_spectra": 1086}
  ```
* Record statistics: 1–8 spectra per record (median 4); candidate windows 2–401
  (median 58); `truth >= 0` for all 250 records (every query structure is in the pool).
  Fields: `adduct, cand, ce, idxs, instr, key, mode, prec, spec, target, truth`.

## B2. c1 + c2 feature caches (full)

```sh
python src/ranker-features/public-rebuilds/rebuild_public_feature_caches.py \
  --train inputs/train.parquet \
  --records src/ranker-features/public-rebuilds/c2_np_recs2.public.pkl \
  --output-dir src/ranker-features/public-rebuilds/generated --modes c1 c2 --full
```

* 01:51:47 → 02:13:47, wall **1,319.1 s** (each mode ≈ 650 s), peak PSS **17.63 GB**.
* Library loader print: `loaded 2539608 spectra, 401806233 peaks in 16.1s`.
* Final script print:

  ```json
  {"elapsed_seconds": 1309.724,
   "output": {"feat2_c1": ".../generated/feat2_c1.public.pkl",
              "feat_c2": ".../generated/feat_c2.public.pkl"},
   "rows": 250}
  ```
* Outputs, **250 rows each**:
  * `generated/feat2_c1.public.pkl` 870,972 B — per record `(library_scores dict,
    top-120 analog (key, score) list)`.
  * `generated/feat_c2.public.pkl` 644,833 B — per record `(library_scores dict,
    top-80 analog (key, score) list)`.

## B3. c2 fragment scores (full)

```sh
python src/ranker-features/public-rebuilds/rebuild_public_c2_fragscores.py \
  --records src/ranker-features/public-rebuilds/c2_np_recs2.public.pkl \
  --pool-dir work/fp-v2 \
  --output src/ranker-features/public-rebuilds/c2_fragscores.public.pkl --full
```

* 02:13:59 → 02:15:02, wall **62.8 s**, peak PSS 0.22 GB.
* **250 rows**, one score vector per record; each vector length equals that record's
  `len(cand)` (checked for all 250). Scores span 0.0–1.0; 246/250 records have at least
  one non-zero candidate.
* Output: `c2_fragscores.public.pkl` 185,893 B. Print:
  `{"rows": 250, "output": ".../c2_fragscores.public.pkl"}`.

---

# Fixes

Only one kind of change was necessary: the four preparation scripts hardcode
`multiprocessing.Pool(10)`, which would start 10 workers (and 10 RDKit copies) even under
`taskset -c 8-11`. Copies were made under `work/patched/fp-models-v2/preparation/` and
`Pool(10)` was changed to `Pool(4)`; `speclib.py` and `fpmodel.py` were copied unchanged so
the patched scripts keep their sibling imports. A4–A6 were run from the patched copies;
A1/A5 (`prepare_legacy_exports.py`) create no pool and were run from `src/` unchanged.

Diff (identical hunk in all four files; `build_pool.py` has two occurrences):

```diff
--- src/fp-models-v2/preparation/build_fps.py
+++ work/patched/fp-models-v2/preparation/build_fps.py
@@ -33,7 +33,7 @@
-    with Pool(10) as p:
+    with Pool(4) as p:

--- src/fp-models-v2/preparation/build_coconut.py
+++ work/patched/fp-models-v2/preparation/build_coconut.py
@@ -33,7 +33,7 @@
-    with Pool(10) as p:
+    with Pool(4) as p:

--- src/fp-models-v2/preparation/build_dataset.py
+++ work/patched/fp-models-v2/preparation/build_dataset.py
@@ -63,7 +63,7 @@
-    with Pool(10) as p:
+    with Pool(4) as p:

--- src/fp-models-v2/preparation/build_pool.py
+++ work/patched/fp-models-v2/preparation/build_pool.py
@@ -37,7 +37,7 @@
-    with Pool(10) as p:
+    with Pool(4) as p:
@@ -45,7 +45,7 @@
-    with Pool(10) as p:
+    with Pool(4) as p:
```

No other code changes were made. Recipe B scripts were run unmodified.

# Deviations and notes

1. **COCONUT version**: the recipe names `coconut_csv-09-2026.csv`; the available file is
   `inputs/coconut_csv-10-2026.csv`, exposed through the 09-2026 symlink. This is the
   version difference explicitly accepted in TASK.md.
2. **Recipe B pool directory**: `--pool-dir work/fp-v2` (the pool built by Recipe A), as
   TASK.md specifies instead of the README's `inputs/pool`.
3. **READMEs absent**: `src/.../README.md` was not copied into `./src`; the recipes quoted
   in TASK.md were followed.
4. **Recipe B output location**: the rebuild scripts refuse outputs outside their own
   directory, so `c2_np_recs2.public.pkl`, `generated/feat2_c1.public.pkl`,
   `generated/feat_c2.public.pkl` and `c2_fragscores.public.pkl` live under
   `src/ranker-features/public-rebuilds/` as the TASK commands state.
5. **A4 run twice**: the first run (62.4 s) predates PSS instrumentation; it was repeated
   (58.9 s) to obtain an accurate peak figure. Both runs are deterministic and produced
   the same files (seed 0, ordered `imap`); the reported artifacts are from the second run.
6. **Memory measurement**: `runstep.py` reports both summed `VmRSS` and summed `Pss` over
   the process tree. RSS double-counts copy-on-write pages inherited by forked workers
   (e.g. A4: 33.31 GB RSS vs 8.96 GB PSS), so PSS is the figure used against the 25 GB
   budget. PSS was not sampled for A1–A3 (instrumentation added before A4), but A1 is a
   single process (RSS = 18.24 GB is the real figure) and A2/A3 have small worker sets.
7. **Automatic caches under `src/`**: Python/numba wrote `__pycache__` bytecode and numba
   kernel caches next to the scripts that were imported/run
   (`src/fp-models-v2/preparation/__pycache__`, `src/ranker-features/public-rebuilds/__pycache__`).
   This is automatic interpreter behaviour, not a source edit.
8. **A4 usable-spectra print**: in this dataset every spectrum passing the ≥3-peak /
   finite-precursor filter also passes the ±20 ppm and structure-key filters, so
   `usable spectra` and `final spectra` are both 2,334,564 (205,044 spectra lost to the
   ≥3-peak / finite-precursor condition).

# What is still missing for `make_ranker3.py`

`make_ranker3.py` (in `src/ranker-features/original-chain2/`) expects a chain-2 working
layout (`data/...` plus the pool in `.`), not the public-rebuild layout. As of this
report, these inputs do **not** exist:

1. **`data/hard_feats.pkl`** — dataset B features (`{'c1','c2','frag','meta'}` for the 569
   obscure held-out structures). Its writer `gen_feats_hard.py` also needs
   **`data/val_hard.pkl`**, which is missing too. Neither is produced by the public
   rebuild path (it has no equivalent of `val_hard.py`; `val_hard.py` selects 600 of
   `VAL - forced` with seed 3, 569 of which survive).
2. **`data/val_model_logits_combo.npy`** — fingerprint-model logits for dataset A. Needs a
   trained spectrum→fingerprint model and the `score_model.py` / `hard_logits_combo.py`
   scoring path. Model training (`train_fp3`, `train_fp4`) was explicitly out of scope.
3. **`data/hard_model_logits.npy`** — the same model logits for dataset B; likewise needs
   the trained model.
4. **The exact `feat_c2` / `feat2_c1` writers** — the historical `gen_feats.py` writes
   `data/feat2_c1.pkl` and `data/feat_c2.pkl` from **`data/c2_np_recs.pkl`** using
   `libsearch.Lib()`. The public rebuild writes equivalent list-of-`(library_scores,
   analog_list)` caches, but under `generated/feat2_c1.public.pkl` and
   `generated/feat_c2.public.pkl`, derived from `c2_np_recs2.public.pkl`; file names,
   location and exact derivation are not the retained ones.
5. **The exact `c2_np_recs2` writer output** — the historical writer is
   `eval_c2.build_val_queries/collect`: records with
   `key,target,cand,truth,spec,prec,adduct,ce(=0.0),mode,instr,analog`, written to
   `data/c2_np_recs2.pkl`. Our public script produces the same core fields (plus real CE
   values and an `idxs` field, and without the precomputed `analog` field) at
   `src/ranker-features/public-rebuilds/c2_np_recs2.public.pkl`. It is structurally
   compatible but not the same file/name/derivation (and is not paired with
   `data/c2_np_recs.pkl`, which `gen_feats.py` expects).
6. **Working-directory placement** — `make_ranker3.py` calls `cc.Pool('.')` and reads
   `data/...`; the pool currently lives in `work/fp-v2/` and the caches in
   `src/ranker-features/public-rebuilds/`. They must be copied/symlinked into the chain-2
   work directory (`pool_*.npy|pkl` at `.`, caches at `data/`) before it can run.
7. **`rank_train.npz` itself** — the stage-1 training matrix is the *output* of
   `make_ranker3.py` (`up_rank3/rank_train.npz`); it was not produced because the task
   explicitly forbids running `make_ranker3.py`. It remains blocked on items 1–6.
