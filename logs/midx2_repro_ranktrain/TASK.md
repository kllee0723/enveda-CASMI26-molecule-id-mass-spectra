# Task (from Claude, CASMI project): public-input rebuild, stage 1 of prvsiyan's ranker-training rows (rank_train.npz)

## Goal
Run the PUBLISHED reconstruction recipes of prvsiyan/casmi26-generation-code (copied to ./src, Apache-2.0) on public inputs, to produce:
  (a) the fp-models-v2 preparation outputs: data/ (flat library export), struct fingerprints, db/coconut_clean.parquet, ds/spec.npz + ds/split.pkl, the candidate pool (pool_fp.npy, pool_mass.npy, pool_meta.pkl), up_train/
  (b) the chain-3 ranker caches: c2_np_recs2.public.pkl, generated/ c1 + c2 feature caches, c2_fragscores.public.pkl
Do NOT train any model (skip the two train_fp3 / train_fp4 commands). Do NOT run make_ranker3.py.

## Working directory (everything happens here)
/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/midx2_repro/ranktrain
  src/                      read the two READMEs first:
                            src/../ (not copied) — the recipes are quoted below; the code is under src/fp-models-v2/ and src/ranker-features/
  inputs/train.parquet      competition train (2,539,608 spectra), symlink, READ ONLY
  inputs/coconut_csv-09-2026.csv -> coconut_csv-10-2026.csv   COCONUT 10-2026 (CC0) converted to the 3 columns build_coconut.py reads.
                            (the original used the 09-2026 CSV, not available; this is a known, accepted version difference)
Python: /home/ri/Dev/CASMI/.venv479/bin/python (RDKit 2026.03.3, numpy, pandas, pyarrow, torch). Use exactly this interpreter.

## Recipe A (from source-files/assets/casmi26-fp-models-v2/README.md), run from work/fp-v2 (create it):
```sh
mkdir -p work/fp-v2 && cd work/fp-v2
source_dir=../../src/fp-models-v2/preparation
input_train=../../inputs/train.parquet
input_coconut=../../inputs/coconut_csv-09-2026.csv
python "$source_dir/prepare_legacy_exports.py" flat --train "$input_train" --output data
ln -s ../../../inputs/train.parquet data/train.parquet
mkdir -p db/coconut
ln -s ../../../../inputs/coconut_csv-09-2026.csv db/coconut/coconut_csv-09-2026.csv
python "$source_dir/build_fps.py"
python "$source_dir/build_coconut.py"
python "$source_dir/build_dataset.py"
python "$source_dir/prepare_legacy_exports.py" selected --data data --output up_train
python "$source_dir/build_pool.py"
```
(check the relative symlink targets resolve to the real files; fix the number of ../ if the layout differs, and note it)

## Recipe B (from source-files/assets/casmi26-ranker-features/README.md), chain-3 reconstruction, run from the working directory root:
```sh
python src/ranker-features/public-rebuilds/rebuild_c2_np_recs2.py --train inputs/train.parquet --split work/fp-v2/ds/split.pkl --pool-dir work/fp-v2 --output src/ranker-features/public-rebuilds/c2_np_recs2.public.pkl --max-mols 400 --seed 0
python src/ranker-features/public-rebuilds/rebuild_public_feature_caches.py --train inputs/train.parquet --records src/ranker-features/public-rebuilds/c2_np_recs2.public.pkl --output-dir src/ranker-features/public-rebuilds/generated --modes c1 c2 --full
python src/ranker-features/public-rebuilds/rebuild_public_c2_fragscores.py --records src/ranker-features/public-rebuilds/c2_np_recs2.public.pkl --pool-dir work/fp-v2 --output src/ranker-features/public-rebuilds/c2_fragscores.public.pkl --full
```
(the README writes --pool-dir inputs/pool: our pool is the one Recipe A builds in work/fp-v2)

## Rules (all mandatory)
- Every python command runs as: `taskset -c 8-11 /home/ri/Dev/CASMI/.venv479/bin/python ...` with env OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMBA_NUM_THREADS=4. If a script creates a multiprocessing Pool with os.cpu_count() / no size, run it with a sitecustomize or env override so it uses at most 4 workers, or edit ONLY a copy of that script under work/patched/ (never the originals in src/) and record the diff in REPORT.md.
- Memory: the machine has 62 GB shared with another job; keep this task under ~25 GB RSS. If a step needs more, stop and report instead of forcing it.
- Write ONLY inside /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/midx2_repro/ranktrain. Never touch /kaggle, /home/ri/Dev/CASMI (except reading the interpreter), or any other path.
- No network, no pip installs, no git, no Kaggle API, no GPU use (CPU only: set CUDA_VISIBLE_DEVICES="").
- Never kill processes you did not start. Do not edit files under src/ (copy to work/patched/ if a fix is unavoidable).
- Run long steps with nohup and logs under logs/ (one log per step), and record start/end time of each step.
- If a step fails, read the traceback, make the smallest fix in a work/patched/ copy, record it, and continue. If it cannot be fixed in a bounded way, stop and report.

## Deliverable
REPORT.md in the working directory: per step — command actually run, wall time, peak memory if known, outputs (file, size, shape / row count), any fix (with diff) and any deviation from the README. For split.pkl: counts of VAL and forced. For the pool: number of structures. For c2_np_recs2.public.pkl: number of records and the summary the script prints. End with a list of everything still missing for make_ranker3.py (expected: hard_feats.pkl, val_model_logits_combo.npy, hard_model_logits.npy, and the exact feat_c2 / c2_np_recs2 writers).
