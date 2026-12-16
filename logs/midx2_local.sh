#!/bin/bash
# (12-12 goal midx2) local midx-only runs, npex A+B 166 (/kaggle/subset_npexab: train without the answers), local GPU, E-cores 12-23,
# 8 threads, scoring-rerun mode (--full). Variants: base = m0531rjv (= vlv midx side + speed-ups), m2 = midx2 (E+A+J), m2J / m2A / m2E =
# one part each. Same procedure as logs/m0531_local_rerun2.sh (kaggle_input_only.sh + local fingerprint_index.py fix).
cd /home/ri/Dev/CASMI; K=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/kaggle_tt; S=/kaggle/subset_npexab
R=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/local_eval/midx2; FIX=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/local_eval/m0531chk/localfix/fingerprint_index.py
stamp() { echo "$(TZ=Asia/Tokyo date '+%m-%d %H:%M:%S') $*"; }
[ -d /kaggle/input_all ] && { stamp "STOP: input still switched"; exit 1; }
[ -z "$(ls -A /kaggle/working)" ] || { stamp "STOP: /kaggle/working not empty"; exit 1; }
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 NUMBA_NUM_THREADS=8
for X in "base $K/nb_fusion_d24m3pi_m0531rjv_smoke" "m2 $K/midx2/full" "m2J $K/midx2/onlyJ" "m2A $K/midx2/onlyA" "m2E $K/midx2/onlyE"; do
  set -- $X; N=$1; D=$2; O=$R/$N; mkdir -p $O; stamp "=== $N start ($D)"
  NB=$(ls $D/*.ipynb | head -1); .venv/bin/python ms2smiles/local_midx_harness.py $NB $O/nb_local.ipynb > $O/harness.log 2>&1 || { stamp "STOP: harness $N"; cat $O/harness.log; exit 1; }
  bash ms2smiles/kaggle_input_only.sh on $D/kernel-metadata.json > $O/input.log 2>&1 || { stamp "STOP: input on failed"; tail -3 $O/input.log; exit 1; }
  P=/kaggle/input/datasets/dmitriigluzdov/casmi26-pubchem-popularity-prior; rm -f $P/fingerprint_index.py; cp $FIX $P/fingerprint_index.py
  C=/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra; for f in train.parquet test.parquet sample_submission.csv; do rm -f $C/$f; ln -s $S/$f $C/$f; done
  TR=""; [ $N = m2 ] && TR="strace -f -qq -e trace=open,openat -e status=successful -o $O/strace.txt"   # m2: file-access trace (own datasets: only files read)
  t0=$(date +%s); $TR taskset -c 12-23 .venv479/bin/python -u ms2smiles/run_nb_local.py $O/nb_local.ipynb --full > $O/run.log 2>&1; rc=$?
  stamp "=== $N exit $rc $(( $(date +%s) - t0 )) s"
  find /kaggle/working -maxdepth 2 \( -name "*.csv" -o -name "*audit*.json" -o -name "*.log" -o -name executed.ipynb -o -name "eng_lists.json" -o -name "analog_logits.npz" \) -newer $O/nb_local.ipynb -exec cp {} $O/ \; 2>/dev/null
  bash ms2smiles/kaggle_input_only.sh off >> $O/input.log 2>&1
  A=$R/runs/$N; mkdir -p $A; mv /kaggle/working/* $A/ 2>/dev/null
  [ $rc = 0 ] || stamp "WARN: $N failed (log $O/run.log), continuing"
done
stamp "all done"
