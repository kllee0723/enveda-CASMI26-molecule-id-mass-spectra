#!/bin/bash
# (12-12) continuation of logs/midx2_local.sh (killed by PID after m2 had started, so that m2F runs before the per-part ablations).
# 1. wait for the m2 run (strace PID given as $1) to end, then do m2's post steps (copy outputs, input off, archive);
# 2. variants m2F (midx2 + FR 3-25 off) -> m2J -> m2A -> m2E, same body as midx2_local.sh.
cd /home/ri/Dev/CASMI; K=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/kaggle_tt; S=/kaggle/subset_npexab
R=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/local_eval/midx2; FIX=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/local_eval/m0531chk/localfix/fingerprint_index.py
stamp() { echo "$(TZ=Asia/Tokyo date '+%m-%d %H:%M:%S') $*"; }
M2PID=$1; [ -n "$M2PID" ] || { stamp "STOP: no m2 pid"; exit 1; }
while kill -0 $M2PID 2>/dev/null; do sleep 30; done
O=$R/m2; stamp "=== m2 exit ? (process ended; parent script was killed, check $O/run.log)"
find /kaggle/working -maxdepth 2 \( -name "*.csv" -o -name "*audit*.json" -o -name "*.log" -o -name executed.ipynb -o -name "eng_lists.json" -o -name "analog_logits.npz" \) -newer $O/nb_local.ipynb -exec cp {} $O/ \; 2>/dev/null
bash ms2smiles/kaggle_input_only.sh off >> $O/input.log 2>&1
A=$R/runs/m2; mkdir -p $A; mv /kaggle/working/* $A/ 2>/dev/null
[ -d /kaggle/input_all ] && { stamp "STOP: input still switched"; exit 1; }
[ -z "$(ls -A /kaggle/working)" ] || { stamp "STOP: /kaggle/working not empty"; exit 1; }
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 NUMBA_NUM_THREADS=8
for X in "m2F $K/midx2/fullF" "m2J $K/midx2/onlyJ" "m2A $K/midx2/onlyA" "m2E $K/midx2/onlyE"; do
  set -- $X; N=$1; D=$2; O=$R/$N; mkdir -p $O; stamp "=== $N start ($D)"
  NB=$(ls $D/*.ipynb | head -1); .venv/bin/python ms2smiles/local_midx_harness.py $NB $O/nb_local.ipynb > $O/harness.log 2>&1 || { stamp "STOP: harness $N"; cat $O/harness.log; exit 1; }
  bash ms2smiles/kaggle_input_only.sh on $D/kernel-metadata.json > $O/input.log 2>&1 || { stamp "STOP: input on failed"; tail -3 $O/input.log; exit 1; }
  P=/kaggle/input/datasets/dmitriigluzdov/casmi26-pubchem-popularity-prior; rm -f $P/fingerprint_index.py; cp $FIX $P/fingerprint_index.py
  C=/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra; for f in train.parquet test.parquet sample_submission.csv; do rm -f $C/$f; ln -s $S/$f $C/$f; done
  t0=$(date +%s); taskset -c 12-23 .venv479/bin/python -u ms2smiles/run_nb_local.py $O/nb_local.ipynb --full > $O/run.log 2>&1; rc=$?
  stamp "=== $N exit $rc $(( $(date +%s) - t0 )) s"
  find /kaggle/working -maxdepth 2 \( -name "*.csv" -o -name "*audit*.json" -o -name "*.log" -o -name executed.ipynb -o -name "eng_lists.json" -o -name "analog_logits.npz" \) -newer $O/nb_local.ipynb -exec cp {} $O/ \; 2>/dev/null
  bash ms2smiles/kaggle_input_only.sh off >> $O/input.log 2>&1
  A=$R/runs/$N; mkdir -p $A; mv /kaggle/working/* $A/ 2>/dev/null
  [ $rc = 0 ] || stamp "WARN: $N failed (log $O/run.log), continuing"
done
stamp "all done"
