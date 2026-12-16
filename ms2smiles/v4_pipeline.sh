#!/bin/bash
# v4 = v3 training set (v2 rows + 150k ICEBERG-simulated COCONUT rows) + 1M ICEBERG-simulated NP-like PubChem rows.
# Waits for the merged PubChem simulation, trains 1 epoch from the base model, copies the last checkpoint, samples 64
# SMILES per fold-0 eval molecule (rank-1 predicted formula, as v3) and scores v4 next to v3.
# RESUME=<checkpoint dir> continues an interrupted run (2026-10-29: the root SSD filled up at step 30467; the training
# log now goes to the HDD).
set -e
cd "$(dirname "$0")/.."
B=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles
SIM_COCONUT=$B/sim_coconut/aux_coconut_sim.jsonl
SIM_PUBCHEM=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/pubchem_np/sim/pubchem_np_sim.jsonl
PY=/home/ri/Dev/arc26/.venv/bin/python
export MODELSCOPE_CACHE=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/modelscope_cache
MERGED_FLAG="${MERGED_FLAG:?path of the simulation job output, which prints 'merged' when done}"
until grep -q '^merged' "$MERGED_FLAG" 2>/dev/null; do sleep 60; done
echo "simulation merged: $(wc -l < $SIM_PUBCHEM) rows"

TRAIN="work/ms2smiles/train_fold0_v2.jsonl work/ms2smiles/train_fold0_v2b.jsonl $SIM_COCONUT $SIM_PUBCHEM" \
VAL='work/ms2smiles/val_fold0_v2.jsonl#500' EPOCHS=1 LR=3e-5 BS=12 MAX_LENGTH=768 SAVE_STEPS=4000 \
OUT=$B/out/q08b_v4_fold0 RESUME="${RESUME:-}" bash ms2smiles/train.sh > $B/train_q08b_v4_fold0${RESUME:+_resume}.log 2>&1
echo "training done"

# the latest checkpoint by step number (the HDD path itself contains dashes, so sort on the last field only)
SRC=$(ls -d $B/out/q08b_v4_fold0/v*/checkpoint-* | awk -F- '{print $NF, $0}' | sort -n | tail -1 | cut -d' ' -f2)
CK=$B/eval_ckpts/v4_final
rm -rf $CK && cp -r "$SRC" $CK
echo "evaluating $SRC (copied to $CK)"
$PY ms2smiles/generate.py --ckpt $CK --data work/ms2smiles/val_eval_predf_fold0_v2.jsonl --n 64 --batch 4 \
    > work/ms2smiles/gen_v4_n64.log 2>&1
for v in v3_final v4_final; do
  echo "=== $v"
  /home/ri/Dev/CASMI/.venv/bin/python ms2smiles/score.py $B/eval_ckpts/$v/gen_val_eval_predf_fold0_v2_n64.jsonl
done
echo "exit 0"
