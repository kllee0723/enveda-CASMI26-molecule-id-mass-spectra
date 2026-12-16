#!/bin/bash
# v5 = v4 checkpoint trained 1 more epoch on the v3 set (677k: v2 rows + 150k ICEBERG-simulated COCONUT rows) + the
# 1.49M raw PubChem-NP simulation (sim2: 6 [M+H]+ CEs, [M+Na]+ for 30%), turned into enveda-like rows by
# build_sim_rows.py. Waits for the simulation (resuming crashed workers up to 3 times), builds the rows, trains,
# copies the last checkpoint and scores fold-0 n=64 next to v4.
set -e
cd "$(dirname "$0")/.."
H=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/pubchem_np
B=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles
PY=/home/ri/Dev/arc26/.venv/bin/python
export MODELSCOPE_CACHE=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/modelscope_cache
# the root SSD is nearly full: dataset caches and temp files go to the HDD
export HF_DATASETS_CACHE=$B/hf_datasets_cache TMPDIR=$B/tmp
mkdir -p $HF_DATASETS_CACHE $TMPDIR

N_SRC=$(wc -l < $H/pubchem_np_sim2_src.jsonl)
# the .pos files have no trailing newline, so let awk read them one by one (cat would join the numbers)
done_pos() { awk '{s += $1} END {print s}' $H/sim2/shard_*.pos; }
for attempt in 1 2 3; do
  while pgrep -f "sim_iceberg.py --raw" > /dev/null; do sleep 120; done
  [ "$(done_pos)" -ge "$N_SRC" ] && break
  echo "$(date) simulation incomplete ($(done_pos)/$N_SRC), resuming (attempt $attempt)"
  bash $H/sim2/run.sh
done
[ "$(done_pos)" -ge "$N_SRC" ] || { echo "simulation still incomplete: $(done_pos)/$N_SRC"; exit 1; }
echo "$(date) simulation done: $(done_pos) structures"

SIM2=$H/sim2_rows.jsonl
/home/ri/Dev/CASMI/.venv/bin/python ms2smiles/build_sim_rows.py --src_dir $H/sim2 --out $SIM2 --workers 16
echo "$(date) rows built: $(wc -l < $SIM2)"

TRAIN="work/ms2smiles/train_fold0_v2.jsonl work/ms2smiles/train_fold0_v2b.jsonl $B/sim_coconut/aux_coconut_sim.jsonl $SIM2" \
VAL='work/ms2smiles/val_fold0_v2.jsonl#500' EPOCHS=1 LR=3e-5 BS=12 MAX_LENGTH=768 SAVE_STEPS=4000 \
MODEL=$B/eval_ckpts/v4_final OUT=$B/out/q08b_v5_fold0 bash ms2smiles/train.sh > $B/train_q08b_v5_fold0.log 2>&1
echo "$(date) training done"

# the latest checkpoint by step number (the HDD path itself contains dashes, so sort on the last field only)
SRC=$(ls -d $B/out/q08b_v5_fold0/v*/checkpoint-* | awk -F- '{print $NF, $0}' | sort -n | tail -1 | cut -d' ' -f2)
CK=$B/eval_ckpts/v5_final
rm -rf $CK && cp -r "$SRC" $CK
echo "evaluating $SRC (copied to $CK)"
$PY ms2smiles/generate.py --ckpt $CK --data work/ms2smiles/val_eval_predf_fold0_v2.jsonl --n 64 --batch 4 \
    > $B/gen_v5_n64.log 2>&1
for v in v4_final v5_final; do
  echo "=== $v"
  /home/ri/Dev/CASMI/.venv/bin/python ms2smiles/score.py $B/eval_ckpts/$v/gen_val_eval_predf_fold0_v2_n64.jsonl
  /home/ri/Dev/CASMI/.venv/bin/python ms2smiles/rerank.py $B/eval_ckpts/$v/gen_val_eval_predf_fold0_v2_n64.jsonl \
      work/ms2smiles/val_eval_predf_fold0_v2.jsonl --w_fp 10 2>&1 | tail -15
done
echo "exit 0"
