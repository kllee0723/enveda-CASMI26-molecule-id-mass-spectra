#!/bin/bash
# v6: the formula-first checkpoint at 60k (eval_ckpts/q08b_v5ff_fold0_60k) + 1 epoch of train_v6_ff.jsonl (real rows +
# sim2 / sim1raw rows built with build_sim_rows.py --policy --tims_ces + aux_coconut_sim; formula_first_rows.py), LR 1e-5.
# Checkpoints every 5000 steps; each one is copied out (weights only, all kept) as soon as it appears, and every 15000
# steps and at the end the copy is checked on fold 0 with eval_ff.py in the background, so copying never waits for it.
cd /home/ri/Dev/CASMI
B=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles
E=$B/ff6_eval
export MODELSCOPE_CACHE=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/modelscope_cache
export HF_DATASETS_CACHE=$B/hf_datasets_cache TMPDIR=$B/tmp
TAG=q08b_v6ff60_fold0
echo "$(date +%T) training starts"
TRAIN="$B/train_v6_ff.jsonl" VAL='work/ms2smiles/val_fold0_v2.jsonl#500' EPOCHS=1 LR=1e-5 BS=12 GA=1 \
MAX_LENGTH=768 SAVE_STEPS=5000 MODEL=$B/eval_ckpts/q08b_v5ff_fold0_60k MODEL_TYPE=casmi/Qwen3.5-0.8B OUT=$B/out/$TAG \
bash ms2smiles/train.sh > $B/train_$TAG.log 2>&1 &
TP=$!
evaluate() {   # <checkpoint copy> <step>
  echo "$(date +%T) eval step $2"
  .venv/bin/python ms2smiles/eval_ff.py --ckpt "$1" --tag "step $2" --log $E/mrr.log --out_dir $E/step_$2 --gpu_mem 0.25 \
      > $E/step_$2.log 2>&1 || echo "eval failed at $2"
  tail -1 $E/step_$2.log
}
done_steps=" "
while true; do
  alive=0; kill -0 $TP 2>/dev/null && alive=1
  for d in $(ls -d $B/out/$TAG/v*/checkpoint-* 2>/dev/null); do
    s=${d##*-}
    case "$done_steps" in *" $s "*) continue;; esac
    [ -f "$d/model.safetensors" ] || continue
    sleep 60   # let the save finish
    C=$B/eval_ckpts/${TAG}_${s}
    rm -rf "${C:?}" && cp -r "$d" "$C" && rm -f "${C:?}"/optimizer.pt "${C:?}"/rng_state*.pth "${C:?}"/scheduler.pt
    echo "$(date +%T) kept step $s -> $C"
    if [ $((s % 15000)) = 0 ] || [ $alive = 0 ]; then evaluate "$C" "$s" & fi
    done_steps="$done_steps$s "
  done
  [ $alive = 0 ] && break
  sleep 120
done
wait
echo "$(date +%T) all done"
