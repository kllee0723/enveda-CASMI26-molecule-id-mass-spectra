#!/bin/bash
# v5_final + 1 epoch of the v5 mix where prompts without a formula answer '<formula>\n<SMILES>' (formula_first_rows.py),
# LR 1e-5; every 12000 steps the new checkpoint is copied out and checked on fold 0 (eval_ff.py: MRR n64 + F2,
# written-formula vs SMILES-vote accuracy on no-formula prompts) while training goes on (vLLM at 0.25 of the GPU).
# Copies are kept for every 48000 steps and the last one only.
cd /home/ri/Dev/CASMI
B=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles
E=$B/ff_eval
export MODELSCOPE_CACHE=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/modelscope_cache
export HF_DATASETS_CACHE=$B/hf_datasets_cache TMPDIR=$B/tmp
TAG=q08b_v5ff_fold0
while pgrep -f "eval_ff.py --ckpt .*v5_final" > /dev/null; do sleep 20; done   # baseline first
echo "$(date +%T) training starts"
TRAIN="$B/train_v5_ff.jsonl" VAL='work/ms2smiles/val_fold0_v2.jsonl#500' EPOCHS=1 LR=1e-5 BS=12 GA=1 \
MAX_LENGTH=768 SAVE_STEPS=12000 MODEL=$B/eval_ckpts/v5_final MODEL_TYPE=casmi/Qwen3.5-0.8B OUT=$B/out/$TAG \
bash ms2smiles/train.sh > $B/train_$TAG.log 2>&1 &
TP=$!
done_steps=" "
while true; do
  alive=0; kill -0 $TP 2>/dev/null && alive=1
  for d in $(ls -d $B/out/$TAG/v*/checkpoint-* 2>/dev/null); do
    s=${d##*-}
    case "$done_steps" in *" $s "*) continue;; esac
    [ $alive = 1 ] && [ $((s % 12000)) != 0 ] && continue   # the final checkpoint once training has ended
    sleep 60   # let the save finish
    C=$B/eval_ckpts/${TAG}_$((s / 1000))k
    rm -rf "${C:?}" && cp -r "$d" "$C" && rm -f "${C:?}"/optimizer.pt "${C:?}"/rng_state*.pth "${C:?}"/scheduler.pt
    echo "$(date +%T) eval step $s"
    .venv/bin/python ms2smiles/eval_ff.py --ckpt "$C" --tag "step $s" --log $E/mrr.log --out_dir $E/step_$s --gpu_mem 0.25 \
        > $E/step_$s.log 2>&1 || echo "eval failed at $s"
    tail -1 $E/step_$s.log
    if [ $alive = 1 ] && [ $((s % 48000)) != 0 ]; then rm -rf "${C:?}"; fi
    done_steps="$done_steps$s "
  done
  [ $alive = 0 ] && break
  sleep 120
done
echo "$(date +%T) all done"
