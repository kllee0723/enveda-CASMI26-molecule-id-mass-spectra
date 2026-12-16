#!/bin/bash
# (12-11 user "数据造完，自动开训") mix4 PRODUCTION training: waits for data.sh READY (checks.ok), then continues from mix4 checkpoint-78556
# with mix4's own settings (v13g_mix4 train.log): LR 1e-5, warmup 3 %, 1 epoch, BS 24, max_length 768, GC false, fp32 + bf16, old encoder.
# Val = val_a400_instr (mix4 format; A is IN production training -> loss is a convergence monitor only). Save/eval every 10k (resumable). P-cores 0-7.
set -o pipefail; cd /home/ri/Dev/CASMI; B=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles; O=$B/v13g_mix4prod
OUT=$O/out; START=$B/v13g_mix4/out/v0-20261113-033303/checkpoint-78556; VAL=/home/ri/Dev/CASMI/work/ms2smiles/val_ab/val_a400_instr.jsonl
stamp() { echo "$(TZ=Asia/Tokyo date '+%m-%d %H:%M:%S') $*"; }
until [ -f $O/checks.ok ]; do
  grep -qE "FAILED|STOP" logs/e2e_mix4prod/data.out && { stamp "STOP: data build failed"; exit 1; }
  kill -0 $(cat logs/e2e_mix4prod/data.pid) 2>/dev/null || [ -f $O/checks.ok ] || { stamp "STOP: data.sh exited without checks.ok"; exit 1; }
  sleep 60; done
[ -s $START/model.safetensors ] || { stamp "STOP: no $START"; exit 1; }
while kill -0 778420 2>/dev/null; do sleep 60; done   # GPU floor run (gl_cos) must be finished
a=$(df --output=avail -BG $B | tail -1 | tr -dc 0-9); [ "$a" -ge 30 ] || { stamp "STOP: only ${a} GB free"; exit 1; }
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1); [ "$used" -lt 4000 ] || { stamp "STOP: GPU busy (${used} MiB)"; exit 1; }
stamp "training from $START on $(wc -l < $O/train.jsonl) rows (HDD free ${a} GB)"; mkdir -p $OUT
LAST=$( (ls -d $OUT/v*/checkpoint-* 2>/dev/null || true) | awk -F'checkpoint-' '{print $NF" "$0}' | sort -n | tail -1 | cut -d' ' -f2)
if [ -n "$LAST" ]; then RES="RESUME=$LAST RESUME_ONLY_MODEL=false"; stamp "resume $LAST"; else RES=""; fi
env $RES MODEL=$START TRAIN=$O/train.jsonl VAL=$VAL EPOCHS=1 LR=1e-5 WARMUP=0.03 BS=24 MAX_LENGTH=768 GC=false SAVE_STEPS=10000 EVAL_STEPS=10000 SAVE_ONLY_MODEL=false \
  OUT=$OUT DTYPE=float32 BF16=true taskset -c 0-7 bash ms2smiles/train.sh >> $O/train.log 2>&1 || { stamp "FAILED training"; exit 1; }
stamp "all done"
