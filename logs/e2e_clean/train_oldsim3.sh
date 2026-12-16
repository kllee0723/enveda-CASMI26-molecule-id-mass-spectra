#!/bin/bash
# (11-23 user "第一段50000步保存了吗？从50000直接训第二段？" -> "切") clean 0.8B: run 1 stopped at ~51k steps; run 2 starts from run 1's
# checkpoint-50000 (weights; optimizer fresh) on train_ep2.jsonl (6,915,780 rows = train.jsonl + 6 extra real draws v4k..v4p, real ~30 %), 1 epoch,
# LR peak 2.7e-5 (run 1's current LR, model not converged), warmup 1 %, cosine; BS 24, fp32 + bf16, GC on, full checkpoints every 10k, eval A/B, cores 0-7.
# Re-running resumes from the newest out2 checkpoint (full state).
set -o pipefail; cd /home/ri/Dev/CASMI
B=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles; O=$B/e2e_oldsim_v1; VAL=work/ms2smiles/val_ab/val_ab_v1_500_instr.jsonl
C50=$(ls -d $O/out1/v0-*/checkpoint-50000 | head -1)
stamp() { echo "$(TZ=Asia/Tokyo date '+%m-%d %H:%M:%S') $*"; }; trap 'stamp "FAILED at line $LINENO"' ERR; set -e
[ -f $C50/model.safetensors ] || { stamp "missing $C50"; exit 1; }
L=$( (ls -d $O/out2/v*/checkpoint-* 2>/dev/null || true) | awk -F'checkpoint-' '{print $NF" "$0}' | sort -n | tail -1 | cut -d' ' -f2)
RES=""; [ -n "$L" ] && RES="RESUME=$L RESUME_ONLY_MODEL=false"; stamp "run 2 (train_ep2, from ${RES:-$C50})"
env $RES MODEL=$C50 TRAIN=$O/train_ep2.jsonl VAL=$VAL EPOCHS=1 LR=2.7e-5 WARMUP=0.01 BS=24 GC=true SAVE_STEPS=10000 EVAL_STEPS=10000 SAVE_ONLY_MODEL=false \
  OUT=$O/out2 DTYPE=float32 BF16=true taskset -c 0-7 bash ms2smiles/train.sh >> $O/train2.log 2>&1
stamp "all done"
