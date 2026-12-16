#!/bin/bash
# (11-23 user "现有数据先训1epoch，同时追加抽取真实谱，下一个epoch时增加") clean 0.8B e2e on ALL OLD simulations, two runs:
# run 1 = epoch 1 on e2e_oldsim_v1/train.jsonl (5,428,197 rows, real ~11 %) from the Qwen3.5-0.8B small-vocab base, LR 3e-5 cosine (full schedule);
# run 2 = epoch 2 on train_ep2.jsonl (= train.jsonl + 2 more full real draws v4k / v4l, real_more.sh) from run 1's final checkpoint, LR 1e-5
# (continue-training rule: peak ~1e-5 from a converged checkpoint). Both: BS 24, fp32 + bf16, GC on, full checkpoints every 10k (resume), eval loss on
# eval v4 A/B (val_ab_v1_500), cores 0-7. Starts after the FPNet production run. Re-running resumes each run from its newest checkpoint.
set -o pipefail; cd /home/ri/Dev/CASMI
B=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles; O=$B/e2e_oldsim_v1; BASE=$B/e2e_clean_v1/base_sv2; VAL=work/ms2smiles/val_ab/val_ab_v1_500_instr.jsonl
F=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/fpnet_oldsim_b
stamp() { echo "$(TZ=Asia/Tokyo date '+%m-%d %H:%M:%S') $*"; }; trap 'stamp "FAILED at line $LINENO"' ERR; set -e
last() { (ls -d $1/v*/checkpoint-* 2>/dev/null || true) | awk -F'checkpoint-' '{print $NF" "$0}' | sort -n | tail -1 | cut -d' ' -f2; }
stamp "wait for the FPNet production run"; until grep -q "all done\|FAILED" $F/rank_prod.out 2>/dev/null; do sleep 120; done
if [ ! -f $O/out1/done ]; then
  L=$(last $O/out1); RES=""; [ -n "$L" ] && RES="RESUME=$L RESUME_ONLY_MODEL=false"; stamp "run 1 (epoch 1) ${RES:-from the base}"
  env $RES MODEL=$BASE TRAIN=$O/train.jsonl VAL=$VAL EPOCHS=1 LR=3e-5 BS=24 GC=true SAVE_STEPS=10000 EVAL_STEPS=10000 SAVE_ONLY_MODEL=false \
    OUT=$O/out1 DTYPE=float32 BF16=true taskset -c 0-7 bash ms2smiles/train.sh >> $O/train1.log 2>&1
  touch $O/out1/done
fi
E1=$(last $O/out1); stamp "run 1 final: $E1"
until grep -q "all done\|FAILED" logs/e2e_clean/real_more.out 2>/dev/null; do sleep 120; done
grep -q "all done" logs/e2e_clean/real_more.out || { stamp "extra real draws failed -> stop before run 2"; exit 1; }
L=$(last $O/out2); RES=""; [ -n "$L" ] && RES="RESUME=$L RESUME_ONLY_MODEL=false"; stamp "run 2 (epoch 2, + real draws) ${RES:-from $E1}"
env $RES MODEL=$E1 TRAIN=$O/train_ep2.jsonl VAL=$VAL EPOCHS=1 LR=1e-5 BS=24 GC=true SAVE_STEPS=10000 EVAL_STEPS=10000 SAVE_ONLY_MODEL=false \
  OUT=$O/out2 DTYPE=float32 BF16=true taskset -c 0-7 bash ms2smiles/train.sh >> $O/train2.log 2>&1
stamp "all done"
