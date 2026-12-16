#!/bin/bash
# (11-23 user "production版训完后，接训0.8b的干净版") clean 0.8B e2e on ALL OLD simulations (e2e_oldsim_v1/train.jsonl: 5,428,197 rows,
# rule 15 OK: A/B 0, exclude_ab_v1 0, C kept) from the Qwen3.5-0.8B small-vocab base (e2e_clean_v1/base_sv2), recipe as the clean draft (11-22):
# LR 3e-5, 2 epochs, BS 24, fp32 weights + bf16 autocast, GC on, full checkpoints (resume) every 10k steps, eval loss on eval v4 A/B (val_ab_v1_500).
# 1 small_vocab2 verify on the new rows now (CPU 14-23); 2 wait for the FPNet production run (rank_prod.out "all done"); 3 train (cores 0-7).
# Re-running resumes from the newest checkpoint with the full state (resume tested 11-22: identical losses).
set -o pipefail; cd /home/ri/Dev/CASMI
B=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles; O=$B/e2e_oldsim_v1; BASE=$B/e2e_clean_v1/base_sv2; AP="env CUDA_VISIBLE_DEVICES= /home/ri/Dev/arc26/.venv/bin/python"
QW=$(ls -d ~/.cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots/* | head -1); VAL=work/ms2smiles/val_ab/val_ab_v1_500_instr.jsonl
F=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/fpnet_oldsim_b
stamp() { echo "$(TZ=Asia/Tokyo date '+%m-%d %H:%M:%S') $*"; }
trap 'stamp "FAILED at line $LINENO"' ERR; set -e
[ -f $BASE/model.safetensors ] || { stamp "base missing: $BASE"; exit 1; }
if [ ! -f $O/vocab_verify.ok ]; then
  stamp "1 small_vocab2 verify"; SMALL_VOCAB_OUT=$B/small_vocab2 SMALL_VOCAB_TOK=$QW taskset -c 14-23 $AP ms2smiles/small_vocab.py verify --workers 8 --data $O/train.jsonl 2>&1 | tail -3 | tee $O/vocab_verify.txt
  touch $O/vocab_verify.ok
fi
stamp "2 wait for the FPNet production run"
until grep -q "all done\|FAILED" $F/rank_prod.out 2>/dev/null; do sleep 120; done
grep -q "all done" $F/rank_prod.out || stamp "note: FPNet production did not finish cleanly (GPU free anyway)"
LAST=$( (ls -d $O/out/v*/checkpoint-* 2>/dev/null || true) | awk -F'checkpoint-' '{print $NF" "$0}' | sort -n | tail -1 | cut -d' ' -f2)
if [ -n "$LAST" ]; then stamp "3 training: RESUME from $LAST"; RES="RESUME=$LAST RESUME_ONLY_MODEL=false"; else stamp "3 training (2 epochs) from the Qwen small-vocab base"; RES=""; fi
env $RES MODEL=$BASE TRAIN=$O/train.jsonl VAL=$VAL EPOCHS=2 LR=3e-5 BS=24 GC=true SAVE_STEPS=10000 EVAL_STEPS=10000 SAVE_ONLY_MODEL=false \
  OUT=$O/out DTYPE=float32 BF16=true taskset -c 0-7 bash ms2smiles/train.sh >> $O/train.log 2>&1
stamp "all done"
