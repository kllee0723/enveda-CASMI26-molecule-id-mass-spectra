#!/bin/bash
# fp32 parameters + bf16 autocast (bf16 parameters lose low-LR updates), small vocabulary 2 (871 ids), same data and LR as
# v7canon (170k rows dual-mode, LR 1e-5, BS 12), from v7 final converted. Fold-0: eval_ff (plain 64) + canon_mix eval.
set -e
cd /home/ri/Dev/CASMI
B=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles
OUT=$B/out/q08b_v7fp32
echo "$(TZ=Asia/Tokyo date +%T) train"
MODEL=$B/small_vocab2/q08b_v7ff_sv2 TRAIN=$B/train_v7_canonmix.jsonl VAL='work/ms2smiles/val_fold0_v2.jsonl#500' EPOCHS=1 LR=1e-5 BS=12 \
  SAVE_STEPS=5000 OUT=$OUT DTYPE=float32 BF16=true bash ms2smiles/train.sh > $B/train_q08b_v7fp32_fold0.log 2>&1
CK=$(ls -d $OUT/v*/checkpoint-* | sort -V | tail -1)
echo "$(TZ=Asia/Tokyo date +%T) eval $CK"
.venv/bin/python ms2smiles/eval_ff.py --ckpt $CK --tag "v7fp32 $(basename $CK) plain" --log $B/v7fp32_mrr.log --out_dir $CK/ff_eval --gpu_mem 0.85
.venv/bin/python ms2smiles/canon_mix.py eval --ckpt $CK --out_dir $CK/ff_eval --tag "v7fp32 $(basename $CK)" --log $B/v7fp32_mrr.log
echo "$(TZ=Asia/Tokyo date +%T) all done"
