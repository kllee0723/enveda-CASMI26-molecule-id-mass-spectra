#!/bin/bash
# v7 + dual-mode spelling (canon_mix.py): 170k rows of train_v7_ff (1/4 epoch), half canonical prompt + canonical answer,
# half plain prompt + random spelling; from v7 final, LR 1e-5, BS 12 (v7 recipe). Then fold-0: eval_ff (plain 64,
# comparable with v7 0.1735) and canon_mix eval (plain 32 + canonical 32).
set -e
cd /home/ri/Dev/CASMI
B=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles
D=$B/train_v7_canonmix.jsonl
OUT=$B/out/q08b_v7canon
echo "$(TZ=Asia/Tokyo date +%T) build"
[ -f $D ] || .venv/bin/python ms2smiles/canon_mix.py build --src $B/train_v7_ff.jsonl --n 170000 --out $D
echo "$(TZ=Asia/Tokyo date +%T) train"
MODEL=$B/eval_ckpts/q08b_v7ff_fold0_56397 TRAIN=$D VAL='work/ms2smiles/val_fold0_v2.jsonl#500' EPOCHS=1 LR=1e-5 BS=12 \
  SAVE_STEPS=5000 OUT=$OUT bash ms2smiles/train.sh > $B/train_q08b_v7canon_fold0.log 2>&1
CK=$(ls -d $OUT/v*/checkpoint-* | sort -V | tail -1)
echo "$(TZ=Asia/Tokyo date +%T) eval $CK"
.venv/bin/python ms2smiles/eval_ff.py --ckpt $CK --tag "v7canon $(basename $CK) plain" --log $B/v7canon_mrr.log --out_dir $CK/ff_eval --gpu_mem 0.85
.venv/bin/python ms2smiles/canon_mix.py eval --ckpt $CK --out_dir $CK/ff_eval --tag "v7canon $(basename $CK)" --log $B/v7canon_mrr.log
echo "$(TZ=Asia/Tokyo date +%T) all done"
