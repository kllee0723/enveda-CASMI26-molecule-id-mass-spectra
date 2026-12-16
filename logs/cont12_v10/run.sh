#!/bin/bash
# (11-20 user "从v7起，开训") v10 = v7 final (cont12_v7 checkpoint-128954) + 1 epoch on sft_e2e/v10/train_all.jsonl (build.sh: v9 rows + 711,616
# npex-neighbour rows, nearest to npex, not in v9). LR 5e-6 / BS 24 / fp32 + bf16 / DreaMS / val_400 as v9; GC off + save/eval every 5000 as v9e2
# (speed); default seed as v9. 40-step smoke first.
cd /home/ri/Dev/CASMI; stamp() { echo "$(TZ=Asia/Tokyo date '+%m-%d %H:%M:%S') $1"; }
B=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles; S=$B/sft_e2e; O=$S/v10; E=$S/evalA_rebuild/ce_instr
CKPT=$S/cont12_v7/out/v0-20261115-232310/checkpoint-128954
until [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c .)" -eq 0 ]; do sleep 60; done; stamp "GPU free | data $(wc -l < $O/train_all.jsonl) rows"
export HF_DATASETS_CACHE=$B/hf_datasets_cache TMPDIR=$B/tmp CASMI_ENCODER=dreams CASMI_DREAMS_SQUARE=1
stamp "smoke (40 steps, GC off)"
GC=false MODEL=$CKPT TRAIN=$O/train_all.jsonl VAL=$E/val_400.jsonl EPOCHS=1 LR=5e-6 BS=24 MAX_LENGTH=2048 SAVE_STEPS=20 EVAL_STEPS=20 MAX_STEPS=40 OUT=$O/smoke DTYPE=float32 BF16=true \
  bash ms2smiles/train.sh > $O/smoke.train.log 2>&1 || { stamp "smoke FAILED"; tail -20 $O/smoke.train.log; exit 1; }
stamp "smoke ok ($(grep -o "memory(GiB)': '[0-9.]*" $O/smoke.train.log | tail -1)) -> train"
GC=false MODEL=$CKPT TRAIN=$O/train_all.jsonl VAL=$E/val_400.jsonl EPOCHS=1 LR=5e-6 BS=24 MAX_LENGTH=2048 SAVE_STEPS=5000 EVAL_STEPS=5000 MAX_STEPS=-1 OUT=$O/out DTYPE=float32 BF16=true \
  bash ms2smiles/train.sh > $O/out.train.log 2>&1 || { stamp "train FAILED"; tail -20 $O/out.train.log; exit 1; }
stamp "v10 done"
