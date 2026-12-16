#!/bin/bash
# cont2prod rebuild, kit section 3-5 (data checked in step34_35.log; small_vocab verify: same 2/3 "differently" ratio as cont2's own val file -> tool artefact, data OK)
set -e
cd /home/ri/Dev/CASMI
echo "$(date '+%m-%d %H:%M:%S') 3-5 train"
MODEL=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/team_yamada/cont2_prod_20261130/cont2_kaggle_dataset TRAIN=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/cont2prod_own/train_prod.jsonl VAL=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/team_yamada/cont2_prod_20261130/val/val_ab_v1_500_instr.jsonl \
EPOCHS=1 LR=1e-5 WARMUP=0.01 BS=24 GC=true DTYPE=float32 BF16=true \
SAVE_STEPS=20000 EVAL_STEPS=10000 OUT=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/cont2prod_own/out_cont2prod bash ms2smiles/train.sh
echo "$(date '+%m-%d %H:%M:%S') 3-5 DONE"
