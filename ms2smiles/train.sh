#!/bin/bash
# Full fine-tune of Qwen3.5-0.8B with the SpectrumVisual encoder (spectrum -> SMILES), ms-swift.
# Recipe follows arc26 GridVision (train_encoder_08b_full_0618.sh): full FT, bf16, LR 3e-5, padding-free.
#
# Usage:
#   bash ms2smiles/train.sh                                   # full run, fold 0
#   TRAIN='work/ms2smiles/train_fold0.jsonl#2000' MAX_STEPS=50 OUT=work/ms2smiles/out/smoke bash ms2smiles/train.sh
#   TRAIN and VAL may list several space-separated files.
#   MODEL=<checkpoint dir> continues from a fine-tuned checkpoint (e.g. the reranker from v2); MAX_LENGTH, SAVE_STEPS.
#   MODEL=Qwen/Qwen3.5-2B MODEL_TYPE=casmi/Qwen3.5-2B BS=6 GA=2 trains the 2B model.
#   DTYPE=float32 BF16=true keeps the parameters in fp32 with bf16 autocast (bf16 parameters lose low-LR updates to rounding).
#   LAZY=false tokenises the whole dataset up front (default true since 11-20, user "改边训边分词": rows are tokenised by the
#   dataloader workers, no 20-min start-up pass; RESUME then skips batches in a possibly slightly different order).
#   GC=false turns gradient checkpointing off; EXTRA='--torch_compile true ...' appends further swift arguments.
#   RESUME=<checkpoint dir> resumes an interrupted run from its weights (checkpoints hold no optimizer state): the
#   batches already trained are skipped, the optimizer and LR schedule start fresh.
#   (11-22 user "是否可以中断续训？没有的话，加一下") FULL resume: SAVE_ONLY_MODEL=false saves optimizer / scheduler / RNG / step in every checkpoint
#   (~10 GB each for 0.8B fp32), then RESUME=<checkpoint> RESUME_ONLY_MODEL=false continues exactly where it stopped (same LR schedule).
set -e
cd "$(dirname "$0")/.."
source /home/ri/Dev/arc26/.venv/bin/activate
# ms-swift caches the tokenised dataset under MODELSCOPE_CACHE (not HF_DATASETS_CACHE): keep it on the HDD, the root SSD is full
export MODELSCOPE_CACHE="${MODELSCOPE_CACHE:-/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles/modelscope_cache}"

FOLD="${FOLD:-0}"
TRAIN="${TRAIN:-work/ms2smiles/train_fold${FOLD}.jsonl}"
VAL="${VAL:-work/ms2smiles/val_fold${FOLD}_v3_500.jsonl}"   # canon_mix.py val: the four training modes (older val sets are all canonical + formula)
EPOCHS="${EPOCHS:-2}"
LR="${LR:-3e-5}"
BS="${BS:-16}"
MAX_STEPS="${MAX_STEPS:--1}"
MODEL="${MODEL:-Qwen/Qwen3.5-0.8B}"
MODEL_TYPE="${MODEL_TYPE:-casmi/Qwen3.5-0.8B}"  # casmi/Qwen3.5-2B with MODEL=Qwen/Qwen3.5-2B
GA="${GA:-1}"  # gradient accumulation: BS=6 GA=2 keeps the effective batch of 12 for the 2B model
MAX_LENGTH="${MAX_LENGTH:-768}"
SAVE_STEPS="${SAVE_STEPS:-2000}"
EVAL_STEPS="${EVAL_STEPS:-$SAVE_STEPS}"
# checkpoints go to the HDD: the root SSD is nearly full (full-FT checkpoints are ~1.7 GB each)
OUT="${OUT:-/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles/out/q08b_fold${FOLD}}"

CUDA_VISIBLE_DEVICES=0 \
swift sft \
    --external_plugins ms2smiles/model_spec.py \
    --model_type "$MODEL_TYPE" \
    --template casmi_spec \
    --model "$MODEL" \
    --use_hf true \
    --tuner_type full \
    --torch_dtype "${DTYPE:-bfloat16}" \
    ${BF16:+--bf16 "$BF16" --fp16 false} \
    --enable_thinking false \
    --num_train_epochs "$EPOCHS" \
    --max_steps "$MAX_STEPS" \
    --per_device_train_batch_size "$BS" \
    --per_device_eval_batch_size "$BS" \
    --learning_rate "$LR" \
    --warmup_ratio ${WARMUP:-0.03} \
    --gradient_checkpointing "${GC:-true}" \
    --gradient_accumulation_steps "$GA" \
    --dataset $TRAIN \
    --val_dataset $VAL \
    --split_dataset_ratio 0.0 \
    --dataset_shuffle true \
    --save_steps "$SAVE_STEPS" \
    --eval_steps "$EVAL_STEPS" \
    --save_total_limit 2 \
    --save_only_model "${SAVE_ONLY_MODEL:-true}" \
    --logging_steps 20 \
    --max_length "$MAX_LENGTH" \
    --output_dir "$OUT" \
    --dataloader_num_workers 4 \
    --dataset_num_proc 8 \
    --padding_free true \
    --lazy_tokenize "${LAZY:-true}" \
    --attn_impl flash_attention_2 \
    $EXTRA \
    ${RESUME:+--resume_from_checkpoint "$RESUME" --resume_only_model "${RESUME_ONLY_MODEL:-true}"}
