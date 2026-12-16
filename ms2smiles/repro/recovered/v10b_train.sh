#!/bin/bash
# v10b: v10 at LR 5e-6 (LR 1e-5 took eval v3 mixed from 0.155-0.159 to 0.1177 at step 20000): v9 final on re-drawn data: real rows seeds 2, 3 (v2c, v2d), sims seed 2, new-spec COCONUT, formula-first, 50:50 canonical/random,
# small_vocab2, fp32 parameters + bf16 autocast, 1 epoch, LR 1e-5, BS 24; evals on eval set v3. Checkpoints every 20000 steps are linked to eval_ckpts and evaluated on fold 0
# (plain 64, canonical 32, mixed 32+32) in parallel at gpu_mem 0.3; the last checkpoint after training at 0.85.
cd /home/ri/Dev/CASMI
B=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles
export HF_DATASETS_CACHE=$B/hf_datasets_cache TMPDIR=$B/tmp
OUT=$B/out/q08b_v10b; LOG=$B/v10b_mrr.log
evaluate() {  # <dir> <tag> <gpu_mem>
  .venv/bin/python ms2smiles/eval_ff.py --ckpt $1 --tag "$2 plain" --log $LOG --out_dir $1/ff_eval --gpu_mem $3 --no_nof > $1.eval.log 2>&1 || echo "eval_ff failed $2"
  .venv/bin/python ms2smiles/canon_mix.py eval --ckpt $1 --out_dir $1/ff_eval --tag "$2" --log $LOG --gpu_mem $3 >> $1.eval.log 2>&1 || echo "canon_mix failed $2"
  echo "$(TZ=Asia/Tokyo date +%T) $(tail -1 $LOG | cut -c1-300)"
}
echo "$(TZ=Asia/Tokyo date +%T) train"
MODEL=$(ls -d $B/out/q08b_v9/v*/checkpoint-88259) TRAIN=$B/train_v10_mix.jsonl VAL=work/ms2smiles/val_fold0_v3_500.jsonl EPOCHS=1 LR=5e-6 BS=24 SAVE_STEPS=20000 EVAL_STEPS=2500 OUT=$OUT DTYPE=float32 BF16=true bash ms2smiles/train.sh > $B/train_q08b_v10b_fold0.log 2>&1 &
TP=$!
done=" "
while kill -0 $TP 2>/dev/null; do
  for d in $(ls -d $OUT/v*/checkpoint-* 2>/dev/null | sort -V); do
    s=${d##*-}; case "$done" in *" $s "*) continue;; esac
    [ -f "$d/trainer_state.json" ] && [ -f "$d/tokenizer.json" ] && [ -f "$d/processor_config.json" ] && [ -f "$d/model.safetensors" ] || continue
    sleep 60; kill -0 $TP 2>/dev/null || break
    K=$B/eval_ckpts/q08b_v10b_$s; mkdir -p $K
    for f in model.safetensors config.json generation_config.json tokenizer.json tokenizer_config.json chat_template.jinja preprocessor_config.json processor_config.json; do ln -f $d/$f $K/$f; done
    done="$done$s "; echo "$(TZ=Asia/Tokyo date +%T) eval step $s"; evaluate $K "v10b step $s" 0.3
  done
  sleep 60
done
wait $TP || { echo "train failed"; tail -3 $B/train_q08b_v10b_fold0.log | cut -c1-300; exit 1; }
d=$(ls -d $OUT/v*/checkpoint-* | sort -V | tail -1); echo "$(TZ=Asia/Tokyo date +%T) final eval $d"; evaluate $d "v10b final $(basename $d)" 0.85
echo "$(TZ=Asia/Tokyo date +%T) all done"
