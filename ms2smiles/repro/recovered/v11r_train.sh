#!/bin/bash
# v11r: v10b final + 1 epoch of real spectra only: every structure outside fold 0 re-drawn (build_data seed 4, tag v2e), formula-first, 50:50 canonical/random,
# small_vocab2 (inherited), fp32 parameters + bf16 autocast, LR 5e-6, BS 24. Eval on eval set v3 at the end (plain 64, canonical 32, mixed 32+32).
cd /home/ri/Dev/CASMI
B=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles; D=$B/v11r_data; mkdir -p $D
export HF_DATASETS_CACHE=$B/hf_datasets_cache TMPDIR=$B/tmp
OUT=$B/out/q08b_v11r; LOG=$B/v11r_mrr.log; PY=.venv/bin/python
echo "$(TZ=Asia/Tokyo date +%T) real rows"
$PY ms2smiles/build_data.py --fold 0 --atom_counts --tag v2e --seed 4 --train_only 2>&1 | tail -1
[ -s work/ms2smiles/train_fold0_v2e.jsonl ] || { echo "data failed: real"; exit 1; }
$PY ms2smiles/formula_first_rows.py $D/all_ff.jsonl work/ms2smiles/train_fold0_v2e.jsonl 2>&1 | tail -1 || { echo "data failed: ff"; exit 1; }
N=$(wc -l < $D/all_ff.jsonl); echo "rows $N"
$PY ms2smiles/canon_mix.py build --src $D/all_ff.jsonl --n $N --seed 41 --out $B/train_v11r_mix.jsonl 2>&1 | tail -1 || { echo "data failed: mix"; exit 1; }
echo "$(TZ=Asia/Tokyo date +%T) train"
MODEL=$(ls -d $B/out/q08b_v10b/v*/checkpoint-84687) TRAIN=$B/train_v11r_mix.jsonl VAL=work/ms2smiles/val_fold0_v3_500.jsonl EPOCHS=1 LR=5e-6 BS=24 SAVE_STEPS=100000 EVAL_STEPS=1000 OUT=$OUT DTYPE=float32 BF16=true bash ms2smiles/train.sh > $B/train_q08b_v11r_fold0.log 2>&1 || { echo "train failed"; tail -3 $B/train_q08b_v11r_fold0.log | cut -c1-300; exit 1; }
d=$(ls -d $OUT/v*/checkpoint-* | sort -V | tail -1); echo "$(TZ=Asia/Tokyo date +%T) final eval $d"
$PY ms2smiles/eval_ff.py --ckpt $d --tag "v11r final plain" --log $LOG --out_dir $d/ff_eval --gpu_mem 0.85 --no_nof > $d.eval.log 2>&1 || echo "eval_ff failed"
$PY ms2smiles/canon_mix.py eval --ckpt $d --out_dir $d/ff_eval --tag "v11r final" --log $LOG --gpu_mem 0.85 >> $d.eval.log 2>&1 || echo "canon_mix failed"
echo "$(TZ=Asia/Tokyo date +%T) $(tail -1 $LOG | cut -c1-300)"
echo "$(TZ=Asia/Tokyo date +%T) all done"
