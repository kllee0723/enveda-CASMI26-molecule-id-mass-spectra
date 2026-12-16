#!/bin/bash
# v13g step 100000 + 1 epoch of GLACIER sims of the npex range T >= 0.5 (sim_cache_npex, first 1,023,484 structures, all adducts),
# rows as test-time training (cache_rows.py), eval v3 + eval v4 truths excluded, no real rows (user request 2026-11-08).
# Formula-first, 50:50 canonical/random, small_vocab2 (inherited), fp32 + bf16 autocast, LR 1e-5, BS 24, gradient checkpointing off.
# Eval v3 as v13g (v13g_mrr.log step 100000: mixed 0.2797, tims 0.2519, np 0.2661, npex 0.5217). npex is the range reference: judge by tims/np.
set -o pipefail
cd /home/ri/Dev/CASMI
B=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles; O=$B/v13g_npex05; PY=.venv/bin/python; LOG=$O/mrr.log
export HF_DATASETS_CACHE=$B/hf_datasets_cache TMPDIR=$B/tmp
stamp() { echo "$(TZ=Asia/Tokyo date '+%m-%d %H:%M:%S') $*"; }
trap 'stamp "FAILED at line $LINENO"' ERR
set -e
stamp "rows"
[ -s $O/rows.jsonl ] || $PY -W ignore ms2smiles/cache_rows.py $B/sim_cache_npex --n 1023484 --workers 6 --out $O/rows.jsonl --exclude_ik14 $O/exclude_ik14.json 2>&1 | tail -2
stamp "formula first + canonical mix"
$PY -W ignore ms2smiles/formula_first_rows.py $O/ff.jsonl $O/rows.jsonl 2>&1 | tail -1
N=$(wc -l < $O/ff.jsonl); stamp "rows $N"
$PY -W ignore ms2smiles/canon_mix.py build --src $O/ff.jsonl --n $N --seed 81 --out $O/train.jsonl 2>&1 | tail -1
stamp "train"
MODEL=$B/eval_ckpts/q08b_v13g_100000 TRAIN=$O/train.jsonl VAL=work/ms2smiles/val_fold0_v3_500.jsonl EPOCHS=1 LR=1e-5 BS=24 GC=false SAVE_STEPS=20000 EVAL_STEPS=10000 \
  OUT=$O/out DTYPE=float32 BF16=true bash ms2smiles/train.sh > $O/train.log 2>&1
d=$(ls -d $O/out/v*/checkpoint-* | sort -V | tail -1); stamp "final eval $d"
$PY ms2smiles/eval_ff.py --ckpt $d --tag "v13g+npex05 final plain" --log $LOG --out_dir $d/ff_eval --gpu_mem 0.85 --no_nof > $O/eval.log 2>&1
$PY ms2smiles/canon_mix.py eval --ckpt $d --out_dir $d/ff_eval --tag "v13g+npex05 final" --log $LOG --gpu_mem 0.85 >> $O/eval.log 2>&1
stamp "$(tail -1 $LOG | cut -c1-300)"
stamp "all done"
