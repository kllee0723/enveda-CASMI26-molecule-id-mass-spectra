#!/bin/bash
# chain3 (11-11): the e2e part of chain2 (which stops after the FPNet arms because its row step failed): waits for chain2 to end and for rows2.sh, then trains and evaluates as chain2.sh f).
set -o pipefail
B=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi; H=$B/ms2smiles; P=$H/magma_smoke/prod_e6; O=$H/v13g_mix3; X=$H/v13g_mix2; cd /home/ri/Dev/CASMI; PY=.venv/bin/python; R=work/ms2smiles
export HF_DATASETS_CACHE=$H/hf_datasets_cache TMPDIR=$H/tmp
stamp() { echo "$(TZ=Asia/Tokyo date '+%m-%d %H:%M:%S') $*"; }
while pgrep -f "bash $P/chain2.sh" > /dev/null; do sleep 30; done
until grep -q "e2e rows done\|FAILED" $O/rows2.log; do sleep 30; done
[ -s $O/train.jsonl ] && grep -q "e2e rows done" $O/rows2.log || { stamp "no train.jsonl"; exit 1; }
stamp "e2e train: $(wc -l < $O/train.jsonl) rows"
MODEL=$X/out/v1-20261109-002804/checkpoint-129000 TRAIN=$O/train.jsonl VAL=$R/instr_v3/val_fold0_v3_500.jsonl EPOCHS=1 LR=1e-5 BS=24 GC=false SAVE_STEPS=20000 EVAL_STEPS=10000 \
  OUT=$O/out DTYPE=float32 BF16=true bash ms2smiles/train.sh > $O/train.log 2>&1 || { stamp "e2e train failed"; exit 1; }
d=$(ls -d $O/out/v*/checkpoint-* | sort -V | tail -1); stamp "final eval $d"; export EVAL_VDIR=/home/ri/Dev/CASMI/$R/instr_v3
$PY ms2smiles/eval_ff.py --ckpt $d --tag "mix3 final plain" --log $O/mrr.log --out_dir $d/ff_eval --gpu_mem 0.85 --no_nof > $O/eval.log 2>&1
$PY ms2smiles/canon_mix.py eval --ckpt $d --out_dir $d/ff_eval --tag "mix3 final" --log $O/mrr.log --gpu_mem 0.85 >> $O/eval.log 2>&1
stamp "$(tail -1 $O/mrr.log | cut -c1-400)"; stamp "chain3 all done"
