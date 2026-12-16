#!/bin/bash
# Paired fold-0 comparison of the rebuilt mix2 (checkpoint-129000) against the original mix2 (Kaggle copy).
# Same commands as the original chain (eval_ff.py + canon_mix.py eval, instr_v3 fold-0), then paired_mrr.py for the
# delta and its bootstrap 95 % CI. Acceptance (REPRO_PLAN §2.1): CI lower bound >= -0.02.
#
#   GO=1 bash ms2smiles/repro/eval_mix2_pair.sh        # without GO=1 it only prints the commands
#
# GPU: both evaluations are sequential, about 30-40 min each.
set -u
B=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles
R=$B/repro_e2e
PY=/home/ri/Dev/CASMI/.venv/bin/python
W=work/ms2smiles
export EVAL_VDIR=/home/ri/Dev/CASMI/$W/instr_v3
LOG=$R/mix2_eval/mrr.log
GO=${GO:-0}

run() { echo "+ $1"; [ "$GO" = 1 ] && eval "$1"; }

NEW=$(ls -d $R/out_mix2/v*/checkpoint-129000 2>/dev/null | head -1)
if [ -z "$NEW" ]; then
  echo "checkpoint-129000 is not there yet: $R/out_mix2/v*/checkpoint-129000"
  [ "$GO" = 1 ] && exit 1
  NEW='$R/out_mix2/v*/checkpoint-129000'
fi
ORIG=$R/kaggle_mix2

run "mkdir -p $R/mix2_eval"
# keep checkpoint-129000 out of save_total_limit's reach before anything else
run "[ -d $R/mix2_eval/checkpoint-129000 ] || cp -al $NEW $R/mix2_eval/checkpoint-129000"

for pair in "orig_mix2:$ORIG" "rebuilt_mix2:$R/mix2_eval/checkpoint-129000"; do
  tag=${pair%%:*}; ck=${pair#*:}
  run "$PY /home/ri/Dev/CASMI/ms2smiles/eval_ff.py --ckpt $ck --tag '$tag plain' --log $LOG \
      --out_dir $R/mix2_eval/$tag --gpu_mem 0.85 --no_nof >> $R/mix2_eval/eval.log 2>&1"
  run "$PY /home/ri/Dev/CASMI/ms2smiles/canon_mix.py eval --ckpt $ck --out_dir $R/mix2_eval/$tag --tag '$tag' \
      --log $LOG --gpu_mem 0.85 >> $R/mix2_eval/eval.log 2>&1"
done

run "cd /home/ri/Dev/CASMI && $PY ms2smiles/repro/paired_mrr.py --a $R/mix2_eval/orig_mix2 \
    --b $R/mix2_eval/rebuilt_mix2 --log $LOG | tee -a $R/mix2_eval/eval.log"
run "tail -8 $LOG"
[ "$GO" = 1 ] || echo "(dry run: nothing executed; set GO=1 to run)"
