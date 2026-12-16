#!/bin/bash
# Overnight chain part 2 (11-11, user: "按这个顺序自动往下走"), after chain1 (production weights + simulation with plan v2 into ms2smiles/sim2):
#  d) FPNet data on the new simulations (fpnet_sim_prep.py -> fpnet_sim2/work), CPU
#  e) FPNet A/B, 40 min each: real spectra only vs real + simulated (fpnet_sim_train.py; same pool, eval on the hold structures = eval v4 A/B/C, real spectra);
#     meanwhile on the E-cores: e2e rows from the new simulations (cache_rows, >500 Da downsampled to the npex share, instrument line GLACIER, formula first, canonical mix; real rows rebuilt with the 10 test adducts only: real_rows.sh, user default of 11-09)
#  f) e2e 0.8B: mix2 final checkpoint + 1 epoch, LR 1e-5, BS 24, GC off, fp32 + bf16 autocast; then the mix2 evals (eval v3 with instrument lines)
set -o pipefail
B=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi; H=$B/ms2smiles; P=$H/magma_smoke/prod_e6; S=$H/sim2; F=$B/fpnet_sim2; O=$H/v13g_mix3; X=$H/v13g_mix2; cd /home/ri/Dev/CASMI
APY=/home/ri/Dev/arc26/.venv/bin/python; PY=.venv/bin/python; R=work/ms2smiles; export HF_DATASETS_CACHE=$H/hf_datasets_cache TMPDIR=$H/tmp
stamp() { echo "$(TZ=Asia/Tokyo date '+%m-%d %H:%M:%S') $*"; }
grep -q "chain1 all done" $P/chain1b.log || { stamp "chain1 not complete"; exit 1; }
NN=$(wc -l < $S/npex/plan_sorted.jsonl); NC=$(wc -l < $S/coconut/plan_sorted.jsonl)
stamp "FPNet data"; taskset -c 8-23 nice -n 19 $APY -W ignore ms2smiles/fpnet_sim_prep.py $F $B/fpnet_cmp/v3/code $S/npex $S/coconut > $F/prep.log 2>&1 || { stamp "FPNet data failed"; exit 1; }
stamp "$(grep -v 'sim structs\|^rg ' $F/prep.log | tail -n 2 | cut -c1-300)"
( set -e
  stamp "e2e rows"
  taskset -c 14-23 $PY -W ignore ms2smiles/cache_rows.py $S/npex --n $NN --workers 6 --out $O/npex_rows.jsonl --exclude_ik14 $X/exclude_ik14.json 2>&1 | tail -1
  taskset -c 14-23 $PY -W ignore ms2smiles/cache_rows.py $S/coconut --n $NC --workers 6 --out $O/coconut_rows.jsonl --exclude_ik14 $X/exclude_ik14.json 2>&1 | tail -1
  $PY $O/heavy_cut.py $O/npex_rows.jsonl $O/npex_cut.jsonl 1; $PY $O/heavy_cut.py $O/coconut_rows.jsonl $O/coconut_cut.jsonl 2
  $PY ms2smiles/add_instr.py --src $O/npex_cut.jsonl --out $O/npex_i.jsonl --fixed GLACIER | tail -1; $PY ms2smiles/add_instr.py --src $O/coconut_cut.jsonl --out $O/coconut_i.jsonl --fixed GLACIER | tail -1
  taskset -c 14-23 $PY -W ignore ms2smiles/formula_first_rows.py $O/ff.jsonl $O/npex_i.jsonl $O/coconut_i.jsonl $O/real_v3g.jsonl $O/real_v3h.jsonl $O/real_v3i.jsonl $O/real_v3j.jsonl 2>&1 | tail -1
  N=$(wc -l < $O/ff.jsonl); taskset -c 14-23 $PY -W ignore ms2smiles/canon_mix.py build --src $O/ff.jsonl --n $N --seed 92 --out $O/train.jsonl 2>&1 | tail -1; stamp "e2e rows done: $N"
) > $O/rows.log 2>&1 &
RP=$!
for arm in nosim sim; do stamp "FPNet $arm"; fl=""; [ $arm = nosim ] && fl="--no_sim"
  taskset -c 0-13 $APY -W ignore ms2smiles/fpnet_sim_train.py --code $B/fpnet_cmp/v3/code --run $F --hours 0.67 --eval_every 4000 --eval_groups 3000 --workers 12 --tag $arm $fl > $F/train_$arm.log 2>&1 || stamp "FPNet $arm failed"
  stamp "$arm: $(grep EVAL $F/train_$arm.log | tail -n 1 | cut -c1-1500)"; done
wait $RP || { stamp "e2e rows failed: $(tail -n 3 $O/rows.log)"; exit 1; }; cat $O/rows.log
[ -s $O/train.jsonl ] || { stamp "no train.jsonl"; exit 1; }
stamp "e2e train"
MODEL=$X/out/v1-20261109-002804/checkpoint-129000 TRAIN=$O/train.jsonl VAL=$R/instr_v3/val_fold0_v3_500.jsonl EPOCHS=1 LR=1e-5 BS=24 GC=false SAVE_STEPS=20000 EVAL_STEPS=10000 \
  OUT=$O/out DTYPE=float32 BF16=true bash ms2smiles/train.sh > $O/train.log 2>&1 || { stamp "e2e train failed"; exit 1; }
d=$(ls -d $O/out/v*/checkpoint-* | sort -V | tail -1); stamp "final eval $d"; export EVAL_VDIR=/home/ri/Dev/CASMI/$R/instr_v3
$PY ms2smiles/eval_ff.py --ckpt $d --tag "mix3 final plain" --log $O/mrr.log --out_dir $d/ff_eval --gpu_mem 0.85 --no_nof > $O/eval.log 2>&1
$PY ms2smiles/canon_mix.py eval --ckpt $d --out_dir $d/ff_eval --tag "mix3 final" --log $O/mrr.log --gpu_mem 0.85 >> $O/eval.log 2>&1
stamp "$(tail -1 $O/mrr.log | cut -c1-400)"; stamp "chain2 all done"
