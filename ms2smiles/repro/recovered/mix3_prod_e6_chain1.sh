#!/bin/bash
# Overnight chain part 1 (11-11, user: "按这个顺序自动往下走"), started after the e6 gate was checked by hand:
#  a) production weights = e6 + npex A+B x20 + equal replay (build.py), LR 1e-5, bs 16, one pass (depth-4 head at the base LR)
#  b) check of the depth-4 simulation path on the npex eval spectra with e6 (sim2_val.py): stop if the mean cosine is below 0.55 (glacier_ce_eval gives ~0.6-0.7)
#  c) simulation with plan v2 (logs/sim_plan_v2) into ms2smiles/sim2/{npex,coconut} on the HDD (user: disk cleaned): production weights for every adduct (11-11 test on the eval rows: e6 beats the specialists, [M+Na]+ +0.026 n.s., [M+NH4]+ +0.059 [+0.036,+0.083]; e6/na_nh4_eval.log)
B=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi; M=$B/ms2smiles/magma_smoke; P=$M/prod_e6; S=$B/ms2smiles/sim2; cd /home/ri/Dev/CASMI; PY=/home/ri/Dev/arc26/.venv/bin/python
stamp() { echo "$(TZ=Asia/Tokyo date +%T) $1"; }
N=$(wc -l < $P/train.jsonl); stamp "production: $N rows, $((N / 16)) steps"
taskset -c 0-7 $PY -W ignore ms2smiles/glacier_ft.py $P --init $M/e6/ft_e6.pt --depth4 --new_lr_mult 1 --ce_nan --steps $((N / 16)) --lr 1e-5 --bs 16 --eval_every 100000 --out ft_prod.pt > $P/train.log 2>&1 || { stamp "production failed"; exit 1; }
[ -s $P/ft_prod.pt ] || { stamp "no ft_prod.pt"; exit 1; }
mkdir -p $S/val_e6; stamp "simulation check (e6, npex eval spectra)"; $PY ms2smiles/sim2_val.py prepare $S/val_e6 $M/e6/ft_e6.pt
$PY -W ignore ms2smiles/sim_cache2.py run $S/val_e6 --workers 4 --idle 20 --pipe 4 --pipe_cpu 3 > $S/val_e6/run.log 2>&1 || { stamp "check run failed"; exit 1; }
$PY ms2smiles/sim2_val.py score $S/val_e6 | tee $S/val_e6/score.log; c=$(grep -o "all: [0-9.]*" $S/val_e6/score.log | cut -d' ' -f2)
$PY -c "import sys; sys.exit(0 if float('${c:-0}') >= 0.55 else 1)" || { stamp "simulation check failed (all = $c)"; exit 1; }
for k in npex coconut; do mkdir -p $S/$k $S/val_e6; cp logs/sim_plan_v2/plan_$k.jsonl $S/$k/plan_sorted.jsonl
  $PY - $S/$k $P/ft_prod.pt <<'PYE'
import json, sys
d, w = sys.argv[1:]; A = sorted({a for l in open(d + '/plan_sorted.jsonl') for a, _ in json.loads(l)['spectra']}); old = json.load(open('/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles/sim_cache_npex/config.json'))
json.dump({a: w for a in A}, open(d + '/config.json', 'w'), indent=1)
PYE
  stamp "simulate $k"; $PY -W ignore ms2smiles/sim_cache2.py run $S/$k --workers 6 --idle 20 --pipe 4 --pipe_cpu 3 > $S/$k/run.log 2>&1 || { stamp "simulate $k failed"; exit 1; }; stamp "$k done: $(du -sh $S/$k | cut -f1)"; done
stamp "chain1 all done"
