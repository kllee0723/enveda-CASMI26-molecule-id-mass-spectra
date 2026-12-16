#!/bin/bash
# (11-12 23:48) plan v5 (acq_plan5.py: probe-aligned neighbour weights) single-energy predictions missing from sim2 / sim3_mceA singles, GLACIER C production
# (mce4/prod/ft_C_prod.pt), same settings as sim3_mceA/run.sh. Needed whichever model the single conditions finally use.
B=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles; M=$B/magma_smoke/mce4/prod/ft_C_prod.pt; cd /home/ri/Dev/CASMI; stamp() { echo "$(TZ=Asia/Tokyo date +%T) $1"; }
for k in npex coconut; do
  stamp "simulate $k"
  taskset -c 0-15 /home/ri/Dev/arc26/.venv/bin/python -W ignore ms2smiles/tt_sim_pipe2.py --src $B/sim3_v5delta/$k/plan_singles.jsonl --weights $M --mode C --out_dir $B/sim3_v5delta/$k/singles --n_workers 4 --shards 0,1,2,3 --cpu 8 --prefetch 1 --chunk 32 > $B/sim3_v5delta/$k/sim.log 2>&1
  stamp "$k exit $?"; grep -a "done:" $B/sim3_v5delta/$k/sim.log | tail -4
done
stamp "all done"
