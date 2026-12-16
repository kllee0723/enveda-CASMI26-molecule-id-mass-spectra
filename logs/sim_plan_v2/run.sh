#!/bin/bash
# simulation plan v2 (11-10, user): npex acquisition patterns for every structure; npex-range list = the T >= 0.5 tier (first 1,018,503 lines) + structures below 235 Da of the lower tier; COCONUT all. CPU only, E-cores.
cd /home/ri/Dev/CASMI; O=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles/sim_plan_v2; B=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles
for k in "npex $B/sim_cache_npex/plan_sorted.jsonl 1018503 small" "coconut $B/sim_cache_coconut/plan_sorted.jsonl"; do set -- $k
  echo "$(TZ=Asia/Tokyo date +%T) plan $1"; taskset -c 8-23 nice -n 19 .venv/bin/python -W ignore ms2smiles/acq_plan2.py $2 $O/plan_$1.jsonl $3 $4 > $O/plan_$1.log 2>&1 || { echo "$(TZ=Asia/Tokyo date +%T) failed $1"; exit 1; }
done; echo "$(TZ=Asia/Tokyo date +%T) all done"
