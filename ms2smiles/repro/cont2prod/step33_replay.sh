#!/bin/bash
# cont2prod rebuild, kit section 3-3: replay of cont2's own GLACIER sims (sim_alt npex / coconut final, still on disk) -> rows, no A/B exclusion,
# sample ~380k npex-range + ~120k COCONUT structures (seed 331 / 332), > 500 Da capped at 18 % (heavy_cut2), instrument GLACIER -> noisify timsTOF
set -e
until grep -q "3-2 DONE" /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/cont2prod_own/logs/step32.log; do sleep 60; done
cd /home/ri/Dev/CASMI
PY=.venv/bin/python
stamp() { echo "$(date '+%m-%d %H:%M:%S') $*"; }
for k in npex coconut; do
  stamp "rows $k"
  for p in 0 1 2 3; do taskset -c $((2 * p))-$((2 * p + 1)) $PY -W ignore ms2smiles/sim3_rows.py /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles/sim_alt/$k/final --out /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/cont2prod_own/rp_${k}_$p.jsonl --part $p/4 --seed $((330 + p)) > /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/cont2prod_own/logs/rp_${k}_$p.log 2>&1 & done; wait
  cat /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/cont2prod_own/rp_${k}_[0-3].jsonl > /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/cont2prod_own/rp_${k}_all.jsonl; wc -l /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/cont2prod_own/rp_${k}_all.jsonl
done
N1=380000; N2=120000
shuf -n $N1 --random-source=<(yes 331) /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/cont2prod_own/rp_npex_all.jsonl > /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/cont2prod_own/rp_npex_s.jsonl
shuf -n $N2 --random-source=<(yes 332) /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/cont2prod_own/rp_coconut_all.jsonl > /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/cont2prod_own/rp_coconut_s.jsonl
cat /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/cont2prod_own/rp_npex_s.jsonl /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/cont2prod_own/rp_coconut_s.jsonl > /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/cont2prod_own/rp_rows.jsonl
$PY ms2smiles/heavy_cut2.py /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/cont2prod_own/rp_rows.jsonl /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/cont2prod_own/rp_c18.jsonl 333 0.18
$PY ms2smiles/add_instr.py --src /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/cont2prod_own/rp_c18.jsonl --out /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/cont2prod_own/rp_i.jsonl --fixed GLACIER
taskset -c 0-7 $PY ms2smiles/noisify_rows.py /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/cont2prod_own/rp_i.jsonl /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/cont2prod_own/rp_nt.jsonl --timstof
wc -l /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/cont2prod_own/rp_nt.jsonl
stamp "3-3 DONE"
