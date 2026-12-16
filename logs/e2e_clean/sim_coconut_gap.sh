#!/bin/bash
# (12-01 user "要模拟！") simulate the 25,657 COCONUT structures that never got a simulation (no COCONUT sim, no real spectra, not in DreaMS v1;
# coconut_filtered 11-18 list vs the 11-08 sim list; A/B molecules 0): plan v5 (acq_plan5) -> singles -> GLACIER C production (4 shards) -> assemble.
set -o pipefail; cd /home/ri/Dev/CASMI; B=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles; E=$B/sim_coconut_gap
M=$B/magma_smoke/mce4/prod/ft_C_prod.pt; PY=.venv/bin/python; AP=/home/ri/Dev/arc26/.venv/bin/python
stamp() { echo "$(TZ=Asia/Tokyo date '+%m-%d %H:%M:%S') $*"; }; trap 'stamp "FAILED at line $LINENO"' ERR; set -e
[ -s $E/to_sim.jsonl ] || { stamp "STOP: no to_sim.jsonl"; exit 1; }
stamp "1 plan v5 for $(wc -l < $E/to_sim.jsonl) structures"; taskset -c 8-23 $PY -W ignore ms2smiles/acq_plan5.py $E/to_sim.jsonl $E/plan_v5.jsonl > $E/plan_v5.log 2>&1; tail -3 $E/plan_v5.log
python3 - <<P
import json
E='$E'; n=p=0
with open(E+'/plan_singles.jsonl','w') as fo:
    for l in open(E+'/plan_v5.jsonl'):
        r=json.loads(l); s=sorted({(a,float(e)) for a,_,L in r['spectra'] for e in L})
        fo.write(json.dumps({'smiles':r['smiles'],'spectra':[[a,e] for a,e in s]})+'\n'); n+=1; p+=len(s)
print('structures',n,'single predictions',p)
P
stamp "2 wait for the DreaMS A/B eval (bash PID 743027) to release the GPU"; while kill -0 743027 2>/dev/null; do sleep 60; done
stamp "3 simulate (4 shards)"; P=()
for s in 0 1 2 3; do c0=$(( 8 + 4 * s )); taskset -c $c0-$(( c0 + 3 )) $AP -W ignore ms2smiles/tt_sim_pipe2.py --src $E/plan_singles.jsonl --weights $M --mode C --out_dir $E/singles --n_workers 4 --shards $s --cpu 4 --prefetch 1 --chunk 32 > $E/sim_s$s.log 2>&1 & P+=($!); done
for p in "${P[@]}"; do wait $p; done; for s in 0 1 2 3; do grep -a "done:" $E/sim_s$s.log | tail -1; done
stamp "4 assemble"; ASM_SRC="$E/singles/shard_*.jsonl" ASM_PLAN=$E/plan_v5.jsonl taskset -c 8-23 .venv479/bin/python ms2smiles/sim3_v5_assemble.py coconut_gap $E/final 2>&1 | grep -v "^partition sim" | tail -3
stamp "5 check_exclusion (A/B-invisible)"; $PY -W ignore ms2smiles/check_exclusion.py --ab_invisible $E/to_sim.jsonl 2>&1 | tail -5
stamp "all done"
