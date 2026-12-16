#!/bin/bash
# (12-09 user "先开始模拟，T ≥ 0.7") LOTUS-weighted continue round, simulation part only (no training rows):
# 1. neighbours: coco_nbr_select.py with NBR_SEEDS = LOTUS (139,945, A/B out), T >= 0.7, NBR_K 100 per seed (0.9 tier first, then 0.8, then 0.7),
#    structures already picked by the three COCONUT-neighbour batches excluded (NBR_EXCLUDE)
# 2. + lotus_self.jsonl (30,166 LOTUS structures with no simulation yet, lotus_sim_prep.py)
# 3. drop already simulated (by ik14: DreaMS keep union of all stores; by SMILES: plan files as sim_coconut_nbr50/run.sh); STOP if > 3M structures (report first)
# 4. plan v5 (acq_plan5.py) -> singles -> GLACIER C production ft_C_prod (tt_sim_pipe2, 4 workers: GPU otherwise idle) -> A-sum assembly (sim3_v5_assemble.py)
# 5. check_exclusion.py --ab_invisible (GLACIER.md 11-27 box)
B=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles; E=$B/sim_lotus07; M=$B/magma_smoke/mce4/prod/ft_C_prod.pt; cd /home/ri/Dev/CASMI
stamp() { echo "$(TZ=Asia/Tokyo date +%T) $1"; }
stamp "neighbour search (LOTUS seeds, T >= 0.7, K 100)"
NBR_OUT=$E NBR_K=100 NBR_TMIN=0.7 NBR_SEEDS=$E/lotus_seeds.json NBR_EXCLUDE=$B/sim_coconut_nbr/structures.jsonl,$B/sim_coconut_nbr07/structures.jsonl,$B/sim_coconut_nbr50/structures.jsonl \
  PYTHONPATH=ms2smiles /home/ri/Dev/arc26/.venv/bin/python -W ignore ms2smiles/coco_nbr_select.py > $E/select.log 2>&1 || { stamp "STOP: neighbour search failed"; tail -20 $E/select.log; exit 1; }
cat $E/summary.json
stamp "merge + drop already simulated"; .venv/bin/python - <<P || { stamp "STOP: cap / merge"; exit 1; }
import json, glob, sys
B='$B'; E='$E'; sim=set()
for f in glob.glob(B+'/e2e_dreams08b_v1/keep_*.json'):
    if 'summary' not in f: sim |= set(json.load(open(f)))
done=set()
for f in (B+'/sim_plan_v2/plan_npex.jsonl', B+'/sim_ext2m/structures.jsonl', B+'/sim_ext3m/structures.jsonl', B+'/sim_plan_v5/plan_coconut.jsonl', B+'/sim_coconut_nbr/structures.jsonl', B+'/sim_coconut_nbr07/structures.jsonl', B+'/sim_coconut_nbr50/structures.jsonl'):
    done |= {json.loads(l)['smiles'] for l in open(f)}
seen=set(); n={'self':0,'nbr':0}; k={'self':0,'nbr':0}
with open(E+'/structures_new.jsonl','w') as fo:
    for src,f in (('self',E+'/lotus_self.jsonl'),('nbr',E+'/structures.jsonl')):
        for l in open(f):
            r=json.loads(l); n[src]+=1
            if r['ik14'] in seen or r['ik14'] in sim or r['smiles'] in done: continue
            seen.add(r['ik14']); fo.write(l); k[src]+=1
print('in', n, '-> not yet simulated', k, 'total', len(seen))
if len(seen) > 3_000_000: print('STOP: more than 3M structures, report before simulating'); sys.exit(1)
P
stamp "exclusion check (structure list)"; .venv/bin/python ms2smiles/check_exclusion.py --ab_invisible $E/structures_new.jsonl > $E/exclusion.log 2>&1; rc=$?; tail -6 $E/exclusion.log; [ $rc -eq 0 ] || { stamp "STOP: exclusion check failed"; exit 1; }
stamp "plan v5"; taskset -c 8-23 .venv/bin/python -W ignore ms2smiles/acq_plan5.py $E/structures_new.jsonl $E/plan_v5.jsonl > $E/plan_v5.log 2>&1 || { stamp "STOP: plan failed"; exit 1; }; tail -5 $E/plan_v5.log
stamp "singles"; python3 - <<P
import json
E='$E'; n=p=0
with open(E+'/plan_singles.jsonl','w') as fo:
    for l in open(E+'/plan_v5.jsonl'):
        r=json.loads(l); s=sorted({(a,float(e)) for a,_,L in r['spectra'] for e in L})
        fo.write(json.dumps({'smiles':r['smiles'],'spectra':[[a,e] for a,e in s]})+'\n'); n+=1; p+=len(s)
print('structures',n,'single predictions',p)
P
stamp "simulate"; taskset -c 0-15 /home/ri/Dev/arc26/.venv/bin/python -W ignore ms2smiles/tt_sim_pipe2.py --src $E/plan_singles.jsonl --weights $M --mode C --out_dir $E/singles --n_workers 4 --shards 0,1,2,3 --cpu 8 --prefetch 1 --chunk 32 > $E/sim.log 2>&1
stamp "sim exit $?"; grep -a "done:" $E/sim.log | tail -4
stamp "assemble"; ASM_SRC="$E/singles/shard_*.jsonl" ASM_PLAN=$E/plan_v5.jsonl taskset -c 8-23 .venv479/bin/python ms2smiles/sim3_v5_assemble.py lotus07 $E/final 2>&1 | grep -v "^partition sim" | tail -3
stamp "all done (simulation + assembly; rows not built)"
