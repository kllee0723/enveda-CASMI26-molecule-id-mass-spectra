#!/bin/bash
# (11-16 user "按def分组后模拟数据会不足200万，先把npex近邻池扩到300万" + "选完之后，按分子特性，选加合物，碰撞能进行模拟")
# npex-range tier 0.445 <= T < 0.466 (ext3m_list.py: 880,645 new; pool plan v2 npex 1.21M + ext2m 0.95M + this = ~3.04M), same pipeline as sim_ext2m:
# plan v5 (acq_plan5.py: conditions copied from the 10 nearest npex molecules, probe-aligned weights) -> every single-energy prediction ->
# GLACIER C production (tt_sim_pipe2, as sim_ext2m/run.sh) -> A-sum assembly (sim3_v5_assemble.py) -> e2e rows (sim3_rows.py, eval keys excluded).
B=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles; E=$B/sim_ext3m; M=$B/magma_smoke/mce4/prod/ft_C_prod.pt; cd /home/ri/Dev/CASMI
stamp() { echo "$(TZ=Asia/Tokyo date +%T) $1"; }
stamp "list"; taskset -c 8-23 .venv/bin/python -W ignore ms2smiles/ext3m_list.py $E 0.445 2>&1 | tail -3
stamp "plan v5"; taskset -c 8-23 .venv/bin/python -W ignore ms2smiles/acq_plan5.py $E/structures.jsonl $E/plan_v5.jsonl > $E/plan_v5.log 2>&1 || { stamp "plan failed"; exit 1; }; tail -5 $E/plan_v5.log
stamp "singles"; python3 - <<P
import json
E='$E'; n=p=0
with open(E+'/plan_singles.jsonl','w') as fo:
    for l in open(E+'/plan_v5.jsonl'):
        r=json.loads(l); s=sorted({(a,float(e)) for a,_,L in r['spectra'] for e in L})
        fo.write(json.dumps({'smiles':r['smiles'],'spectra':[[a,e] for a,e in s]})+'\n'); n+=1; p+=len(s)
print('structures',n,'single predictions',p)
P
stamp "wait for the GPU (auxiliary-skill evaluation)"; while pgrep -f twostage_gen.py > /dev/null; do sleep 60; done
stamp "simulate"; taskset -c 0-15 /home/ri/Dev/arc26/.venv/bin/python -W ignore ms2smiles/tt_sim_pipe2.py --src $E/plan_singles.jsonl --weights $M --mode C --out_dir $E/singles --n_workers 4 --shards 0,1,2,3 --cpu 8 --prefetch 1 --chunk 32 > $E/sim.log 2>&1
stamp "sim exit $?"; grep -a "done:" $E/sim.log | tail -4
stamp "assemble"; ASM_SRC="$E/singles/shard_*.jsonl" ASM_PLAN=$E/plan_v5.jsonl taskset -c 8-23 .venv479/bin/python ms2smiles/sim3_v5_assemble.py ext3m $E/final 2>&1 | grep -v "^partition sim" | tail -3
stamp "rows"; taskset -c 8-23 .venv/bin/python -W ignore ms2smiles/sim3_rows.py $E/final --out $E/ext3m_rows.jsonl --exclude_ik14 $B/v13g_mix2/exclude_ik14.json 2>&1 | tail -1
stamp "all done"; wc -l $E/ext3m_rows.jsonl
