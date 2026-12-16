#!/bin/bash
# (11-13 09:25, user "开始扩 200 万的模拟") extension tier 0.466 <= T < 0.5 (ext2m_list.py, 948k -> plan v5 933k structures): every single-energy
# prediction (single conditions + merged-list energies), GLACIER C production, settings as sim3_v5delta. Then sim3_v5_assemble-style A-sum (separate step).
B=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles; M=$B/magma_smoke/mce4/prod/ft_C_prod.pt; cd /home/ri/Dev/CASMI; stamp() { echo "$(TZ=Asia/Tokyo date +%T) $1"; }
stamp "simulate ext2m"
taskset -c 0-15 /home/ri/Dev/arc26/.venv/bin/python -W ignore ms2smiles/tt_sim_pipe2.py --src $B/sim_ext2m/plan_singles.jsonl --weights $M --mode C --out_dir $B/sim_ext2m/singles --n_workers 4 --shards 0,1,2,3 --cpu 8 --prefetch 1 --chunk 32 > $B/sim_ext2m/sim.log 2>&1
stamp "exit $?"; grep -a "done:" $B/sim_ext2m/sim.log | tail -4; stamp "all done"
