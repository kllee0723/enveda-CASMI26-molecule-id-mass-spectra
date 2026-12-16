#!/bin/bash
# cont2prod rebuild, kit section 3-2: A/B + nearest neighbours (13,547 structures) simulated with GLACIER ft_C_prod (handover 3-2..3-5), rows x3 seeds
set -e
cd /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/cont2prod_own/s32
export GL_PKG=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/kaggle_input/datasets/dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets/casmi26-glacier GL_SITE=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/team_yamada/glacier_handover_20261129/site PYTHONPATH=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/team_yamada/glacier_handover_20261129/code
AP=/home/ri/Dev/arc26/.venv/bin/python
stamp() { echo "$(date '+%m-%d %H:%M:%S') $*"; }
stamp plan; taskset -c 0-7 $AP /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/team_yamada/glacier_handover_20261129/code/acq_plan5.py /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/team_yamada/cont2_prod_20261130/lists/ab_and_neighbours_13547.jsonl plan_v5.jsonl
$AP - <<'PY'
import json
with open('plan_singles.jsonl', 'w') as fo:
    for l in open('plan_v5.jsonl'):
        r = json.loads(l)
        s = sorted({(a, float(e)) for a, _, L in r['spectra'] for e in L})
        fo.write(json.dumps({'smiles': r['smiles'], 'spectra': [[a, e] for a, e in s]}) + '\n')
PY
wc -l plan_singles.jsonl
stamp predict
for k in 0 1 2 3; do taskset -c $((4 * k))-$((4 * k + 3)) $AP /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/team_yamada/glacier_handover_20261129/code/tt_sim_pipe2.py --src plan_singles.jsonl --weights /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/team_yamada/glacier_handover_20261129/weights/ft_C_prod.pt --mode C --out_dir singles --n_workers 4 --shards $k --cpu 4 --prefetch 1 --chunk 32 > pred_$k.log 2>&1 & done; wait
stamp assemble; ASM_SRC="singles/shard_*.jsonl" ASM_PLAN=plan_v5.jsonl $AP /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/team_yamada/glacier_handover_20261129/code/sim3_v5_assemble.py ab13547 final
cd /home/ri/Dev/CASMI
for s in 701 702 703; do
  taskset -c 0-7 .venv/bin/python -W ignore ms2smiles/sim3_rows.py /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/cont2prod_own/s32/final --out /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/cont2prod_own/nb_rows_$s.jsonl --seed $s
  .venv/bin/python ms2smiles/add_instr.py --src /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/cont2prod_own/nb_rows_$s.jsonl --out /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/cont2prod_own/nb_i_$s.jsonl --fixed GLACIER
  taskset -c 0-7 .venv/bin/python ms2smiles/noisify_rows.py /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/cont2prod_own/nb_i_$s.jsonl /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/cont2prod_own/nb_nt_$s.jsonl --timstof
done
wc -l /media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/cont2prod_own/nb_nt_*.jsonl
stamp "3-2 DONE"
