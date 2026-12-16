#!/bin/bash
# =====================================================================================================================
# RECONSTRUCTED 12-11 -- wrapper, NOT BYTE-IDENTICAL. Re-runs the SURVIVING mix5 build (logs/e2e_mix5/rows.sh + recut30.sh, 11-17)
# with its three deleted inputs replaced by reconstructions. The lost output is v13g_mix5/train30.jsonl (3,181,414 rows), the file
# mix5 (v13g_mix5/out/v1-20261117-232812, checkpoint-132559) was trained on. See ms2smiles/REPRODUCE_E2E_MIX.md, section "mix5".
#   deleted input                          -> replacement
#   v13g_mix2/exclude_ik14.json (2,091)    -> ms2smiles/repro/build_exclude_ik14_mix2.py (set-identical, verified)
#   v13g_mix3/heavy_cut.py                 -> not needed: train30 used ms2smiles/heavy_cut2.py (git) at share 0.30
#   v13g_mix4/real_v4{g,h,i,j}.jsonl       -> add_instr.py of the surviving work/ms2smiles/train_fold0_v4{g,h,i,j}.jsonl (deterministic)
# Every other step, seed and source is copied from rows.sh / recut30.sh (sims: sim3_rows.py --seed 21 --part k/4 on sim3_v5final/npex,
# sim3_v5final/coconut, sim_ext2m/final, sim_ext3m/final; heavy_cut2.py seeds 1-4 share 0.30; add_instr GLACIER; mix5_ce80.py; formula-first;
# canon_mix.py --seed 94). Remaining differences: random SMILES spellings (RDKit doRandom, unseeded); everything else is expected to match
# (original counts in logs/e2e_mix5/rows.out and recut30.out: npex 1,077,481, COCONUT 378,640, ext2m 520,294, ext3m 562,032, real 642,967).
#
# Usage: OUT=/new/dir bash ms2smiles/repro/build_mix5_data.sh (dry run) | GO=1 OUT=/new/dir bash ms2smiles/repro/build_mix5_data.sh
# =====================================================================================================================
set -euo pipefail
cd "$(dirname "$0")/../.."
B=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles; W=work/ms2smiles; PY=.venv/bin/python; L=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/local_eval
OUT="${OUT:?set OUT to a new, empty directory}"; GO="${GO:-0}"; O=$OUT
case "$OUT" in "$B"/v13g_*) echo "refusing to write into an original run directory: $OUT"; exit 1;; esac
run() { echo "+ $*"; [ "$GO" = 1 ] && eval "$@" || true; }
[ "$GO" = 1 ] && { mkdir -p "$OUT"; [ ! -e "$OUT/train30.jsonl" ] || { echo "$OUT/train30.jsonl exists"; exit 1; }; }

# exclusion list: mix2 keys (rebuilt) + simtest + v4ab answers (rows.sh, verbatim logic)
run $PY ms2smiles/repro/build_exclude_ik14_mix2.py --out $O/exclude_mix2.json --check
run "$PY - <<EOF
import json, pandas as pd
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')
ex = set(json.load(open('$O/exclude_mix2.json'))); n0 = len(ex)
for f in ('$L/simtest/answers.csv', '$L/v4ab/answers.csv'):
    a = pd.read_csv(f); ex |= set(a.inchikey14)
    for s in a.smiles:
        m = Chem.MolFromSmiles(s)
        if m is not None: ex.add(Chem.MolToInchiKey(m)[:14])
json.dump(sorted(ex), open('$O/exclude_ik14.json', 'w')); print(f'exclude keys {n0} -> {len(ex)} (original 2091 -> 2577)')
EOF"
declare -A SRC=([npex]=$B/sim3_v5final/npex [coconut]=$B/sim3_v5final/coconut [ext2m]=$B/sim_ext2m/final [ext3m]=$B/sim_ext3m/final)
c=8
for k in npex coconut ext2m ext3m; do for p in 0 1 2 3; do
  run "taskset -c $c $PY -W ignore ms2smiles/sim3_rows.py ${SRC[$k]} --out $O/${k}_rows_$p.jsonl --exclude_ik14 $O/exclude_ik14.json --seed 21 --part $p/4 > $O/${k}_rows_$p.log 2>&1 &"
  c=$((c + 1)); done; done
run wait
for k in npex coconut ext2m ext3m; do run "cat $O/${k}_rows_[0-3].jsonl > $O/${k}_rows.jsonl"; done
i=1; for k in npex coconut ext2m ext3m; do
  run $PY ms2smiles/heavy_cut2.py $O/${k}_rows.jsonl $O/${k}_c30.jsonl $i 0.30; i=$((i + 1))
  run $PY ms2smiles/add_instr.py --src $O/${k}_c30.jsonl --out $O/${k}_i30.jsonl --fixed GLACIER; done
for t in g h i j; do
  run $PY ms2smiles/add_instr.py --src $W/train_fold0_v4$t.jsonl --out $O/real_v4$t.jsonl
  run taskset -c 8-23 $PY ms2smiles/mix5_ce80.py $O/real_v4$t.jsonl $O/real_v4${t}_ce80.jsonl; done
run taskset -c 8-23 $PY -W ignore ms2smiles/formula_first_rows.py $O/ff30.jsonl $O/npex_i30.jsonl $O/coconut_i30.jsonl $O/ext2m_i30.jsonl $O/ext3m_i30.jsonl \
  $O/real_v4g_ce80.jsonl $O/real_v4h_ce80.jsonl $O/real_v4i_ce80.jsonl $O/real_v4j_ce80.jsonl
run 'N=$(wc -l < '$O'/ff30.jsonl); taskset -c 8-23 '$PY' -W ignore ms2smiles/canon_mix.py build --src '$O'/ff30.jsonl --n $N --seed 94 --out '$O'/train30.jsonl'
run 'echo "rows $(wc -l < '$O'/train30.jsonl) (original 3,181,414) | merged $(grep -c "eV (merged)" '$O'/train30.jsonl) (2,029,945) | 80 eV blocks $(grep -c " 80 eV: <spec>" '$O'/train30.jsonl) (577,033)"'
# training (NOT run here) = logs/e2e_mix5/run.sh: MODEL=<mix3 checkpoint-78744> TRAIN=$O/train30.jsonl VAL=work/ms2smiles/instr_v3ce/val_fold0_v3_500.jsonl
#   EPOCHS=1 LR=1e-5 BS=24 GC=false SAVE_STEPS=20000 EVAL_STEPS=10000 DTYPE=float32 BF16=true bash ms2smiles/train.sh
[ "$GO" = 1 ] || echo "(dry run: nothing executed; set GO=1 to run)"
