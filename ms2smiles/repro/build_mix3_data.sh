#!/bin/bash
# =====================================================================================================================
# RECONSTRUCTED 12-11 -- NOT BYTE-IDENTICAL. Best-effort rebuild of the mix3 training file (lost: v13g_mix3/train.jsonl, 1,889,848 rows,
# and the whole v13g_mix3 directory incl. rows2.sh / real_rows.sh / heavy_cut.py, deleted in the 11-27 HDD cleanup).
# See ms2smiles/REPRODUCE_E2E_MIX.md, section "mix3".
#
# Recipe sources:
#   - magma_smoke/prod_e6/chain2.sh (SURVIVES on the HDD, 11-11): the original row block, copied below step by step
#     (cache_rows.py on sim2/{npex,coconut} with v13g_mix2/exclude_ik14.json, heavy_cut.py seeds 1 / 2, add_instr GLACIER,
#     formula_first_rows.py, canon_mix.py --seed 92). It failed once (cache_rows.py needs <cache>/structures.jsonl) and was re-run as
#     v13g_mix3/rows2.sh (lost); chain3.sh (survives) then trained on 1,889,848 rows.
#   - magma_smoke/prod_e6/chain1.sh / chain1b.sh (survive): the simulation = GLACIER production weights magma_smoke/prod_e6/ft_prod.pt
#     (e6 + npex A+B x20 fine-tune; file survives) for every adduct, acquisition plan v2 (logs/sim_plan_v2/plan_{npex,coconut}.jsonl,
#     survive: 1,214,154 + 391,386 structures), sim_cache2.py run --workers 6 --pipe 4 into ms2smiles/sim2/{npex,coconut} (DELETED).
#   - real rows v3g..v3j: work/ms2smiles/train_fold0_v3{g,h,i,j}.jsonl (SURVIVE; build_data.py seeds 6-9 with --test_adducts,
#     internal work log: "real rows rebuilt with the 10 test adducts (build_data.py --test_adducts, v3g..v3j)"); real_v3*.jsonl = add_instr of them.
# Known differences from the original:
#   1. The simulated spectra must be regenerated (ms2smiles/sim2 is gone): GPU, ~3.5 h on an RTX 5090; GLACIER inference is
#      not bit-deterministic across GPUs/batch sizes (see memory note glacier-sim-pipeline), so spectra differ slightly.
#   2. structures.jsonl for cache_rows.py: rows2.sh's exact fix is lost; rebuilt here from plan_sorted.jsonl (smiles + RDKit ik14).
#   3. Random SMILES spellings (RDKit doRandom, unseeded) differ run to run.
#   4. build_data.py now applies the precursor-mass contract by default (added 11-11); v3g..v3j predate it (row counts 260,247 vs
#      v4g 257,930), so REGEN_REAL uses --no_mass_filter.
# Expected: sims 1,240,347 rows + real 649,501 = 1,889,848.
#
# Usage: OUT=/new/dir bash ms2smiles/repro/build_mix3_data.sh  (dry run)   |   GO=1 [RESIM=1] [REGEN_REAL=1] OUT=/new/dir bash ...
#   RESIM=1 runs the GLACIER simulation (GPU) into $OUT/sim2; without it the script expects $OUT/sim2/{npex,coconut} to exist.
# =====================================================================================================================
set -euo pipefail
cd "$(dirname "$0")/../.."
B=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles; W=work/ms2smiles; PY=.venv/bin/python; APY=/home/ri/Dev/arc26/.venv/bin/python
OUT="${OUT:?set OUT to a new, empty directory}"; GO="${GO:-0}"; RESIM="${RESIM:-0}"; REGEN_REAL="${REGEN_REAL:-0}"; S=$OUT/sim2
TS="taskset -c 8-23"
case "$OUT" in "$B"/v13g_mix*|"$B"/sim2*) echo "refusing to write into an original directory: $OUT"; exit 1;; esac
run() { echo "+ $*"; [ "$GO" = 1 ] && eval "$@" || true; }
[ "$GO" = 1 ] && { mkdir -p "$OUT"; [ ! -e "$OUT/train.jsonl" ] || { echo "$OUT/train.jsonl exists"; exit 1; }; }

run $PY ms2smiles/repro/build_exclude_ik14_mix2.py --out $OUT/exclude_ik14.json --check

# 1. simulation (chain1b.sh, minus the production fine-tune whose output ft_prod.pt survives)
if [ "$RESIM" = 1 ]; then
  for k in npex coconut; do
    run mkdir -p $S/$k
    run cp logs/sim_plan_v2/plan_$k.jsonl $S/$k/plan_sorted.jsonl
    run "$APY - $S/$k $B/magma_smoke/prod_e6/ft_prod.pt <<'PYE'
import json, sys
d, w = sys.argv[1:]; A = sorted({a for l in open(d + '/plan_sorted.jsonl') for a, _ in json.loads(l)['spectra']})
json.dump({a: w for a in A}, open(d + '/config.json', 'w'), indent=1)
PYE"
    run $APY -W ignore ms2smiles/sim_cache2.py run $S/$k --workers 6 --idle 20 --pipe 4 --pipe_cpu 3
  done
fi
# 1b. structures.jsonl for cache_rows.py (reconstructed fix of rows2.sh): {smiles, ik14} in plan order
for k in npex coconut; do
  run "$TS $PY - $S/$k <<'PYE'
import json, sys
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*'); d = sys.argv[1]
with open(d + '/plan_sorted.jsonl') as f, open(d + '/structures.jsonl', 'w') as o:
    for l in f:
        s = json.loads(l)['smiles']; m = Chem.MolFromSmiles(s)
        o.write(json.dumps({'smiles': s, 'ik14': Chem.MolToInchiKey(m)[:14] if m is not None else None}) + '\n')
PYE"
done

# 2. rows exactly as chain2.sh e) (original commands, paths re-pointed)
run 'NN=$(wc -l < '$S'/npex/plan_sorted.jsonl); '$TS' '$PY' -W ignore ms2smiles/cache_rows.py '$S'/npex --n $NN --workers 6 --out '$OUT'/npex_rows.jsonl --exclude_ik14 '$OUT'/exclude_ik14.json'
run 'NC=$(wc -l < '$S'/coconut/plan_sorted.jsonl); '$TS' '$PY' -W ignore ms2smiles/cache_rows.py '$S'/coconut --n $NC --workers 6 --out '$OUT'/coconut_rows.jsonl --exclude_ik14 '$OUT'/exclude_ik14.json'
run $PY ms2smiles/repro/heavy_cut.py $OUT/npex_rows.jsonl $OUT/npex_cut.jsonl 1 0.18
run $PY ms2smiles/repro/heavy_cut.py $OUT/coconut_rows.jsonl $OUT/coconut_cut.jsonl 2 0.18
for k in npex coconut; do run $PY ms2smiles/add_instr.py --src $OUT/${k}_cut.jsonl --out $OUT/${k}_i.jsonl --fixed GLACIER; done

# 3. real rows (real_rows.sh reconstructed): surviving draws + instrument line; REGEN_REAL=1 re-draws under new tags r3g..r3j
declare -A SEED=([g]=6 [h]=7 [i]=8 [j]=9)
for t in g h i j; do
  src=$W/train_fold0_v3$t.jsonl
  if [ "$REGEN_REAL" = 1 ]; then
    SF=""; [ $t = i ] || [ $t = j ] && SF="--struct_file $B/v12f_structs.json"
    run $TS $PY -W ignore ms2smiles/build_data.py --fold 0 --atom_counts --tag r3$t --seed ${SEED[$t]} --train_only --test_adducts --no_mass_filter $SF
    src=$W/train_fold0_r3$t.jsonl
  fi
  run $PY ms2smiles/add_instr.py --src $src --out $OUT/real_v3$t.jsonl
done

# 4. formula-first -> 50:50 canonical / random (seed 92 = chain2.sh)
run $TS $PY -W ignore ms2smiles/formula_first_rows.py $OUT/ff.jsonl $OUT/npex_i.jsonl $OUT/coconut_i.jsonl \
  $OUT/real_v3g.jsonl $OUT/real_v3h.jsonl $OUT/real_v3i.jsonl $OUT/real_v3j.jsonl
run 'N=$(wc -l < '$OUT'/ff.jsonl); '$TS' '$PY' -W ignore ms2smiles/canon_mix.py build --src '$OUT'/ff.jsonl --n $N --seed 92 --out '$OUT'/train.jsonl'
run 'echo "rows $(wc -l < '$OUT'/train.jsonl) (original 1,889,848)"'

# 5. training (NOT run here) = chain3.sh: MODEL=<mix2 checkpoint-129000> TRAIN=$OUT/train.jsonl VAL=work/ms2smiles/instr_v3/val_fold0_v3_500.jsonl
#    EPOCHS=1 LR=1e-5 BS=24 GC=false SAVE_STEPS=20000 EVAL_STEPS=10000 DTYPE=float32 BF16=true bash ms2smiles/train.sh
[ "$GO" = 1 ] || echo "(dry run: nothing executed; set GO=1 to run)"
