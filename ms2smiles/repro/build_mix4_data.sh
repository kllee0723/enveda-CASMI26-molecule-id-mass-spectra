#!/bin/bash
# =====================================================================================================================
# RECONSTRUCTED 12-11 -- NOT BYTE-IDENTICAL. Best-effort rebuild of the mix4 training file (lost: v13g_mix4/train.jsonl,
# 1,885,337 rows; its chain script logs/e2e_mix4/run.sh and real_rows.sh were deleted in the 11-27 HDD cleanup).
# See ms2smiles/REPRODUCE_E2E_MIX.md, section "mix4".
#
# Recipe sources (cited, in priority order):
#   - internal work log, item "e2e mix4 = mix3 base + 1 pass" (11-12 23:40 .. 11-13 08:16): chain = sim3_v5_assemble.py ->
#     sim3_rows.py -> ">500 Da 18 %" -> GLACIER instrument line -> real rows v4g-v4j (--test_adducts --ce_list, real_rows.sh) ->
#     formula-first -> 50:50 canonical/random -> train from mix3 checkpoint-78744; "1.885M rows (npex sims 919k + COCONUT 323k + 4 real draws)".
#   - logs/e2e_mix5/rows.sh (11-17), written as "mix4 format ... heavy_cut.py as mix4 ... mix4's four draws v4g..v4j": the same
#     block order, heavy-cut seeds (npex 1, COCONUT 2) and exclusion list (v13g_mix2/exclude_ik14.json) as reused here.
#   - ms2smiles/sim3_rows.py docstring ("e2e training rows for mix4"), default --seed 1 (mix5 explicitly switched to "a new seed 21").
#   - logs/e2e_mix5/rows.out: real_v4g/h/i/j = 257,930 / 257,927 / 63,556 / 63,554 rows = the surviving work/ms2smiles/train_fold0_v4*.jsonl.
# Known differences from the original (why it is not byte-identical):
#   1. canon_mix.py --seed of mix4 is not recorded: MIX_SEED below is a placeholder (mix3 used 92, mix5 94).
#   2. sim3_rows.py gained options on 11-17 (--part/--keep_ik14/--test_adducts/--instr); with the defaults used here the row logic
#      is believed unchanged, but random SMILES come from RDKit's unseeded doRandom, so answer spellings differ run to run.
#   3. heavy_cut.py is the reconstructed copy (ms2smiles/repro/heavy_cut.py == heavy_cut2.py logic at share 0.18).
#   4. The exclusion list is rebuilt by build_exclude_ik14_mix2.py (verified set-identical to the surviving 2,091-key copy).
# Expected counts (original): sims npex ~919k + COCONUT ~323k, real 642,967, total 1,885,337 rows, ~1.197M rows with merged spectra.
#
# Usage (default is a DRY RUN that only prints the commands; nothing is written):
#   OUT=/path/to/new_dir bash ms2smiles/repro/build_mix4_data.sh            # print the plan
#   GO=1 OUT=/path/to/new_dir bash ms2smiles/repro/build_mix4_data.sh       # execute (CPU only, cores 8-23, ~1 h, ~12 GB)
#   REGEN_REAL=1 ... also re-draws the four real files with build_data.py under NEW tags (r4g..r4j) instead of reading v4g..v4j.
# Never writes into the original v13g_mix* directories or over work/ms2smiles/train_fold0_v4*.jsonl.
# =====================================================================================================================
set -euo pipefail
cd "$(dirname "$0")/../.."
B=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles; W=work/ms2smiles; PY=.venv/bin/python
OUT="${OUT:?set OUT to a new, empty directory}"; GO="${GO:-0}"; REGEN_REAL="${REGEN_REAL:-0}"
SIM_SEED="${SIM_SEED:-1}"; MIX_SEED="${MIX_SEED:-0}"   # MIX_SEED: original value unknown (placeholder)
TS="taskset -c 8-23"
case "$OUT" in "$B"/v13g_mix*) echo "refusing to write into an original run directory: $OUT"; exit 1;; esac
run() { echo "+ $*"; [ "$GO" = 1 ] && eval "$@" || true; }
[ "$GO" = 1 ] && { mkdir -p "$OUT"; [ ! -e "$OUT/train.jsonl" ] || { echo "$OUT/train.jsonl exists"; exit 1; }; }

# 0. eval exclusion list (eval v3 + eval v4 holdout InChIKey first blocks, 2,091 keys)
run $PY ms2smiles/repro/build_exclude_ik14_mix2.py --out $OUT/exclude_ik14.json --check

# 1. simulated rows: GLACIER C production (ft_C_prod.pt), acquisition plan v5, stores assembled by sim3_v5_assemble.py (present on the HDD)
for k in npex coconut; do
  run $TS $PY -W ignore ms2smiles/sim3_rows.py $B/sim3_v5final/$k --out $OUT/${k}_rows.jsonl --exclude_ik14 $OUT/exclude_ik14.json --seed $SIM_SEED
done
# 2. > 500 Da down-sampled to 18 % (seed 1 npex, 2 COCONUT as in mix5 rows.sh), instrument line "GLACIER"
i=1; for k in npex coconut; do
  run $PY ms2smiles/repro/heavy_cut.py $OUT/${k}_rows.jsonl $OUT/${k}_cut.jsonl $i 0.18; i=$((i + 1))
  run $PY ms2smiles/add_instr.py --src $OUT/${k}_cut.jsonl --out $OUT/${k}_i.jsonl --fixed GLACIER
done

# 3. real rows: build_data.py seeds 6-9 (v4g/v4h all non-fold-0 structures, v4i/v4j fold-0 top-up = v12f_structs.json), 10 test adducts,
#    CE lists for merged spectra, per-element atom counts; then the instrument line from meta.parquet (deterministic)
declare -A SEED=([g]=6 [h]=7 [i]=8 [j]=9)
for t in g h i j; do
  src=$W/train_fold0_v4$t.jsonl
  if [ "$REGEN_REAL" = 1 ]; then
    SF=""; [ $t = i ] || [ $t = j ] && SF="--struct_file $B/v12f_structs.json"
    run $TS $PY -W ignore ms2smiles/build_data.py --fold 0 --atom_counts --tag r4$t --seed ${SEED[$t]} --train_only --test_adducts --ce_list $SF
    src=$W/train_fold0_r4$t.jsonl
  fi
  run $PY ms2smiles/add_instr.py --src $src --out $OUT/real_v4$t.jsonl
done

# 4. formula-first (deterministic shuffle, seed 29 inside the script) -> 50:50 canonical / random SMILES
run $TS $PY -W ignore ms2smiles/formula_first_rows.py $OUT/ff.jsonl $OUT/npex_i.jsonl $OUT/coconut_i.jsonl \
  $OUT/real_v4g.jsonl $OUT/real_v4h.jsonl $OUT/real_v4i.jsonl $OUT/real_v4j.jsonl
run 'N=$(wc -l < '$OUT'/ff.jsonl); '$TS' '$PY' -W ignore ms2smiles/canon_mix.py build --src '$OUT'/ff.jsonl --n $N --seed '$MIX_SEED' --out '$OUT'/train.jsonl'
run 'echo "rows $(wc -l < '$OUT'/train.jsonl) (original 1,885,337) | merged-spectrum rows $(grep -c "eV (merged)" '$OUT'/train.jsonl) (original ~1,197,000)"'

# 5. training (NOT run by this script): mix3 checkpoint-78744 + 1 epoch, as v13g_mix4/out/v0-20261113-033303/args.json
echo "# train: MODEL=<mix3 checkpoint-78744> TRAIN=$OUT/train.jsonl VAL=$W/instr_v3ce/val_fold0_v3_500.jsonl EPOCHS=1 LR=1e-5 BS=24 GC=false LAZY=false \\"
echo "#        SAVE_STEPS=20000 EVAL_STEPS=10000 DTYPE=float32 BF16=true OUT=<dir> bash ms2smiles/train.sh"
[ "$GO" = 1 ] || echo "(dry run: nothing executed; set GO=1 to run)"
