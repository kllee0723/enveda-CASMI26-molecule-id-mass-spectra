#!/bin/bash
# =====================================================================================================================
# RECONSTRUCTED 12-11 -- NOT BYTE-IDENTICAL. Best-effort rebuild of the mix2 training file (lost with the whole v13g_mix2 directory:
# run3.sh, train.jsonl, npex_i.jsonl, coconut_i.jsonl, exclude_ik14.json; deleted in the 11-27 HDD cleanup).
# See ms2smiles/REPRODUCE_E2E_MIX.md, section "mix2".
#
# Recipe sources:
#   - internal work log, item "v13g + sims + all real rows + instrument line, 2 epochs (= mix2)": from v13g step 100000; npex T>=0.5 GLACIER sims
#     1,019k rows + GLACIER-simulated COCONUT (395k structures) + all v13g real rows (v2g-v2j, 660k rows); instrument line (add_instr.py:
#     real rows by source instrument, sims "GLACIER"); LR 1e-5, BS 24, GC off, 2 epochs = 172,648 steps; val = work/ms2smiles/instr_v3.
#   - ms2smiles/v13g_npex05/run.sh (SURVIVES): the npex rows = cache_rows.py on sim_cache_npex (first 1,018,503 structures, all adducts,
#     eval keys excluded); its output v13g_npex05/rows.jsonl (1,018,503 rows) SURVIVES and is taken as mix2's npex block (most likely
#     reused as-is: built 11-08 22:08, mix2 started 11-09 00:28; tt_coverage.py names the mix2 files npex_i.jsonl / coconut_i.jsonl).
#   - internal work log, item "COCONUT simulation cache": sim_cache_coconut = 395k COCONUT structures not in the npex cache, 1.69M spectra,
#     "same layout and weight configuration" as sim_cache_npex (per-adduct GLACIER weights in config.json; both caches DELETED).
#   - logs/e2e_mix5/rows.sh: v13g_mix2/exclude_ik14.json had 2,091 keys -> rebuilt by build_exclude_ik14_mix2.py (verified).
#   - ms2smiles/v13g_train.sh (SURVIVES on the HDD): v2g/v2h = build_data.py --fold 0 --atom_counts --seed 6/7 --train_only;
#     v2i/v2j = same with seeds 8/9 and --struct_file v12f_structs.json. v2i/v2j SURVIVE in work/ms2smiles; v2g/v2h were deleted.
# Known differences from the original:
#   1. COCONUT block: the 11-08 cache (sim_cache_coconut) was deleted, but it can be regenerated. COCO_SRC=orig (default) re-simulates
#      it: config.json = the per-adduct weight map recovered from the 11-08 session record (state at 13:33 JST; when it was written only
#      adduct_[M+H]+ existed, base2 before and after, so the whole cache used this map); sim_cache.py prepare --source coconut is
#      deterministic and was re-run on 12-16: 394,792 structures (198,836 with N, 195,956 without), 1,688,601 planned spectra = the
#      original log. Remaining differences: GLACIER batch padding (mean cosine 0.9998 between runs) and the shard count (cache_rows.py
#      --workers must equal the simulation --workers; the original changed between 3 and 6 workers, which only reorders rows).
#      Cost: ~1.7M GLACIER spectra on one GPU (the original took 11-08 12:5x-15:17 JST); needs the four weight files in $B/magma_smoke.
#      COCO_SRC=v5final substitutes the later GLACIER C production simulation of the same set (sim3_v5final/coconut, plan v5) via
#      sim3_rows.py -- this is what the 12-11/12-16 rebuild used (different adduct/CE mix and spectra: the largest deviation of that run).
#   2. v2g/v2h must be re-drawn (--no_mass_filter: they predate the 11-11 precursor-mass contract); per-row content may differ if
#      build_data.py's sampling changed since 11-06 (git 24a1bcd is the closest committed version).
#   3. canon_mix.py --seed of mix2 is unknown (MIX_SEED placeholder); random SMILES spellings are unseeded (RDKit doRandom).
#   4. Whether mix2 re-ran cache_rows.py for npex instead of reusing v13g_npex05/rows.jsonl is not recorded.
# Expected size: 172,648 steps / 2 epochs x 24 = ~2,071,776 rows.
#
# Usage (COCO_SRC=orig|v5final|<cache dir>, SIMW=6): OUT=/new/dir bash ms2smiles/repro/build_mix2_data.sh (dry run) | GO=1 OUT=/new/dir bash ms2smiles/repro/build_mix2_data.sh
# =====================================================================================================================
set -euo pipefail
cd "$(dirname "$0")/../.."
B=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles; W=work/ms2smiles; PY=.venv/bin/python
OUT="${OUT:?set OUT to a new, empty directory}"; GO="${GO:-0}"; MIX_SEED="${MIX_SEED:-0}"; COCO_SRC="${COCO_SRC:-orig}"; SIMW="${SIMW:-6}"
TS="taskset -c 8-23"
case "$OUT" in "$B"/v13g_*) echo "refusing to write into an original run directory: $OUT"; exit 1;; esac
run() { echo "+ $*"; [ "$GO" = 1 ] && eval "$@" || true; }
[ "$GO" = 1 ] && { mkdir -p "$OUT"; [ ! -e "$OUT/train.jsonl" ] || { echo "$OUT/train.jsonl exists"; exit 1; }; }

run $PY ms2smiles/repro/build_exclude_ik14_mix2.py --out $OUT/exclude_ik14.json --check

# 1. npex-range sims (surviving cache_rows output of the same week), instrument line GLACIER, no heavy cut (introduced with mix3)
run $PY ms2smiles/add_instr.py --src $B/v13g_npex05/rows.jsonl --out $OUT/npex_i.jsonl --fixed GLACIER
# 2. COCONUT sims (see difference 1)
if [ "$COCO_SRC" = orig ]; then   # re-simulate the 11-08 cache with the recovered weight map
  C=$OUT/sim_cache_coconut; M=$B/magma_smoke
  run "mkdir -p $C && cat > $C/config.json <<EOF
{\"[M+H]+\": \"$M/base2/ft_base2.pt\", \"[M-H]-\": \"$M/base3/ft_base3.pt\", \"[M+CH2O2-H]-\": \"$M/base3/ft_base3.pt\",
 \"[M+Na]+\": \"$M/specialists/na/ft.pt\", \"[M+NH4]+\": \"$M/specialists/nh4_full/ft.pt\", \"[M+Cl]-\": \"$M/base2/ft_base2.pt\",
 \"[M+K]+\": \"$M/base3/ft_base3.pt\", \"[M+H-2H2O]+\": \"$M/base2/ft_base2.pt\", \"[M-2H2O+H]+\": \"$M/base2/ft_base2.pt\",
 \"[M-H2O+H]+\": \"$M/base2/ft_base2.pt\", \"[M-H2O-H]-\": \"$M/base2/ft_base2.pt\"}
EOF"
  run $PY -W ignore ms2smiles/sim_cache.py prepare $C --source coconut   # config.json written first, so prepare keeps it
  run 'test $(wc -l < '$C'/plan_sorted.jsonl) = 394792'
  run /home/ri/Dev/arc26/.venv/bin/python -W ignore ms2smiles/sim_cache.py run $C --workers $SIMW --idle 0   # GLACIER env (arc26); optional --pipe 4 --pipe_cpu 3
  run $TS $PY -W ignore ms2smiles/cache_rows.py $C --n 394792 --workers $SIMW --out $OUT/coconut_rows.jsonl --exclude_ik14 $OUT/exclude_ik14.json
elif [ "$COCO_SRC" = v5final ]; then
  run $TS $PY -W ignore ms2smiles/sim3_rows.py $B/sim3_v5final/coconut --out $OUT/coconut_rows.jsonl --exclude_ik14 $OUT/exclude_ik14.json --seed 1
else   # COCO_SRC=<sim_cache dir>: an already simulated 11-08-style cache, rows as v13g_npex05
  run 'NC=$(wc -l < '$COCO_SRC'/plan_sorted.jsonl); '$TS' '$PY' -W ignore ms2smiles/cache_rows.py '$COCO_SRC' --n $NC --workers 6 --out '$OUT'/coconut_rows.jsonl --exclude_ik14 '$OUT'/exclude_ik14.json'
fi
run $PY ms2smiles/add_instr.py --src $OUT/coconut_rows.jsonl --out $OUT/coconut_i.jsonl --fixed GLACIER

# 3. real rows v2g..v2j (v13g's four draws) + instrument line
for t in g h; do
  s=$([ $t = g ] && echo 6 || echo 7)
  run $TS $PY -W ignore ms2smiles/build_data.py --fold 0 --atom_counts --tag r2$t --seed $s --train_only --no_mass_filter
  run $PY ms2smiles/add_instr.py --src $W/train_fold0_r2$t.jsonl --out $OUT/real_v2$t.jsonl
done
for t in i j; do run $PY ms2smiles/add_instr.py --src $W/train_fold0_v2$t.jsonl --out $OUT/real_v2$t.jsonl; done

# 4. formula-first -> 50:50 canonical / random
run $TS $PY -W ignore ms2smiles/formula_first_rows.py $OUT/ff.jsonl $OUT/npex_i.jsonl $OUT/coconut_i.jsonl \
  $OUT/real_v2g.jsonl $OUT/real_v2h.jsonl $OUT/real_v2i.jsonl $OUT/real_v2j.jsonl
run 'N=$(wc -l < '$OUT'/ff.jsonl); '$TS' '$PY' -W ignore ms2smiles/canon_mix.py build --src '$OUT'/ff.jsonl --n $N --seed '$MIX_SEED' --out '$OUT'/train.jsonl'
run 'echo "rows $(wc -l < '$OUT'/train.jsonl) (original ~2,071,776)"'

# 5. training (NOT run here): MODEL=$B/eval_ckpts/q08b_v13g_100000 TRAIN=$OUT/train.jsonl VAL=work/ms2smiles/instr_v3/val_fold0_v3_500.jsonl
#    EPOCHS=2 LR=1e-5 BS=24 GC=false DTYPE=float32 BF16=true bash ms2smiles/train.sh ; the submitted mix2 = checkpoint-129000 (run stopped
#    at 129k of 172,648 steps, ~1.49 epochs; cosine schedule over 2 epochs, so LR had not fully decayed).
[ "$GO" = 1 ] || echo "(dry run: nothing executed; set GO=1 to run)"
