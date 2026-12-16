#!/bin/bash
# RECONSTRUCTED, NOT THE ORIGINAL COMMAND (chain of the original mce scripts; syntax-checked only, never run).
# Stages 9-11 of ms2smiles/REPRODUCE_GLACIER.md: merged-collision-energy GLACIER, mode C (set Transformer), then the shipped production weights.
#   9  mce3/ft_C.pt      ORIGINAL $M/mce3/run_c.sh : init e6, rows = mce/ (mce_make_data.py, 640,000 e6 rows + CE lists, npex C once)
#                        + 120,000 synthetic enveda merged rows (mce_synth.py 120000; train_extra = synth rows without the npexC ones [I]: synth.log
#                        120,519 rows of which 519 npexC, train_C.log "extra rows 120000"), mode C, 40,000 steps, LR 2.5e-5, bs 16
#   10 mce4/ft_C.pt      ORIGINAL $M/mce4/run.sh   : init mce3/ft_C.pt, rows = mce4_make_data.py (whole e6 pool + envrest_ok, CE lists) + npex C once
#                        + 320,520 synthetic enveda merged rows (mce_synth.py 320520 -> 106,840 per pair [20,40]/[20,60]/[40,60]), mode C,
#                        LR 2.5e-5, bs 16, 6 workers, ORIGINAL STOP = wall-clock budget 5.5 h at step 193,017 (GAP G1). Here: --steps 193017, no --hours.
#   11 mce4/prod/ft_C_prod.pt ORIGINAL $M/mce4/prod/run.sh : mce_prod_build.py (npex A+B+C x20 + equal replay = 46,920 rows), 2,932 steps, LR 1e-5, bs 16
# The data scripts hard-code $M (and mce_prod_build.py writes into $M/mce4/prod): they are copied into $OUT_ROOT/code with $M rewritten to $OUT_ROOT.
# npex A / B MAGMA labels for the production step ($M/prod_e6/a_all.jsonl, $M/npex_b35/b_all.jsonl; made by $M/prod_e6/label_a.py and
# $M/npex_b35/label_b.py, HDD only) are COPIED, not relabelled. Same for the held-out eval rows logs/npex_spec_sim/merged_ce/rows.jsonl.
# Reference: sha256 of the shipped file = $FT_C_PROD_SHA256. A rebuild will NOT match it bit for bit (gaps G1, G2); compare the final EVAL line of
# train_C.log with the original ($M/mce4/train_C.log: "tims single 0.7848 (n=819) ... npex single 0.6475 (n=477)").
. "$(dirname "$0")/00_env.sh"
O=$OUT_ROOT; C=$O/code; mkdir -p $C $O/mce $O/mce3 $O/mce4/prod $O/prod_e6 $O/npex_b35
need $O/e6/train.jsonl $O/e6/ft_e6.pt $O/pool5/envrest_ok.jsonl $M/prod_e6/a_all.jsonl $M/npex_b35/b_all.jsonl logs/npex_spec_sim/merged_ce/rows.jsonl
ln -sf $O/ft_full/train_npex.jsonl $O/e6/train_npex.jsonl
cp $M/prod_e6/a_all.jsonl $O/prod_e6/; cp $M/npex_b35/b_all.jsonl $O/npex_b35/
for f in mce_make_data.py mce4_make_data.py mce_synth.py mce_prod_build.py; do
  sed -e "s#/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles/magma_smoke#$O#g" ms2smiles/$f > $C/$f
done
for f in ms2smiles/*.py; do b=$(basename $f); [ -e $C/$b ] || ln -s $REPO/$f $C/$b; done
TM="taskset -c 0-7 $PY_ARC -W ignore ms2smiles/glacier_ft_mce.py"

stamp "9a mce rows (640,000 of e6 + npex C once + eval rows)"
PYTHONPATH=$C taskset -c 8-23 $PY_VENV -W ignore $C/mce_make_data.py 640000 > $O/mce/make_data.log 2>&1
stamp "9b synthetic merged rows for mce3"
SYNTH_OUT=$O/mce3 PYTHONPATH=$C taskset -c 8-23 $PY_VENV -W ignore $C/mce_synth.py 120000 > $O/mce3/synth.log 2>&1
# [I] train_extra = synthetic rows of the enveda groups only (npexC synthetic rows left out, rule 10 / run_c.sh header). Synthetic row
# names are 'S' + '_'.join(parquet rows of the merged singles); the library of the first parquet row tells enveda-180 from npex.
cp $O/mce3/synth.jsonl $O/mce3/train_extra.jsonl
$PY_VENV - $O/mce3/train_extra.jsonl <<'PY'
import json, sys, pyarrow.parquet as pq
lib = pq.read_table('data/train.parquet', columns=['ingest_lib']).column(0).to_pylist(); f = sys.argv[1]
rows = [l for l in open(f) if lib[int(json.loads(l)['name'][1:].split('_')[0])] == 'enveda-180']
open(f, 'w').writelines(rows); print('train_extra enveda rows', len(rows))   # original: 120,000
PY
for f in train.jsonl train_npex.jsonl eval.jsonl; do ln -sf $O/mce/$f $O/mce3/$f; done
stamp "9c mce3 mode C (40,000 steps)"
$TM $O/mce3 --mode C --init $O/e6/ft_e6.pt --steps 40000 --lr 2.5e-5 --bs 16 --eval_every 2500 --workers 5 --out ft_C.pt > $O/mce3/train_C.log 2>&1

stamp "10a mce4 rows (whole e6 pool + envrest_ok, CE lists) + synthetic rows"
PYTHONPATH=$C taskset -c 8-23 $PY_VENV -W ignore $C/mce4_make_data.py > $O/mce4/make_data.log 2>&1
SYNTH_OUT=$O/mce4 PYTHONPATH=$C taskset -c 8-23 $PY_VENV -W ignore $C/mce_synth.py 320520 > $O/mce4/synth.log 2>&1
cp $O/mce4/synth.jsonl $O/mce4/train_extra.jsonl
$PY_VENV - $O/mce4/train_extra.jsonl <<'PY'
import json, sys, pyarrow.parquet as pq
lib = pq.read_table('data/train.parquet', columns=['ingest_lib']).column(0).to_pylist(); f = sys.argv[1]
rows = [l for l in open(f) if lib[int(json.loads(l)['name'][1:].split('_')[0])] == 'enveda-180']
open(f, 'w').writelines(rows); print('train_extra enveda rows', len(rows))   # original: 320,520
PY
ln -sf $O/mce/eval.jsonl $O/mce4/eval.jsonl
stamp "10b mce4 mode C (original: 5.5 h budget, stopped at step 193,017; here a fixed step count)"
$TM $O/mce4 --mode C --init $O/mce3/ft_C.pt --steps 193017 --lr 2.5e-5 --bs 16 --eval_every 10000 --workers 6 --out ft_C.pt > $O/mce4/train_C.log 2>&1

stamp "11a production rows (npex A+B+C x20 + equal replay)"
PYTHONPATH=$C taskset -c 8-23 $PY_VENV -W ignore $C/mce_prod_build.py > $O/mce4/prod_build.log 2>&1; cat $O/mce4/prod_build.log
N=$(( $(wc -l < $O/mce4/prod/train.jsonl) / 16 )); stamp "11b production training: $N steps (original 2,932)"
$TM $O/mce4/prod --mode C --init $O/mce4/ft_C.pt --steps $N --lr 1e-5 --bs 16 --eval_every $N --workers 6 --out ft_C_prod.pt > $O/mce4/prod/train_C.log 2>&1
sha256sum $O/mce4/prod/ft_C_prod.pt; echo "shipped reference: $FT_C_PROD_SHA256 (bit identity NOT expected)"
stamp "all done"
