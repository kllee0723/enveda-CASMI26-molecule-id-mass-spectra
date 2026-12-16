#!/bin/bash
# v10 data: every spectrum and peak re-drawn, COCONUT in the current spec (sim_coconut_raw), then v10_train.sh
cd /home/ri/Dev/CASMI
B=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles; H=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/pubchem_np; D=$B/v10_data
PY=.venv/bin/python
T="--no_mapper --h2o_frac 0 --na_keep 1.0 --policy work/ms2smiles/adduct_policy.json --tims_ces --seed 2"
echo "$(TZ=Asia/Tokyo date +%T) real rows"
$PY ms2smiles/build_data.py --fold 0 --atom_counts --tag v2c --seed 2 --train_only 2>&1 | tail -1 &
$PY ms2smiles/build_data.py --fold 0 --atom_counts --tag v2d --seed 3 --train_only 2>&1 | tail -1 &
wait
[ -s work/ms2smiles/train_fold0_v2c.jsonl ] && [ -s work/ms2smiles/train_fold0_v2d.jsonl ] || { echo "data failed: real"; exit 1; }
echo "$(TZ=Asia/Tokyo date +%T) sim rows"
$PY ms2smiles/build_sim_rows.py --src_dir $H/sim2 --out $D/sim2_s2.jsonl --workers 12 $T 2>&1 | tail -1 &
$PY ms2smiles/build_sim_rows.py --src_dir $H/sim1raw --out $D/sim1raw_s2.jsonl --workers 12 $T 2>&1 | tail -1 &
$PY ms2smiles/build_sim_rows.py --src_dir $B/sim_coconut_raw --out $D/coconut_s2.jsonl --workers 4 $T 2>&1 | tail -1 &
wait
for f in sim2_s2 sim1raw_s2 coconut_s2; do [ -s $D/$f.jsonl ] || { echo "data failed: $f"; exit 1; }; done
echo "$(TZ=Asia/Tokyo date +%T) formula first"
$PY ms2smiles/formula_first_rows.py $D/all_ff.jsonl work/ms2smiles/train_fold0_v2c.jsonl work/ms2smiles/train_fold0_v2d.jsonl $D/coconut_s2.jsonl $D/sim2_s2.jsonl $D/sim1raw_s2.jsonl 2>&1 | tail -1 || { echo "data failed: ff"; exit 1; }
N=$(wc -l < $D/all_ff.jsonl); echo "rows $N"
$PY ms2smiles/canon_mix.py build --src $D/all_ff.jsonl --n $N --seed 21 --out $B/train_v10_mix.jsonl 2>&1 | tail -1 || { echo "data failed: mix"; exit 1; }
wc -l work/ms2smiles/train_fold0_v2c.jsonl work/ms2smiles/train_fold0_v2d.jsonl $D/*_s2.jsonl $D/all_ff.jsonl $B/train_v10_mix.jsonl
echo "$(TZ=Asia/Tokyo date +%T) data done"
exec bash $B/v10_train.sh
