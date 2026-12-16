#!/bin/bash
# (12-12 18:5x, user "队员忙，接手剩下的吧") cont2prod rebuild, kit README_ja section 3-1 (real spectra, CPU), seeds 41-43
set -e
cd /home/ri/Dev/CASMI
PY="taskset -c 0-7 .venv/bin/python"
C=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/cont2prod_own; K=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/team_yamada/cont2_prod_20261130
stamp() { echo "$(date '+%m-%d %H:%M:%S') $*"; }
for t in 41 42 43; do
  stamp "build_data p$t"
  $PY ms2smiles/build_data.py --struct_file $K/lists/struct_file_all.json --atom_counts --tag p$t --seed $t --train_only --test_adducts --ce_list --workers 8
  mv work/ms2smiles/train_fold0_p$t.jsonl $C/train_fold0_p$t.jsonl
  $PY ms2smiles/add_instr.py --src $C/train_fold0_p$t.jsonl --out $C/real_p$t.jsonl
  $PY ms2smiles/mix5_ce80.py $C/real_p$t.jsonl $C/real_p${t}_ce80.jsonl
  $PY $K/code/rule13_rows.py $C/real_p${t}_ce80.jsonl $C/real_p${t}_r13.jsonl
  wc -l $C/real_p${t}_r13.jsonl
done
stamp "formula_first + canon_mix"
$PY ms2smiles/formula_first_rows.py $C/ff_real.jsonl $C/real_p41_r13.jsonl $C/real_p42_r13.jsonl $C/real_p43_r13.jsonl
$PY ms2smiles/canon_mix.py build --src $C/ff_real.jsonl --n $(wc -l < $C/ff_real.jsonl) --seed 141 --out $C/real_prod.jsonl
wc -l $C/real_prod.jsonl
stamp "3-1 DONE"
