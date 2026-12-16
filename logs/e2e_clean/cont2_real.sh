#!/bin/bash
# (11-26 user "先把真实谱那部分准备起来") real rows for the next clean-0.8B continuation: the three NEW real draws v4x / v4y / v4z (seeds 31-33; already
# add_instr + 80 eV CE-fill + rule 13 + exclude_ab_v1 in redraw/) -> formula-first + 50:50 canonical / random (as real_more.sh) -> rule 15. P-cores 0-7 (GPU busy with sim_alt).
set -o pipefail; cd /home/ri/Dev/CASMI; O=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles/e2e_oldsim_v1; RD=$O/redraw; C=$O/cont2; PY=.venv/bin/python
stamp() { echo "$(TZ=Asia/Tokyo date '+%m-%d %H:%M:%S') $*"; }; trap 'stamp "FAILED at line $LINENO"' ERR; set -e
stamp "formula-first"; taskset -c 0-7 $PY -W ignore ms2smiles/formula_first_rows.py $C/ff_real.jsonl $RD/real_v4x_ce80_r13ab.jsonl $RD/real_v4y_ce80_r13ab.jsonl $RD/real_v4z_ce80_r13ab.jsonl 2>&1 | tail -1
N=$(wc -l < $C/ff_real.jsonl); stamp "canonical / random ($N rows)"; taskset -c 0-7 $PY -W ignore ms2smiles/canon_mix.py build --src $C/ff_real.jsonl --n $N --seed 131 --out $C/real_xyz.jsonl 2>&1 | tail -1
stamp "rule 15"; taskset -c 0-7 $PY ms2smiles/check_exclusion.py $C/real_xyz.jsonl
stamp "rows $(wc -l < $C/real_xyz.jsonl) | instrument lines: $(grep -o 'Instrument: [A-Za-z ]*' $C/real_xyz.jsonl | sort | uniq -c | sort -rn | head -4 | tr '\n' ' ')"
stamp "all done"
