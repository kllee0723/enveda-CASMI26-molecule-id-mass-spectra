#!/bin/bash
# (11-17 user "用 30%和 (c) 先生成数据，不要训练。旧的删除") redo rows.sh from the heavy cut on: > 500 Da share 0.30 for all four simulated sources; outputs *_c30 / ff30 / train30.
set -o pipefail; cd /home/ri/Dev/CASMI
B=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles; O=$B/v13g_mix5; PY=.venv/bin/python
stamp() { echo "$(TZ=Asia/Tokyo date '+%m-%d %H:%M:%S') $*"; }
trap 'stamp "FAILED at line $LINENO"' ERR; set -e

stamp "heavy cut 0.30 + instrument line"
i=1; for k in npex coconut ext2m ext3m; do
  $PY ms2smiles/heavy_cut2.py $O/${k}_rows.jsonl $O/${k}_c30.jsonl $i 0.30; i=$((i + 1))
  $PY ms2smiles/add_instr.py --src $O/${k}_c30.jsonl --out $O/${k}_i30.jsonl --fixed GLACIER | tail -1; done
stamp "formula-first"
taskset -c 8-23 $PY -W ignore ms2smiles/formula_first_rows.py $O/ff30.jsonl $O/npex_i30.jsonl $O/coconut_i30.jsonl $O/ext2m_i30.jsonl $O/ext3m_i30.jsonl \
  $O/real_v4g_ce80.jsonl $O/real_v4h_ce80.jsonl $O/real_v4i_ce80.jsonl $O/real_v4j_ce80.jsonl 2>&1 | tail -1
N=$(wc -l < $O/ff30.jsonl); taskset -c 8-23 $PY -W ignore ms2smiles/canon_mix.py build --src $O/ff30.jsonl --n $N --seed 94 --out $O/train30.jsonl 2>&1 | tail -1
stamp "rows $N | merged-spectrum rows $(grep -c 'eV (merged)' $O/train30.jsonl) | 80 eV blocks $(grep -c ' 80 eV: <spec>' $O/train30.jsonl) | steps at bs 24 $((N / 24))"
stamp "all done"
