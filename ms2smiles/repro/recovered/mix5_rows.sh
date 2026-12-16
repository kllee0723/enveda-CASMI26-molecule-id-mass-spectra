#!/bin/bash
# (11-17 user "生成 ① 的训练行" + "coconut和300万都需要用新的模拟，还需要加入80ev。使用mix4格式") 0.8B training rows, mix4 format, NO training here.
# Simulated (all GLACIER C production ft_C_prod.pt, the newest): npex tier T>=0.5 + COCONUT (sim3_v5final, as mix4) + sim_ext2m + sim_ext3m, rows redrawn
# with a new seed (sim3_rows.py defaults = mix4 format: <= 4 spectra, 32 peaks, linear, all adducts, no instrument line -> add_instr GLACIER),
# > 500 Da cut to 18 % (heavy_cut.py as mix4). Excluded: v13g_mix2 eval keys + simtest (local_eval/simtest) + v4ab answers (raw InChIKey-14).
# Real: mix4's four draws v4g..v4j (--test_adducts --ce_list, timsTOF instrument line) + 80 eV CE-fill blocks (mix5_ce80.py). Then formula-first + 50:50 canonical/random.
# CPU only, E-cores 8-23 (v8 training on the GPU is untouched).
set -o pipefail
cd /home/ri/Dev/CASMI
B=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles; O=$B/v13g_mix5; PY=.venv/bin/python; L=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/local_eval
stamp() { echo "$(TZ=Asia/Tokyo date '+%m-%d %H:%M:%S') $*"; }
trap 'stamp "FAILED at line $LINENO"' ERR
set -e; mkdir -p $O
stamp "exclusion list"
$PY - <<EOF
import json, pandas as pd
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')
ex = set(json.load(open('$B/v13g_mix2/exclude_ik14.json'))); n0 = len(ex)
for f in ('$L/simtest/answers.csv', '$L/v4ab/answers.csv'):
    a = pd.read_csv(f); ex |= set(a.inchikey14)
    for s in a.smiles:
        m = Chem.MolFromSmiles(s)
        if m is not None: ex.add(Chem.MolToInchiKey(m)[:14])
json.dump(sorted(ex), open('$O/exclude_ik14.json', 'w')); print(f'exclude keys {n0} -> {len(ex)}')
EOF
declare -A SRC=([npex]=$B/sim3_v5final/npex [coconut]=$B/sim3_v5final/coconut [ext2m]=$B/sim_ext2m/final [ext3m]=$B/sim_ext3m/final)
stamp "sim rows (4 stores x 4 parts, cores 8-23)"
c=8; pids=()
for k in npex coconut ext2m ext3m; do for p in 0 1 2 3; do
  taskset -c $c $PY -W ignore ms2smiles/sim3_rows.py ${SRC[$k]} --out $O/${k}_rows_$p.jsonl --exclude_ik14 $O/exclude_ik14.json --seed 21 --part $p/4 > $O/${k}_rows_$p.log 2>&1 &
  pids+=($!); c=$((c + 1)); done; done
for p in "${pids[@]}"; do wait $p; done
for k in npex coconut ext2m ext3m; do cat $O/${k}_rows_[0-3].jsonl > $O/${k}_rows.jsonl; echo "$k: $(wc -l < $O/${k}_rows.jsonl) rows | $(tail -1 $O/${k}_rows_0.log | cut -c1-200)"; done
stamp "heavy cut + instrument line"
i=1; for k in npex coconut ext2m ext3m; do
  $PY $B/v13g_mix3/heavy_cut.py $O/${k}_rows.jsonl $O/${k}_cut.jsonl $i; i=$((i + 1))
  $PY ms2smiles/add_instr.py --src $O/${k}_cut.jsonl --out $O/${k}_i.jsonl --fixed GLACIER | tail -1; done
stamp "real rows + 80 eV"
for t in v4g v4h v4i v4j; do taskset -c 8-23 $PY ms2smiles/mix5_ce80.py $B/v13g_mix4/real_$t.jsonl $O/real_${t}_ce80.jsonl & done; wait
stamp "formula-first"
taskset -c 8-23 $PY -W ignore ms2smiles/formula_first_rows.py $O/ff.jsonl $O/npex_i.jsonl $O/coconut_i.jsonl $O/ext2m_i.jsonl $O/ext3m_i.jsonl \
  $O/real_v4g_ce80.jsonl $O/real_v4h_ce80.jsonl $O/real_v4i_ce80.jsonl $O/real_v4j_ce80.jsonl 2>&1 | tail -1
N=$(wc -l < $O/ff.jsonl); taskset -c 8-23 $PY -W ignore ms2smiles/canon_mix.py build --src $O/ff.jsonl --n $N --seed 94 --out $O/train.jsonl 2>&1 | tail -1
stamp "rows $N | merged-spectrum rows $(grep -c 'eV (merged)' $O/train.jsonl) | 80 eV blocks $(grep -c ' 80 eV: <spec>' $O/train.jsonl) | steps at bs 24 $((N / 24))"
stamp "all done"
