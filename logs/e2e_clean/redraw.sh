#!/bin/bash
# (11-25 user "同样的1万步数据，只保留smiles，谱全部重新抽，先准备数据") re-drawn spectra for noise_ab/raw.jsonl (redraw_splice.py): real = new full draw v4x (seed 31,
# same pipeline as real_more.sh: build_data -> add_instr -> mix5_ce80 -> rule 13 + exclude_ab_v1), sim = sim3_rows seed 161 on each structure's own store
# (only the needed structures) -> splice the spectrum lines into the rows (header + answer kept) -> noise_ab/redraw.jsonl + rule 15. CPU cores 8-23, NO training.
set -o pipefail; cd /home/ri/Dev/CASMI; B=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles; O=$B/e2e_oldsim_v1; RD=$O/redraw; R=work/ms2smiles; PY=.venv/bin/python
stamp() { echo "$(TZ=Asia/Tokyo date '+%m-%d %H:%M:%S') $*"; }; trap 'stamp "FAILED at line $LINENO"' ERR; set -e
declare -A SRC=([npex]=$B/sim3_v5final/npex [ext2m]=$B/sim_ext2m/final [coconut]=$B/sim3_v5final/coconut [nbr]=$B/sim_coconut_nbr/final \
  [nbr07]=$B/sim_coconut_nbr07/final [nbr50]=$B/sim_coconut_nbr50/final [ext3m]=$B/sim_ext3m/final)
stamp "1 prep"; taskset -c 8-23 $PY -W ignore ms2smiles/redraw_splice.py prep
stamp "2 real draw v4x (seed 31) + sim re-draws (seed 161), in parallel"
taskset -c 8-13 $PY ms2smiles/build_data.py --fold 0 --atom_counts --tag v4x --seed 31 --train_only --test_adducts --ce_list --workers 6 > $RD/real_v4x.build.log 2>&1 &
pids=($!); c=14
for k in npex ext2m coconut nbr nbr07 nbr50 ext3m; do
  taskset -c $c $PY -W ignore ms2smiles/sim3_rows.py ${SRC[$k]} --out $RD/${k}_rows.jsonl --keep_ik14 $RD/keep_$k.json --seed 161 > $RD/${k}_rows.log 2>&1 &
  pids+=($!); c=$((c + 1)); done
for s in 0 1 2 3; do taskset -c $c $PY -W ignore ms2smiles/sim3_rows.py $B/sim_pcnp/final_s$s --out $RD/pcnp_rows_s$s.jsonl --keep_ik14 $RD/keep_pcnp.json --seed 162 > $RD/pcnp_rows_s$s.log 2>&1 &
  pids+=($!); c=$((c + 1)); [ $c -gt 23 ] && c=14; done
for p in "${pids[@]}"; do wait $p; done
cat $RD/pcnp_rows_s[0-3].jsonl > $RD/pcnp_rows.jsonl; for k in npex ext2m coconut nbr nbr07 nbr50 ext3m pcnp; do echo "$k: $(wc -l < $RD/${k}_rows.jsonl) rows"; done; tail -1 $RD/real_v4x.build.log
stamp "3 real: instrument line + 80 eV blocks + rule 13 / exclude_ab_v1"
taskset -c 8-23 $PY ms2smiles/add_instr.py --src $R/train_fold0_v4x.jsonl --out $RD/real_v4x.jsonl | tail -1
taskset -c 8-23 $PY ms2smiles/mix5_ce80.py $RD/real_v4x.jsonl $RD/real_v4x_ce80.jsonl
taskset -c 8-23 $PY - <<'PY'
import json, re
from multiprocessing import Pool
from rdkit import Chem, RDLogger
RD = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles/e2e_oldsim_v1/redraw'
EX = set(json.load(open('/home/ri/Dev/CASMI/work/ms2smiles/eval_v4/exclude_ab_v1.json'))); rx = re.compile(r'^(.*: )<spec>(.*)</spec>$')
def ik(s):
    RDLogger.DisableLog('rdApp.*'); m = Chem.MolFromSmiles(s)
    try: return Chem.MolToInchiKey(m)[:14] if m else None
    except Exception: return None
L = open(f'{RD}/real_v4x_ce80.jsonl').readlines()
with Pool(14) as p: K = p.map(ik, [json.loads(l)['messages'][-1]['content'].strip().split('\n')[-1] for l in L], chunksize=2000)
n = dk = drop = 0
with open(f'{RD}/real_v4x_ce80_r13ab.jsonl', 'w') as fo:
    for l, k in zip(L, K):
        if k is None or k in EX: drop += 1; continue
        r = json.loads(l); lines = []
        for line in r['messages'][1]['content'].split('\n'):
            m = rx.match(line)
            if m:
                s = json.loads(m.group(2)); pk = [q for q in s['pk'] if q[0] <= s['p'] + 2.0]; dk += len(s['pk']) - len(pk)
                if not pk: continue
                s['pk'] = pk; line = m.group(1) + '<spec>' + json.dumps(s, separators=(',', ':')) + '</spec>'
            lines.append(line)
        if not any(x.endswith('</spec>') for x in lines): drop += 1; continue
        r['messages'][1]['content'] = '\n'.join(lines); fo.write(json.dumps(r, ensure_ascii=False) + '\n'); n += 1
print('v4x rows', n, '| dropped (exclude_ab_v1 / no key / empty)', drop, '| peaks > precursor + 2 Da removed', dk, flush=True)
PY
stamp "4 splice"; taskset -c 8-23 $PY -W ignore ms2smiles/redraw_splice.py splice
stamp "5 rule 15"; taskset -c 8-23 $PY ms2smiles/check_exclusion.py $O/noise_ab/redraw.jsonl
stamp "all done"
