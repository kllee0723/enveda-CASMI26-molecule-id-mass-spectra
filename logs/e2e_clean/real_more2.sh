#!/bin/bash
# (11-23 user "现有数据先训1epoch，同时追加抽取真实谱，下一个epoch时增加") FOUR more FULL real-spectrum draws (user 11-23 "0.8b第二段的真实谱再加4次抽取": seeds 12-15, tags v4m..v4p,
# fold 0 train_only, 10 test adducts, CE lists) -> timsTOF instrument line (add_instr) -> 80 eV CE-fill blocks (mix5_ce80.py) -> rule 13 (peaks above
# precursor + 2 Da dropped) + exclude_ab_v1 (A/B + neighbours) out -> formula-first + 50:50 canonical / random -> rule 15 check ->
# epoch-2 data = e2e_oldsim_v1/train.jsonl + these rows, shuffled (train_ep2.jsonl). CPU only (cores 14-23).
set -o pipefail; cd /home/ri/Dev/CASMI; B=/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles; O=$B/e2e_oldsim_v1; R=work/ms2smiles; PY=".venv/bin/python"
stamp() { echo "$(TZ=Asia/Tokyo date '+%m-%d %H:%M:%S') $*"; }; trap 'stamp "FAILED at line $LINENO"' ERR; set -e
stamp "1 draws v4m..v4p (seeds 12-15)"
pids=(); c=14; for x in v4m:12 v4n:13 v4o:14 v4p:15; do t=${x%%:*}; sd=${x#*:}
  taskset -c $c-$((c+1)) $PY ms2smiles/build_data.py --fold 0 --atom_counts --tag $t --seed $sd --train_only --test_adducts --ce_list --workers 2 > $O/real_$t.build.log 2>&1 &
  pids+=($!); c=$((c+2)); done
for p in "${pids[@]}"; do wait $p; done; for t in v4m v4n v4o v4p; do tail -1 $O/real_$t.build.log; done
stamp "2 instrument lines + 80 eV blocks"
for t in v4m v4n v4o v4p; do taskset -c 14-23 $PY ms2smiles/add_instr.py --src $R/train_fold0_$t.jsonl --out $O/real_$t.jsonl | tail -1; done
for t in v4m v4n v4o v4p; do taskset -c 14-23 $PY ms2smiles/mix5_ce80.py $O/real_$t.jsonl $O/real_${t}_ce80.jsonl & done; wait
stamp "3 rule 13 + exclude_ab_v1"
taskset -c 14-23 $PY - <<'PY'
import json, re
from multiprocessing import Pool
from rdkit import Chem, RDLogger
O = '/media/ri/8addb569-702e-46f9-8402-76a18d68940e/casmi/ms2smiles/e2e_oldsim_v1'
EX = set(json.load(open('/home/ri/Dev/CASMI/work/ms2smiles/eval_v4/exclude_ab_v1.json'))); rx = re.compile(r'^(.*: )<spec>(.*)</spec>$')
def ik(s):
    RDLogger.DisableLog('rdApp.*'); m = Chem.MolFromSmiles(s)
    try: return Chem.MolToInchiKey(m)[:14] if m else None
    except Exception: return None
for t in ('v4m', 'v4n', 'v4o', 'v4p'):
    L = open(f'{O}/real_{t}_ce80.jsonl').readlines()
    with Pool(10) as p: K = p.map(ik, [json.loads(l)['messages'][-1]['content'].strip().split('\n')[-1] for l in L], chunksize=2000)
    n = dk = drop = 0
    with open(f'{O}/real_{t}_ce80_r13ab.jsonl', 'w') as fo:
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
    print(t, 'rows', n, '| dropped (exclude_ab_v1 / no key / empty)', drop, '| peaks > precursor + 2 Da removed', dk, flush=True)
PY
stamp "4 formula-first + canonical / random"
taskset -c 14-23 $PY -W ignore ms2smiles/formula_first_rows.py $O/ff_more2.jsonl $O/real_v4m_ce80_r13ab.jsonl $O/real_v4n_ce80_r13ab.jsonl $O/real_v4o_ce80_r13ab.jsonl $O/real_v4p_ce80_r13ab.jsonl 2>&1 | tail -1
N=$(wc -l < $O/ff_more2.jsonl); taskset -c 14-23 $PY -W ignore ms2smiles/canon_mix.py build --src $O/ff_more2.jsonl --n $N --seed 100 --out $O/more2.jsonl 2>&1 | tail -1
stamp "5 rule 15"; taskset -c 14-23 $PY ms2smiles/check_exclusion.py $O/more2.jsonl
stamp "6 epoch-2 data (train + more + more2, written to a temp file, then moved)"; cat $O/train.jsonl $O/more.jsonl $O/more2.jsonl | shuf --random-source=<(yes 23) > $O/train_ep2.tmp.jsonl && mv $O/train_ep2.tmp.jsonl $O/train_ep2.jsonl
stamp "rows: epoch 1 $(wc -l < $O/train.jsonl) | added $(wc -l < $O/more.jsonl) + $(wc -l < $O/more2.jsonl) | epoch 2 $(wc -l < $O/train_ep2.jsonl)"
stamp "all done"
